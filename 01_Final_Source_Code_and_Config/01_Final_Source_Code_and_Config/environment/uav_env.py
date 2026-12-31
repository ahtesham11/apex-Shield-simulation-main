"""
UAV navigation environment — paper physics, reward, LiDAR observation.

State x = [px, py, pz, vx, vy, vz, φ, θ, ψ] ∈ R^9
Action a = [Δvx, Δvy, Δvz], clipped per-axis to [-ACTION_MAX, ACTION_MAX]
Observation s ∈ R^33 = 9 kinematic + 24 LiDAR
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from environment.lidar import D_MAX, NUM_BEAMS, observation_distances
from environment.obstacles import (
    GOAL_POSITION,
    ObstacleField,
    create_default_field,
    sample_free_start,
)

DT = 0.05
MASS = 1.0
GRAVITY = 9.81
KD = 0.1
SIGMA_W = 0.1
SUCCESS_RADIUS = 0.2
MAX_STEPS = 500
ACTION_MIN = 0.1
ACTION_MAX = 3.0
GAMMA = 0.99

# Reward coefficients (exact from bible)
R_GOAL = 3.0
R_STEP = -0.01
R_SMOOTH_COEF = -0.001


def rotation_matrix(phi: float, theta: float, psi: float) -> np.ndarray:
    """Body-to-world rotation R(φ, θ, ψ) for thrust mapping."""
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)
    # ZYX yaw-pitch-roll
    return np.array(
        [
            [cps * cth, cps * sth * sph - sps * cph, cps * sth * cph + sps * sph],
            [sps * cth, sps * sth * sph + cps * cph, sps * sth * cph - cps * sph],
            [-sth, cth * sph, cth * cph],
        ],
        dtype=np.float64,
    )


def clip_action(action: np.ndarray) -> np.ndarray:
    """Clip Δv per axis; enforce minimum magnitude 0.1 when non-zero."""
    a = np.clip(action, -ACTION_MAX, ACTION_MAX)
    for i in range(3):
        if 0.0 < abs(a[i]) < ACTION_MIN:
            a[i] = np.sign(a[i]) * ACTION_MIN if a[i] != 0 else 0.0
    return a


def velocity_tracking_action(v_desired: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Δv command that steers the current velocity toward v_desired."""
    return clip_action(np.asarray(v_desired, dtype=np.float64) - velocity)


@dataclass
class UAVEnv:
    obstacle_field: ObstacleField = field(default_factory=create_default_field)
    goal: np.ndarray = field(default_factory=lambda: GOAL_POSITION.copy())
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))
    lidar_noise_std: float = 0.0  # metres of Gaussian noise added to observed LiDAR ranges
    state: np.ndarray = field(default_factory=lambda: np.zeros(9))
    last_action: np.ndarray = field(default_factory=lambda: np.zeros(3))
    step_count: int = 0
    path_length: float = 0.0
    obstacles_avoided: int = 0
    _prev_min_obs_dist: float = field(default=1e9)
    last_lidar_distances: np.ndarray = field(default_factory=lambda: np.zeros(NUM_BEAMS))
    last_lidar_endpoints: np.ndarray = field(default_factory=lambda: np.zeros((NUM_BEAMS, 3)))

    def reset(self, start: np.ndarray | None = None) -> np.ndarray:
        if start is None:
            start = sample_free_start(self.rng, self.obstacle_field)
        else:
            start = np.asarray(start, dtype=np.float64)

        self.obstacle_field.time = 0.0
        self.state = np.zeros(9, dtype=np.float64)
        self.state[0:3] = start
        self.last_action = np.zeros(3)
        self.step_count = 0
        self.path_length = 0.0
        self.obstacles_avoided = 0
        self._prev_min_obs_dist = self.obstacle_field.min_distance_to_surface(start)
        return self.get_observation()

    def position(self) -> np.ndarray:
        return self.state[0:3].copy()

    def velocity(self) -> np.ndarray:
        return self.state[3:6].copy()

    def get_observation(self) -> np.ndarray:
        kin = self.state.copy()
        # Normalize kinematics for policy (positions / world, velocities / vmax)
        kin_norm = kin.copy()
        kin_norm[0:3] /= 20.0
        kin_norm[3:6] /= ACTION_MAX
        
        from environment.lidar import cast_rays
        self.last_lidar_distances, self.last_lidar_endpoints = cast_rays(self.position(), self.obstacle_field)
        lidar = self.last_lidar_distances
        if self.lidar_noise_std > 0.0:
            lidar = np.clip(lidar + self.rng.normal(0.0, self.lidar_noise_std, size=lidar.shape), 0.0, D_MAX)
        return np.concatenate([kin_norm, lidar / D_MAX])

    def compute_reward(
        self, action: np.ndarray, next_state: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        p = next_state[0:3]
        rgoal = 0.0
        if np.linalg.norm(p - self.goal) < SUCCESS_RADIUS:
            rgoal = R_GOAL

        _, d_surf, _ = self.obstacle_field.nearest_obstacle(p)
        nearest_obs = self.obstacle_field.all_obstacles
        rcoll = 0.0
        if nearest_obs:
            # Use closest obstacle center distance for penalty
            min_center_dist = min(
                np.linalg.norm(p - o.position_at(self.obstacle_field.time)) for o in nearest_obs
            )
            # Find matching obstacle radius
            for o in nearest_obs:
                c = o.position_at(self.obstacle_field.time)
                d = float(np.linalg.norm(p - c))
                R = o.radius + 0.3
                if d <= R:
                    rcoll = (d - R) / R - 1.0
                    break

        rstep = R_STEP
        rsmooth = R_SMOOTH_COEF * float(np.sum((action - self.last_action) ** 2))
        total = rgoal + rcoll + rstep + rsmooth
        return total, {
            "rgoal": rgoal,
            "rcoll": rcoll,
            "rstep": rstep,
            "rsmooth": rsmooth,
            "total": total,
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        action = clip_action(np.asarray(action, dtype=np.float64))
        s = self.state.copy()
        p, v = s[0:3], s[3:6]
        phi, theta, psi = s[6], s[7], s[8]

        # World-frame Δv command (primary control per action space)
        w = self.rng.normal(0.0, SIGMA_W, size=3)
        v_cmd = v + action - KD * v * DT + w

        # Full dynamics: m v̇ = R F_thrust - m g ê_z - k_d v + w
        F_thrust = MASS * action / DT
        R = rotation_matrix(phi, theta, psi)
        gravity = np.array([0.0, 0.0, -MASS * GRAVITY])
        v_dot = (R @ F_thrust + gravity - KD * v) / MASS
        v_phys = v + v_dot * DT + w

        # Blend world command with body-frame thrust dynamics
        v_next = 0.72 * v_cmd + 0.28 * v_phys
        max_speed = 6.0
        spd = np.linalg.norm(v_next)
        if spd > max_speed:
            v_next = v_next * (max_speed / spd)

        # ṗ = v
        p_next = p + v_next * DT

        # Align attitude toward velocity / action
        speed = np.linalg.norm(v_next)
        if speed > 0.2:
            theta_next = np.arctan2(v_next[2], np.linalg.norm(v_next[0:2]) + 1e-9)
            psi_next = np.arctan2(v_next[1], v_next[0] + 1e-9)
            phi_next = phi * 0.9
        else:
            theta_next, psi_next, phi_next = theta, psi, phi

        next_state = np.array(
            [
                p_next[0],
                p_next[1],
                p_next[2],
                v_next[0],
                v_next[1],
                v_next[2],
                phi_next,
                theta_next,
                psi_next,
            ],
            dtype=np.float64,
        )

        # Keep inside world
        next_state[0:3] = np.clip(next_state[0:3], 0.2, np.array([19.8, 19.8, 9.8]))

        self.path_length += float(np.linalg.norm(p_next - p))
        min_d = self.obstacle_field.min_distance_to_surface(p_next)
        if self._prev_min_obs_dist < 1.0 and min_d > 1.0:
            self.obstacles_avoided += 1
        self._prev_min_obs_dist = min_d

        reward, rinfo = self.compute_reward(action, next_state)
        self.state = next_state
        self.last_action = action
        self.step_count += 1
        self.obstacle_field.advance(DT)

        success = np.linalg.norm(p_next - self.goal) < SUCCESS_RADIUS
        collision = self.obstacle_field.check_collision(p_next)
        done = success or collision or self.step_count >= MAX_STEPS

        info = {
            **rinfo,
            "success": success,
            "collision": collision,
            "distance_to_goal": float(np.linalg.norm(p_next - self.goal)),
            "speed": float(np.linalg.norm(v_next)),
            "path_length": self.path_length,
            "obstacles_avoided": self.obstacles_avoided,
        }
        return self.get_observation(), reward, done, info


if __name__ == "__main__":
    env = UAVEnv()
    obs = env.reset()
    assert obs.shape == (9 + NUM_BEAMS,)
    total_r = 0.0
    for _ in range(10):
        a = np.array([0.5, 0.5, 0.3])
        obs, r, done, info = env.step(a)
        total_r += r
    print(f"obs dim={obs.shape}, reward sum={total_r:.3f}, dist={info['distance_to_goal']:.2f}m")
