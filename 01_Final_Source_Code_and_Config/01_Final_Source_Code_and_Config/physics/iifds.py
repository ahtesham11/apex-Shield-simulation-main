"""
Improved Interfered Fluid Dynamical System (IIFDS).

xi = (p_g - p) / |p_g - p|                 base flow
T(p) = ||p - p_obs||^2 / R^2,  n(p) = 2 (p - p_obs) / R^2
M = I + M_rep + M_tan                      (per obstacle, blended by distance weights)
M_rep = -n n^T / (T n^T n)                 removes the flow component into the obstacle
M_tan = t t^T / T                          adds tangential bypass motion
v_p = exp(-T/lambda) v_obs,  lambda = 2.0  dynamic-obstacle coupling
p_dot = M (u - v_p) + v_p
R is the obstacle radius plus a safety margin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.obstacles import GOAL_POSITION, ObstacleField, SphereObstacle

LAMBDA = 2.0
SAFETY_MARGIN = 0.7
INFLUENCE = 2.5  # metres beyond the inflated surface where an obstacle modulates the flow
V_CRUISE = 3.0


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(3)


@dataclass
class IIFDSController:
    goal: np.ndarray
    lam: float = LAMBDA

    def base_flow(self, p: np.ndarray) -> np.ndarray:
        return _unit(self.goal - p)

    def obstacle_velocity(self, obs: SphereObstacle, t: float) -> np.ndarray:
        """Numerical velocity of dynamic obstacle center."""
        if not obs.is_dynamic:
            return np.zeros(3)
        dt = 1e-3
        return (obs.position_at(t + dt) - obs.position_at(t)) / dt

    def modulation_matrix(
        self, p: np.ndarray, obs: SphereObstacle, t: float, xi: np.ndarray | None = None
    ) -> np.ndarray:
        """Per-obstacle modulation M = I + M_rep + M_tan."""
        xi = self.base_flow(p) if xi is None else xi
        R = obs.radius + SAFETY_MARGIN
        diff = p - obs.position_at(t)
        T = max(float(np.dot(diff, diff) / (R * R)), 1.0001)
        n_hat = _unit(diff)
        if not n_hat.any():
            return np.eye(3)

        m_rep = -np.outer(n_hat, n_hat) / T
        xi_perp = xi - np.dot(xi, n_hat) * n_hat
        t_hat = _unit(xi_perp)
        if not t_hat.any():  # head-on: pick any tangent direction (breaks the symmetry)
            t_hat = _unit(np.cross(n_hat, np.array([0.0, 0.0, 1.0])))
            if not t_hat.any():
                t_hat = _unit(np.cross(n_hat, np.array([1.0, 0.0, 0.0])))
        m_tan = np.outer(t_hat, t_hat) / T
        return np.eye(3) + m_rep + m_tan

    def modulated_velocity(
        self,
        p: np.ndarray,
        field: ObstacleField,
        t: float | None = None,
        speed: float | None = None,
    ) -> np.ndarray:
        """IIFDS velocity p_dot = M (u - v_p) + v_p with u = speed * xi."""
        t = field.time if t is None else t
        xi = self.base_flow(p)
        dist_goal = float(np.linalg.norm(self.goal - p))
        speed = min(V_CRUISE, max(0.4, dist_goal)) if speed is None else speed
        u = speed * xi

        gammas, mats, vps = [], [], []
        for obs in field.all_obstacles:
            diff = p - obs.position_at(t)
            R = obs.radius + SAFETY_MARGIN
            T = float(np.dot(diff, diff) / (R * R))
            if np.sqrt(T) * R > R + INFLUENCE:
                continue
            gammas.append(max(T - 1.0, 1e-3))
            mats.append(self.modulation_matrix(p, obs, t, xi))
            vps.append(np.exp(-T / self.lam) * self.obstacle_velocity(obs, t))

        if not mats:
            return u

        # Closer obstacles dominate the blended modulation
        inv = 1.0 / np.array(gammas)
        w = inv / inv.sum()
        M = sum(wi * Mi for wi, Mi in zip(w, mats))
        v_p = sum(wi * vp for wi, vp in zip(w, vps))
        return M @ (u - v_p) + v_p

    def velocity_to_action(self, v: np.ndarray, velocity: np.ndarray | None = None) -> np.ndarray:
        from environment.uav_env import velocity_tracking_action

        return velocity_tracking_action(v, np.zeros(3) if velocity is None else velocity)


def default_iifds() -> IIFDSController:
    return IIFDSController(goal=GOAL_POSITION.copy())
