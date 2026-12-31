"""
Artificial Potential Field (APF) controller.

F_att = -k_att (p - p_g),  k_att = 0.8 (magnitude capped for numerical stability)
F_rep = k_rep (1/rho - 1/rho0) (1/rho^2) ||p - p_g||^n  for rho <= rho0,  k_rep = 1.0 (scaled), rho0 = 3.0
rho is the distance to the obstacle surface.
Local minimum: ||F_total|| ~ 0 while not moving for > STUCK_THRESHOLD steps -> random perturbation
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.obstacles import ObstacleField, GOAL_POSITION

K_ATT = 0.8
K_REP = 1.0
RHO0 = 3.0
REP_GOAL_EXP = 1  # n in ||p - p_g||^n (goal-reaching fix), distance normalised by D_REF
D_REF = 10.0
REP_SCALE = 3.0
F_ATT_MAX = 3.0
V_MAX_APF = 3.0
STUCK_THRESHOLD = 22
STUCK_FORCE_EPS = 0.35
STUCK_MOVE_EPS = 0.04


@dataclass
class APFController:
    goal: np.ndarray
    k_att: float = K_ATT
    k_rep: float = K_REP
    rho0: float = RHO0
    stuck_steps: int = 0
    last_position: np.ndarray | None = None
    local_minimum: bool = False
    perturbation: np.ndarray | None = None
    perturb_steps_left: int = 0

    def reset(self) -> None:
        self.stuck_steps = 0
        self.last_position = None
        self.local_minimum = False
        self.perturbation = None
        self.perturb_steps_left = 0

    def attractive_force(self, p: np.ndarray) -> np.ndarray:
        f = -self.k_att * (p - self.goal)
        n = np.linalg.norm(f)
        if n > F_ATT_MAX:
            f = f * (F_ATT_MAX / n)
        return f

    def repulsive_force(self, p: np.ndarray, field: ObstacleField, t: float) -> np.ndarray:
        f_rep = np.zeros(3, dtype=np.float64)
        dist_goal = max(np.linalg.norm(p - self.goal), 1e-6)
        scale = (dist_goal / D_REF) ** REP_GOAL_EXP

        for obs in field.all_obstacles:
            diff = p - obs.position_at(t)
            dc = float(np.linalg.norm(diff))
            rho = max(dc - obs.radius, 0.05)
            if rho <= self.rho0 and dc > 1e-6:
                term = (1.0 / rho - 1.0 / self.rho0) / (rho**2)
                f_rep += self.k_rep * REP_SCALE * term * min(scale, 1.5) * (diff / dc)
        return f_rep

    def total_force(
        self, p: np.ndarray, field: ObstacleField, t: float | None = None
    ) -> np.ndarray:
        t = field.time if t is None else t
        f_total = self.attractive_force(p) + self.repulsive_force(p, field, t)

        if self.last_position is not None:
            moved = np.linalg.norm(p - self.last_position)
            if np.linalg.norm(f_total) < STUCK_FORCE_EPS and moved < STUCK_MOVE_EPS:
                self.stuck_steps += 1
            else:
                self.stuck_steps = max(0, self.stuck_steps - 2)

        self.last_position = p.copy()
        self.local_minimum = self.stuck_steps > STUCK_THRESHOLD

        if self.local_minimum and self.perturb_steps_left <= 0:
            rng = np.random.default_rng(int(np.sum(p * 1000) + field.time * 100) % 2**31)
            self.perturbation = rng.uniform(-1.0, 1.0, size=3)
            self.perturbation /= max(np.linalg.norm(self.perturbation), 1e-6)
            self.perturb_steps_left = 30

        if self.perturb_steps_left > 0 and self.perturbation is not None:
            f_total = f_total + 2.5 * self.perturbation
            self.perturb_steps_left -= 1
            if self.perturb_steps_left == 0:
                self.stuck_steps = 0

        return f_total

    def force_to_velocity(self, force: np.ndarray) -> np.ndarray:
        """Desired velocity: along the force, speed proportional to its magnitude."""
        n = np.linalg.norm(force)
        if n < 1e-9:
            return np.zeros(3)
        return (force / n) * min(V_MAX_APF, n)

    def force_to_action(self, force: np.ndarray, velocity: np.ndarray | None = None) -> np.ndarray:
        """Map APF force to a Δv command that tracks the desired velocity."""
        from environment.uav_env import velocity_tracking_action

        v = np.zeros(3) if velocity is None else velocity
        return velocity_tracking_action(self.force_to_velocity(force), v)


def default_apf() -> APFController:
    return APFController(goal=GOAL_POSITION.copy())
