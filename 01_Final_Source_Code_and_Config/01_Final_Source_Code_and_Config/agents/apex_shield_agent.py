"""
APEX-Shield: APEX-NAV with a proximity-driven safety shield (our extension, not from the paper).

a = beta_eff(s) a_pi + (1 - beta_eff(s)) a_phy,   beta_eff = beta(s) * (1 - w(d_min))

The learned gate beta(s) is kept, but the learned policy is faded out as the closest LiDAR return d_min drops
below R_ON (w ramps 0 -> 1 between R_ON and R_OFF), handing control to the physics prior near obstacles.
"""

from __future__ import annotations

import numpy as np
import torch

from agents.apex_nav_agent import ApexNavAgent
from environment.obstacles import GOAL_POSITION
from environment.uav_env import ACTION_MAX, UAVEnv

D_MAX = 20.0
R_ON = 4.0   # shield starts to engage (m)
R_OFF = 1.5  # prior has full control (m)
STALL_WINDOW, STALL_GAIN, RECOVER_STEPS = 60, 0.5, 80


class ApexShieldAgent(ApexNavAgent):
    name = "APEX-Shield"

    def __init__(self, actor=None, r_on: float = R_ON, r_off: float = R_OFF) -> None:
        super().__init__(actor)
        self.r_on, self.r_off = r_on, r_off
        self.last_w = 0.0
        self._hist: list = []
        self._recover = 0

    def reset(self) -> None:
        super().reset()
        self._hist, self._recover, self.last_w = [], 0, 0.0

    @torch.no_grad()
    def act(self, env: UAVEnv, obs: np.ndarray) -> np.ndarray:
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        a_pi, beta, a_phy = self.actor.components(o)
        d_min = float(o[0, 9:33].min()) * D_MAX
        w = float(np.clip((self.r_on - d_min) / (self.r_on - self.r_off), 0.0, 1.0))
        # Stall recovery: if the goal distance has not shrunk over the last STALL_WINDOW steps, the prior drives
        # for RECOVER_STEPS steps (the learned policy occasionally dithers without collisions until timeout).
        dist = float(np.linalg.norm(env.position() - GOAL_POSITION))
        self._hist.append(dist)
        if self._recover == 0 and len(self._hist) > STALL_WINDOW and self._hist[-STALL_WINDOW - 1] - dist < STALL_GAIN:
            self._recover = RECOVER_STEPS
        if self._recover > 0:
            self._recover -= 1
            w = 1.0
        beta_eff = beta * (1.0 - w)
        self.last_w, self.last_beta = w, float(beta_eff[0, 0])
        a = beta_eff * a_pi + (1.0 - beta_eff) * a_phy
        return np.clip(a[0].numpy().astype(np.float64), -ACTION_MAX, ACTION_MAX)

    def status_label(self) -> str:
        return f"APEX-Shield: beta_eff={self.last_beta:.2f} shield={self.last_w:.2f}"
