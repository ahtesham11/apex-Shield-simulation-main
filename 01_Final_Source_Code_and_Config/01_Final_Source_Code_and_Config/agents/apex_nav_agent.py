"""
APEX-NAV hybrid agent.

a_t = beta(s) * a_pi(s) + (1 - beta(s)) * a_phy(s)

a_pi is the trained TD3 policy, a_phy the APF prior computed from LiDAR, and beta(s) a learned,
state-conditioned gate (trained end-to-end with the annealed APF-alignment reward, see train_rl.py).
"""

from __future__ import annotations

import numpy as np

from agents.rl.physics_prior import prior_np
from agents.rl.policy_agent import PolicyAgent
from environment.uav_env import UAVEnv


class ApexNavAgent(PolicyAgent):
    name = "APEX-NAV"
    checkpoint = "apex_nav"

    def current_force(self, env: UAVEnv) -> np.ndarray:
        return prior_np(env.get_observation())[0]

    @property
    def beta_value(self) -> float:
        return self.last_beta

    def status_label(self) -> str:
        return f"APEX-NAV: beta={self.last_beta:.2f} (learned gate)"
