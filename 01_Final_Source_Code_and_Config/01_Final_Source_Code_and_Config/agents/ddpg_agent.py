"""DDPG agent: trained single-critic actor (see train_rl.py)."""

from __future__ import annotations

import numpy as np

from agents.rl.policy_agent import PolicyAgent
from environment.uav_env import UAVEnv


class DDPGAgent(PolicyAgent):
    name = "DDPG"
    checkpoint = "ddpg"
    near_collision = False

    def act(self, env: UAVEnv, obs: np.ndarray) -> np.ndarray:
        self.near_collision = float(np.min(obs[9:33]) * 20.0) < 1.2
        return super().act(env, obs)

    def status_label(self) -> str:
        return "DDPG: NEAR COLLISION" if self.near_collision else ""
