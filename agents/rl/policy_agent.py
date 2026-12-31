"""Inference wrapper shared by the trained DDPG / TD3 / APEX-NAV agents."""

from __future__ import annotations

import numpy as np
import torch

from agents.rl.checkpoint import load_actor
from agents.rl.networks import Actor
from environment.uav_env import ACTION_MAX, UAVEnv


class PolicyAgent:
    """Runs a trained actor deterministically on the 33-D observation."""

    name = "policy"
    checkpoint = ""

    def __init__(self, actor: Actor | None = None) -> None:
        self.actor = actor if actor is not None else load_actor(self.checkpoint)
        self.actor.eval()
        self.last_beta = 1.0

    def reset(self) -> None:
        self.last_beta = 1.0

    @torch.no_grad()
    def act(self, env: UAVEnv, obs: np.ndarray) -> np.ndarray:
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        a_pi, beta, a_phy = self.actor.components(o)
        a = (beta * a_pi + (1.0 - beta) * a_phy) if self.actor.gated else a_pi
        self.last_beta = float(beta[0, 0])
        return np.clip(a[0].numpy().astype(np.float64), -ACTION_MAX, ACTION_MAX)

    def status_label(self) -> str:
        return ""
