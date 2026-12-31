"""Actor / critic networks, including the state-conditioned beta gate used by APEX-NAV."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from agents.rl.physics_prior import prior_force_and_action
from environment.lidar import D_MAX
from environment.obstacles import GOAL_POSITION
from environment.uav_env import ACTION_MAX

OBS_DIM = 33
FEATURE_DIM = 9 + 4 + 24 + 24
_GOAL = torch.as_tensor(GOAL_POSITION, dtype=torch.float32)
_PROX_RANGE = 6.0


def featurize(obs: torch.Tensor) -> torch.Tensor:
    """Deterministic feature map of the observation: kinematics, goal-relative vector, LiDAR + proximity."""
    pos = obs[:, 0:3] * 20.0
    rel = _GOAL.to(obs.device) - pos
    dist = rel.norm(dim=1, keepdim=True)
    ranges = obs[:, 9:33] * D_MAX
    proximity = (1.0 - ranges / _PROX_RANGE).clamp(0.0, 1.0)
    return torch.cat([obs[:, 0:9], rel / 10.0, dist / 10.0, obs[:, 9:33], proximity], dim=1)


def _mlp(inp: int, out: int, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out)
    )


# Bounded so the physics prior can never be switched off completely (beta saturated at 1 in early training).
BETA_MIN, BETA_MAX = 0.1, 0.9
RESIDUAL_MAX = 2.0  # max correction of the learned branch around the prior action


class Actor(nn.Module):
    """Deterministic policy a_pi(s); with gated=True it becomes the APEX-NAV fusion
    a = beta(s) a_pi + (1 - beta(s)) a_phy(s)."""

    def __init__(self, gated: bool = False, fixed_beta: float | None = None) -> None:
        super().__init__()
        self.gated = gated
        self.fixed_beta = fixed_beta  # used by the beta-sweep ablation
        self.policy = _mlp(FEATURE_DIM, 3)
        self.gate = _mlp(FEATURE_DIM, 1, hidden=64) if gated else None
        if gated:
            # Start from the physics prior: a_pi = 0 and beta = 0.3, so learning adds a correction instead of
            # fighting an untrained random policy (which made the early hybrid worse than the prior alone).
            nn.init.zeros_(self.policy[-1].weight)
            nn.init.zeros_(self.policy[-1].bias)
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(self.gate[-1].bias, -1.1)

    def components(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (a_pi, beta, a_phy)."""
        feat = featurize(obs)
        if not self.gated:
            a_pi = torch.tanh(self.policy(feat)) * ACTION_MAX
            return a_pi, torch.ones(obs.shape[0], 1, device=obs.device), torch.zeros_like(a_pi)
        _, a_phy = prior_force_and_action(obs)
        # The learned branch is a bounded correction on top of the prior's action (zero-initialised), so
        # exploration starts at the (already competent) physics controller instead of a saturated random policy.
        a_pi = (a_phy + RESIDUAL_MAX * torch.tanh(self.policy(feat))).clamp(-ACTION_MAX, ACTION_MAX)
        if self.fixed_beta is not None:
            beta = torch.full((obs.shape[0], 1), float(self.fixed_beta), device=obs.device)
        else:
            beta = BETA_MIN + (BETA_MAX - BETA_MIN) * torch.sigmoid(self.gate(feat))
        return a_pi, beta, a_phy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        a_pi, beta, a_phy = self.components(obs)
        if not self.gated:
            return a_pi
        return beta * a_pi + (1.0 - beta) * a_phy


class Critic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = _mlp(FEATURE_DIM + 3, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.q(torch.cat([featurize(obs), action / ACTION_MAX], dim=1))


def actor_config(actor: Actor) -> Dict:
    return {"gated": actor.gated}
