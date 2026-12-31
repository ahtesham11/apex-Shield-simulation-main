"""
Physics prior computed from the 33-D observation only (so it can be batched in training).

F_att = -k_att (p - p_g) (capped);  F_rep from every LiDAR return closer than rho0:
    k_rep (1/d - 1/rho0) / d  pushing opposite to the beam direction.
a_phy = clip(v_des - v), with v_des along F_total and speed proportional to |F_total|.
"""

from __future__ import annotations

import numpy as np
import torch

from environment.lidar import D_MAX, beam_directions
from environment.obstacles import GOAL_POSITION, WORLD_SIZE
from environment.uav_env import ACTION_MAX

K_ATT = 0.8
F_ATT_MAX = 3.0
K_REP_LIDAR = 0.5
RHO0 = 3.0
D_MIN = 0.25
V_MAX_PRIOR = 3.0

_DIRS = torch.as_tensor(beam_directions(), dtype=torch.float32)
_GOAL = torch.as_tensor(GOAL_POSITION, dtype=torch.float32)
_POS_SCALE = float(WORLD_SIZE[0])  # observation normalises positions by 20 m


def prior_force_and_action(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (F_total, a_phy) for a batch of observations of shape (B, 33)."""
    dirs, goal = _DIRS.to(obs.device), _GOAL.to(obs.device)
    pos = obs[:, 0:3] * _POS_SCALE
    vel = obs[:, 3:6] * ACTION_MAX
    ranges = obs[:, 9:33] * D_MAX

    to_goal = goal - pos
    dg = to_goal.norm(dim=1, keepdim=True).clamp_min(1e-6)
    f_att = to_goal / dg * (K_ATT * dg).clamp(max=F_ATT_MAX)

    d = ranges.clamp_min(D_MIN)
    mag = torch.where(d < RHO0, K_REP_LIDAR * (1.0 / d - 1.0 / RHO0) / d, torch.zeros_like(d))
    f_rep = -(mag.unsqueeze(-1) * dirs.unsqueeze(0)).sum(dim=1)

    force = f_att + f_rep
    fn = force.norm(dim=1, keepdim=True).clamp_min(1e-6)
    v_des = force / fn * fn.clamp(max=V_MAX_PRIOR)
    action = (v_des - vel).clamp(-ACTION_MAX, ACTION_MAX)
    return force, action


def prior_np(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NumPy convenience wrapper for a single observation."""
    with torch.no_grad():
        f, a = prior_force_and_action(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
    return f[0].numpy().astype(np.float64), a[0].numpy().astype(np.float64)
