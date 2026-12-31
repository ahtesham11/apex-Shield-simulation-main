"""Replay buffer and DDPG / TD3 / APEX-NAV learner (TD3 + beta-gated actor)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from agents.rl.networks import Actor, Critic, OBS_DIM
from environment.uav_env import ACTION_MAX


class ReplayBuffer:
    def __init__(self, capacity: int = 300_000) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.act = np.zeros((capacity, 3), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.nxt = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add(self, obs, act, rew, nxt, done) -> None:
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.nxt[i], self.done[i] = obs, act, rew, nxt, float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch)
        t = torch.as_tensor
        return t(self.obs[idx]), t(self.act[idx]), t(self.rew[idx]), t(self.nxt[idx]), t(self.done[idx])


@dataclass
class LearnerConfig:
    algo: str = "td3"  # "ddpg" | "td3" | "apex"
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    batch: int = 128
    policy_noise: float = 0.2  # fraction of ACTION_MAX (TD3 target smoothing)
    noise_clip: float = 0.5
    policy_delay: int = 2


class Learner:
    """DDPG: single critic, no target smoothing, update the actor every step.
    TD3: twin critics (clipped double-Q), target smoothing, delayed actor updates.
    APEX: TD3 with the gated actor a = beta*a_pi + (1-beta)*a_phy."""

    def __init__(self, cfg: LearnerConfig) -> None:
        self.cfg = cfg
        self.twin = cfg.algo != "ddpg"
        self.actor = Actor(gated=cfg.algo == "apex")
        self.actor_t = copy.deepcopy(self.actor)
        self.critics = torch.nn.ModuleList([Critic() for _ in range(2 if self.twin else 1)])
        self.critics_t = copy.deepcopy(self.critics)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=cfg.lr)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, noise_std: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
        a = self.actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()
        if noise_std > 0.0:
            rng = rng or np.random.default_rng()
            a = a + rng.normal(0.0, noise_std * ACTION_MAX, size=3)
        return np.clip(a, -ACTION_MAX, ACTION_MAX)

    def update(self, buf: ReplayBuffer, rng: np.random.Generator) -> Dict[str, float]:
        c = self.cfg
        obs, act, rew, nxt, done = buf.sample(c.batch, rng)
        act = act.clamp(-ACTION_MAX, ACTION_MAX)

        with torch.no_grad():
            next_a = self.actor_t(nxt)
            if self.twin:
                noise = (torch.randn_like(next_a) * c.policy_noise * ACTION_MAX).clamp(
                    -c.noise_clip * ACTION_MAX, c.noise_clip * ACTION_MAX
                )
                next_a = (next_a + noise).clamp(-ACTION_MAX, ACTION_MAX)
            q_next = torch.cat([q(nxt, next_a) for q in self.critics_t], dim=1).min(dim=1, keepdim=True).values
            target = rew + (1.0 - done) * c.gamma * q_next

        critic_loss = sum(F.mse_loss(q(obs, act), target) for q in self.critics)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critics.parameters(), 10.0)
        self.critic_opt.step()
        self.updates += 1

        stats = {"critic_loss": float(critic_loss)}
        delay = c.policy_delay if self.twin else 1
        if self.updates % delay == 0:
            actor_loss = -self.critics[0](obs, self.actor(obs)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor_opt.step()
            self._soft_update(self.actor, self.actor_t)
            self._soft_update(self.critics, self.critics_t)
            stats["actor_loss"] = float(actor_loss)
        return stats

    def _soft_update(self, net, target) -> None:
        with torch.no_grad():
            for p, tp in zip(net.parameters(), target.parameters()):
                tp.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p)
