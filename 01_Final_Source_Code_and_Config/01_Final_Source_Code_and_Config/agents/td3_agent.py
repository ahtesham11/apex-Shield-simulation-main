"""TD3 agent: trained twin-critic actor with delayed updates (see train_rl.py)."""

from __future__ import annotations

from agents.rl.policy_agent import PolicyAgent


class TD3Agent(PolicyAgent):
    name = "TD3"
    checkpoint = "td3"
