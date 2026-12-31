"""IIFDS agent: modulated flow-field navigation (obstacle positions known)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from environment.uav_env import UAVEnv
from physics.iifds import IIFDSController, default_iifds


@dataclass
class IIFDSAgent:
    controller: IIFDSController = field(default_factory=default_iifds)
    name: str = "IIFDS"

    def reset(self) -> None:
        pass

    def act(self, env: UAVEnv, obs: np.ndarray) -> np.ndarray:
        v_des = self.controller.modulated_velocity(env.position(), env.obstacle_field)
        return self.controller.velocity_to_action(v_des, env.velocity())

    def flow_velocity(self, env: UAVEnv) -> np.ndarray:
        return self.controller.modulated_velocity(env.position(), env.obstacle_field)

    def status_label(self) -> str:
        return "IIFDS: flow field active"
