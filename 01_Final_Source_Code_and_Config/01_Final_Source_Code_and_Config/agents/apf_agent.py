"""APF agent: classical potential-field controller (obstacle positions known)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from environment.uav_env import UAVEnv
from physics.apf import APFController, default_apf


@dataclass
class APFAgent:
    controller: APFController = field(default_factory=default_apf)
    name: str = "APF"

    def reset(self) -> None:
        self.controller.reset()

    def act(self, env: UAVEnv, obs: np.ndarray) -> np.ndarray:
        f = self.controller.total_force(env.position(), env.obstacle_field)
        return self.controller.force_to_action(f, env.velocity())

    def current_force(self, env: UAVEnv) -> np.ndarray:
        """Force at the current position without advancing stuck-detection state."""
        c = self.controller
        p = env.position()
        return c.attractive_force(p) + c.repulsive_force(p, env.obstacle_field, env.obstacle_field.time)

    @property
    def local_minimum(self) -> bool:
        return self.controller.local_minimum

    def status_label(self) -> str:
        if self.controller.local_minimum:
            return "APF: LOCAL MINIMUM DETECTED"
        return ""
