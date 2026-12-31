"""Orchestrates world, UAV, and inset renderers."""

from __future__ import annotations

from typing import Dict, Optional

from environment.obstacles import ObstacleField
from visualization.inset_topdown import InsetTopDown
from visualization.uav_renderer import UAVRenderHandles, UAVRenderer
from visualization.world_renderer import WorldRenderer


class SceneController:
    def __init__(self, ax3d, ax_inset) -> None:
        self.world = WorldRenderer(ax3d)
        self.uav_renderer = UAVRenderer(ax3d)
        self.inset = InsetTopDown(ax_inset)
        self._handles: Dict[str, UAVRenderHandles] = {}

    def setup(self) -> None:
        self.world.draw_base()
        self.inset.setup()

    def bind_field(self, field: ObstacleField) -> None:
        self.world.build_static(field)
        self.inset.bind_field(field)

    def clear_uavs(self) -> None:
        for h in self._handles.values():
            self.uav_renderer.clear(h)
        self._handles.clear()
        self.inset.clear_uavs()

    def register_uav(self, key: str) -> UAVRenderHandles:
        if key not in self._handles:
            self._handles[key] = UAVRenderHandles()
        return self._handles[key]

    def update_frame(self, uavs: dict, field: ObstacleField, pulse_phase: float = 0.0) -> None:
        self.world.update_dynamic(field)
        self.inset.update_dynamic(field)
        self.world.pulse_goal(pulse_phase)

        for key, u in uavs.items():
            handles = self.register_uav(key)
            vel = u.env.velocity()
            if getattr(u, "finished", False):
                self.uav_renderer.draw(handles, key, u.trail, vel)
                self.uav_renderer.draw_finished(
                    handles, key, u.env.position(), u.last_info.get("success", False)
                )
            else:
                self.uav_renderer.draw(handles, key, u.trail, vel)

        self.inset.update_uavs(uavs)
