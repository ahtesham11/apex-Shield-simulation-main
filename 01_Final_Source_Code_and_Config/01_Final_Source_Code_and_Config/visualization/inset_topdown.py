"""
Phase 5 — 2D top-down (XY) map inset for instant spatial understanding.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from environment.obstacles import GOAL_POSITION, ObstacleField
from visualization.visual_constants import (
    COLOR_DYNAMIC,
    COLOR_GOAL,
    COLOR_START,
    COLOR_STATIC,
    START_HI,
    START_LO,
    UAV_STYLES,
)


class InsetTopDown:
    def __init__(self, ax) -> None:
        self.ax = ax
        self._static_patches: List[Circle] = []
        self._dynamic_patches: List[Tuple[object, Circle]] = []
        self._uav_dots: Dict[str, Line2D] = {}
        self._trail_lines: Dict[str, Line2D] = {}

    def setup(self) -> None:
        ax = self.ax
        ax.set_facecolor("#111827")
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 20)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)", color="#888888", fontsize=7)
        ax.set_ylabel("Y (m)", color="#888888", fontsize=7)
        ax.tick_params(colors="#666666", labelsize=6)
        ax.set_title("Top-down map (XY)", color="white", fontsize=8, pad=4)
        for spine in ax.spines.values():
            spine.set_color("#444444")

        x0, y0 = START_LO[0], START_LO[1]
        w, h = START_HI[0] - START_LO[0], START_HI[1] - START_LO[1]
        ax.add_patch(
            Rectangle(
                (x0, y0), w, h, fill=False, edgecolor=COLOR_START,
                linewidth=1.5, linestyle="--",
            )
        )
        ax.text(2.0, 3.3, "START", color=COLOR_START, fontsize=7, fontweight="bold")

        ax.plot(
            GOAL_POSITION[0], GOAL_POSITION[1], marker="*", color=COLOR_GOAL,
            markersize=14, linestyle="None", zorder=10,
        )
        ax.text(GOAL_POSITION[0] + 0.3, GOAL_POSITION[1] + 0.3, "GOAL", color=COLOR_GOAL, fontsize=7, fontweight="bold")

        legend_elems = [
            Line2D([0], [0], color=COLOR_STATIC, marker="o", linestyle="None", label="Static"),
            Line2D([0], [0], color=COLOR_DYNAMIC, marker="o", linestyle="None", label="Moving"),
        ]
        ax.legend(
            handles=legend_elems, loc="lower right", fontsize=5,
            facecolor="#1f2937", labelcolor="white",
        )

    def bind_field(self, field: ObstacleField) -> None:
        for p in self._static_patches:
            p.remove()
        for _, p in self._dynamic_patches:
            p.remove()
        self._static_patches.clear()
        self._dynamic_patches.clear()

        for obs in field.static:
            c = obs.center0
            circ = Circle(
                (c[0], c[1]), obs.radius, fill=False, edgecolor=COLOR_STATIC,
                linewidth=1.0, alpha=0.85,
            )
            self.ax.add_patch(circ)
            self._static_patches.append(circ)

        for obs in field.dynamic:
            c = obs.position_at(field.time)
            circ = Circle(
                (c[0], c[1]), obs.radius, fill=True, facecolor=COLOR_DYNAMIC,
                edgecolor="white", linewidth=0.6, alpha=0.5,
            )
            self.ax.add_patch(circ)
            self._dynamic_patches.append((obs, circ))

    def update_dynamic(self, field: ObstacleField) -> None:
        for obs, circ in self._dynamic_patches:
            c = obs.position_at(field.time)
            circ.center = (float(c[0]), float(c[1]))

    def update_uavs(self, uavs: dict) -> None:
        for key, u in uavs.items():
            style = UAV_STYLES.get(key, {"color": "#ffffff"})
            color = style["color"]
            trail = u.trail

            if key not in self._trail_lines:
                (self._trail_lines[key],) = self.ax.plot(
                    [], [], color=color, linewidth=1.8, alpha=0.9, label=key
                )
            if key not in self._uav_dots:
                (self._uav_dots[key],) = self.ax.plot(
                    [], [], marker="o", color=color, markersize=8, linestyle="None",
                )

            if len(trail) > 0:
                pts = np.array(trail)
                self._trail_lines[key].set_data(pts[:, 0], pts[:, 1])
                self._uav_dots[key].set_data([pts[-1, 0]], [pts[-1, 1]])

    def clear_uavs(self) -> None:
        for ln in list(self._trail_lines.values()):
            ln.remove()
        for dot in list(self._uav_dots.values()):
            dot.remove()
        self._trail_lines.clear()
        self._uav_dots.clear()
