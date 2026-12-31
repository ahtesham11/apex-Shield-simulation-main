"""
Phase 1 — 3D world: wireframe obstacle spheres, goal, start zone, floor grid.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from environment.obstacles import GOAL_POSITION, ObstacleField, WORLD_SIZE
from environment.uav_env import SUCCESS_RADIUS
from visualization.visual_constants import (
    COLOR_DYNAMIC,
    COLOR_DYNAMIC_EDGE,
    COLOR_GOAL,
    COLOR_GRID,
    COLOR_START,
    COLOR_STATIC,
    LEGEND_LINES,
    START_HI,
    START_LO,
    STORY_BANNER,
)


def _sphere_mesh(
    center: np.ndarray, radius: float, n: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def _remove_list(artists: List) -> None:
    for art in artists:
        try:
            art.remove()
        except Exception:
            pass
    artists.clear()


class WorldRenderer:
    def __init__(self, ax) -> None:
        self.ax = ax
        self.static_artists: List = []
        self.dynamic_artists: List = []
        self.fixed_artists: List = []
        self.goal_artist = None
        self._goal_base_size = 220

    def draw_base(self) -> None:
        """Floor grid, axes, start zone, goal, legend (once)."""
        ax = self.ax
        ax.set_facecolor("#0a0a0a")
        ax.set_xlim(0, WORLD_SIZE[0])
        ax.set_ylim(0, WORLD_SIZE[1])
        ax.set_zlim(0, WORLD_SIZE[2])
        ax.set_xlabel("X (m)", color="#888888", fontsize=9)
        ax.set_ylabel("Y (m)", color="#888888", fontsize=9)
        ax.set_zlabel("Z (m)", color="#888888", fontsize=9)
        ax.tick_params(colors="#666666", labelsize=7)
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.pane.fill = False
            pane.pane.set_edgecolor("#333333")

        for i in range(0, 21, 5):
            ln, = ax.plot(
                [i, i], [0, 20], [0, 0], color=COLOR_GRID, linewidth=0.6, alpha=0.9
            )
            self.fixed_artists.append(ln)
            ln, = ax.plot(
                [0, 20], [i, i], [0, 0], color=COLOR_GRID, linewidth=0.6, alpha=0.9
            )
            self.fixed_artists.append(ln)

        # START zone wire box
        x0, y0, z0 = START_LO
        x1, y1, z1 = START_HI
        edges = [
            ([x0, x1], [y0, y0], [z0, z0]),
            ([x0, x1], [y1, y1], [z0, z0]),
            ([x0, x0], [y0, y1], [z0, z0]),
            ([x1, x1], [y0, y1], [z0, z0]),
            ([x0, x1], [y0, y0], [z1, z1]),
            ([x0, x1], [y1, y1], [z1, z1]),
            ([x0, x0], [y0, y1], [z1, z1]),
            ([x1, x1], [y0, y1], [z1, z1]),
            ([x0, x0], [y0, y0], [z0, z1]),
            ([x1, x1], [y0, y0], [z0, z1]),
            ([x0, x0], [y1, y1], [z0, z1]),
            ([x1, x1], [y1, y1], [z0, z1]),
        ]
        for xs, ys, zs in edges:
            ln, = ax.plot(xs, ys, zs, color=COLOR_START, linewidth=1.2, alpha=0.85)
            self.fixed_artists.append(ln)
        t = ax.text(
            x0, y0, z1 + 0.3, "START", color=COLOR_START, fontsize=9, fontweight="bold"
        )
        self.fixed_artists.append(t)

        # GOAL star + success radius wireframe
        gx, gy, gz = GOAL_POSITION
        self.goal_artist = ax.scatter(
            [gx], [gy], [gz], c=COLOR_GOAL, marker="*", s=self._goal_base_size,
            depthshade=True, zorder=10, edgecolors="white", linewidths=0.5,
        )
        self.fixed_artists.append(self.goal_artist)
        xs, ys, zs = _sphere_mesh(GOAL_POSITION, SUCCESS_RADIUS, n=8)
        wf = ax.plot_wireframe(
            xs, ys, zs, color=COLOR_GOAL, alpha=0.35, linewidth=0.5, rstride=2, cstride=2
        )
        self.fixed_artists.append(wf)
        tg = ax.text(
            gx, gy, gz + 0.8, "GOAL", color=COLOR_GOAL, fontsize=10, fontweight="bold"
        )
        self.fixed_artists.append(tg)

        legend = STORY_BANNER + "\n" + "\n".join(f"• {line}" for line in LEGEND_LINES)
        txt = ax.text2D(
            0.02, 0.02, legend, transform=ax.transAxes, color="#d1d5db",
            fontsize=7, verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="#111827", alpha=0.85, edgecolor="#374151"),
        )
        self.fixed_artists.append(txt)

    def pulse_goal(self, phase: float) -> None:
        if self.goal_artist is not None:
            self.goal_artist.set_sizes([self._goal_base_size + 60 * np.sin(phase)])

    def clear_obstacles(self) -> None:
        _remove_list(self.static_artists)
        _remove_list(self.dynamic_artists)

    def build_static(self, field: ObstacleField) -> None:
        self.clear_obstacles()
        for obs in field.static:
            c = obs.center0
            xs, ys, zs = _sphere_mesh(c, obs.radius, n=10)
            wf = self.ax.plot_wireframe(
                xs, ys, zs, color=COLOR_STATIC, alpha=0.55,
                linewidth=0.7, rstride=2, cstride=2,
            )
            self.static_artists.append(wf)
            lbl = self.ax.text(
                c[0], c[1], c[2] + obs.radius + 0.25, "STATIC",
                color=COLOR_STATIC, fontsize=6, ha="center",
            )
            self.static_artists.append(lbl)

    def update_dynamic(self, field: ObstacleField) -> None:
        _remove_list(self.dynamic_artists)
        t = field.time
        for obs in field.dynamic:
            c = obs.position_at(t)
            xs, ys, zs = _sphere_mesh(c, obs.radius, n=10)
            wf = self.ax.plot_wireframe(
                xs, ys, zs, color=COLOR_DYNAMIC, alpha=0.75,
                linewidth=1.0, rstride=2, cstride=2,
            )
            self.dynamic_artists.append(wf)
            # Motion hint ring in XY
            ring_t = np.linspace(0, 2 * np.pi, 24)
            rx = c[0] + (obs.radius + 0.15) * np.cos(ring_t)
            ry = c[1] + (obs.radius + 0.15) * np.sin(ring_t)
            rz = np.full_like(ring_t, c[2])
            ln, = self.ax.plot(
                rx, ry, rz, color=COLOR_DYNAMIC_EDGE, linewidth=1.2, alpha=0.9
            )
            self.dynamic_artists.append(ln)
            lbl = self.ax.text(
                c[0], c[1], c[2] + obs.radius + 0.35, "MOVING",
                color=COLOR_DYNAMIC, fontsize=7, ha="center", fontweight="bold",
            )
            self.dynamic_artists.append(lbl)
