"""
Phase 2 — UAV marker, velocity arrow, fading trail, 3D label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from visualization.visual_constants import UAV_STYLES


@dataclass
class UAVRenderHandles:
    trail_segments: List = field(default_factory=list)
    body = None
    arrow = None
    label = None


def _remove(handles: UAVRenderHandles) -> None:
    for seg in handles.trail_segments:
        try:
            seg.remove()
        except Exception:
            pass
    handles.trail_segments.clear()
    for attr in ("body", "arrow", "label"):
        obj = getattr(handles, attr)
        if obj is not None:
            try:
                obj.remove()
            except Exception:
                pass
            setattr(handles, attr, None)


class UAVRenderer:
    def __init__(self, ax, max_trail: int = 40) -> None:
        self.ax = ax
        self.max_trail = max_trail

    def clear(self, handles: UAVRenderHandles) -> None:
        _remove(handles)

    def draw(self, handles: UAVRenderHandles, key: str, trail: List[np.ndarray], velocity: np.ndarray) -> None:
        style = UAV_STYLES.get(key, {"color": "#ffffff", "marker": "o", "short": key})
        color = style["color"]
        marker = style["marker"]
        short = style["short"]

        _remove(handles)

        if len(trail) >= 2:
            pts = np.array(trail[-self.max_trail :])
            nseg = len(pts) - 1
            for i in range(nseg):
                alpha = 0.15 + 0.75 * ((i + 1) / nseg)
                ln, = self.ax.plot(
                    [pts[i, 0], pts[i + 1, 0]],
                    [pts[i, 1], pts[i + 1, 1]],
                    [pts[i, 2], pts[i + 1, 2]],
                    color=color,
                    linewidth=2.0,
                    alpha=alpha,
                )
                handles.trail_segments.append(ln)
        elif len(trail) == 1:
            p = trail[0]
            ln, = self.ax.plot([p[0]], [p[1]], [p[2]], color=color, marker="o", alpha=0.8)
            handles.trail_segments.append(ln)

        p = trail[-1]
        handles.body = self.ax.scatter(
            [p[0]], [p[1]], [p[2]],
            c=color, marker=marker, s=160, depthshade=True, zorder=15,
            edgecolors="white", linewidths=0.8,
        )

        spd = float(np.linalg.norm(velocity))
        if spd > 0.05:
            d = velocity / spd * min(1.2, 0.35 + 0.15 * spd)
            handles.arrow = self.ax.quiver(
                p[0], p[1], p[2], d[0], d[1], d[2],
                color=color, linewidth=2, arrow_length_ratio=0.35, alpha=0.95,
            )

        handles.label = self.ax.text(
            p[0], p[1], p[2] + 0.55, short,
            color=color, fontsize=9, fontweight="bold", ha="center", zorder=16,
        )

    def draw_finished(self, handles: UAVRenderHandles, key: str, position: np.ndarray, success: bool) -> None:
        """Dim UAV when episode ended for this agent."""
        color = "#22c55e" if success else "#ef4444"
        if handles.body is not None:
            handles.body.set_alpha(0.35)
        if handles.label is not None:
            handles.label.set_text(f"{UAV_STYLES.get(key, {}).get('short', key)} {'OK' if success else 'X'}")
            handles.label.set_color(color)
