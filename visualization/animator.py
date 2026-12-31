"""
APEX-NAV demo animator — thin shell over SceneController (Phases 1, 2, 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec

from environment.lidar import cast_rays, nearest_beam_indices
from environment.obstacles import WORLD_SIZE
from environment.uav_env import UAVEnv
from physics.iifds import IIFDSController, default_iifds
from visualization.feature_panel import FeaturePanel
from visualization.final_slide import FinalSlide
from visualization.scene_controller import SceneController
from visualization.narrative_panel import NarrativePanel
from visualization.visual_constants import BG, STORY_BANNER


@dataclass
class UAVVisual:
    key: str
    color: str
    marker: str
    env: UAVEnv
    agent: object
    trail: List[np.ndarray] = field(default_factory=list)
    finished: bool = False
    last_info: dict = field(default_factory=dict)


@dataclass
class DemoAnimator:
    fig: object = None
    ax3d: object = None
    ax_inset: object = None
    scene: SceneController = None
    stats: NarrativePanel = None
    features: FeaturePanel = None
    anim: FuncAnimation = None
    uavs: Dict[str, UAVVisual] = field(default_factory=dict)
    iifds_controller: IIFDSController = field(default_factory=default_iifds)
    paused: bool = False
    force_mode: Optional[str] = None
    overlay_text: object = None
    lidar_lines: list = field(default_factory=list)
    force_quiver: list = field(default_factory=list)
    label_text: object = None
    pulse_phase: float = 0.0
    final_slide: FinalSlide | None = None
    show_lidar: bool = True
    show_features: bool = False
    show_help: bool = False
    story_text: object = None
    help_overlay: object = None
    transition_overlay: object = None

    def build_figure(self) -> None:
        self.fig = plt.figure(figsize=(18, 10), facecolor=BG)
        self.fig.subplots_adjust(top=0.88, bottom=0.06, left=0.05, right=0.98)

        self.fig.text(
            0.5, 0.96,
            "APEX-NAV: Deep RL for Autonomous UAV Navigation",
            ha="center", va="top", color="white", fontsize=14, fontweight="bold",
        )
        self.fig.text(
            0.5, 0.925,
            "Jawad Muhammad Khan Afridi | Muhammad Mudassar Asmat",
            ha="center", va="top", color="#94a3b8", fontsize=10,
        )
        self.story_text = self.fig.text(
            0.5, 0.895, STORY_BANNER,
            ha="center", va="top", color="#fbbf24", fontsize=10, style="italic",
        )

        self.final_slide = FinalSlide(self.fig)
        gs = GridSpec(12, 5, figure=self.fig, wspace=0.28, hspace=0.45)

        self.ax3d = self.fig.add_subplot(gs[:, 0:3], projection="3d", facecolor=BG)
        
        # Narrative panel axes
        ax_legend = self.fig.add_subplot(gs[0:3, 3:5])
        ax_status = self.fig.add_subplot(gs[3:6, 3:5])
        ax_log = self.fig.add_subplot(gs[6:9, 3:5])
        ax_table = self.fig.add_subplot(gs[9:12, 3:5])

        # Top-down inset over lower-left of 3D view (figure coordinates)
        self.ax_inset = self.fig.add_axes([0.07, 0.10, 0.22, 0.26], facecolor="#111827")
        self.ax_inset.set_title("Map (XY)", color="white", fontsize=8)

        self.scene = SceneController(self.ax3d, self.ax_inset)
        self.scene.setup()

        self.stats = NarrativePanel(ax_legend, ax_status, ax_log, ax_table)
        self.stats.setup()
        
        # Hidden feature panel axes (toggled by P)
        self.ax_features = self.fig.add_axes([0.65, 0.3, 0.3, 0.4])
        self.ax_features.set_visible(False)
        self.features = FeaturePanel(self.ax_features)
        self.features.setup()

        self.label_text = self.ax3d.text2D(
            0.02, 0.92, "", transform=self.ax3d.transAxes, color="#fbbf24",
            fontsize=11, fontweight="bold",
        )

        help_txt = (
            "HELP (Press H to hide)\n"
            "----------------------\n"
            "SPACE: Pause / Resume\n"
            "R: Restart Demo\n"
            "1-5: Solo Methods\n"
            "P: Toggle Features\n"
            "L: Toggle LiDAR Rays\n"
            "H: Toggle Help\n"
            "S: Save Screenshot\n"
            "Q: Quit Demo"
        )
        self.help_overlay = self.ax3d.text2D(
            0.05, 0.50, help_txt, transform=self.ax3d.transAxes,
            color="#ffffff", fontsize=10, fontweight="bold",
            bbox=dict(facecolor="#111827", alpha=0.85, edgecolor="#fbbf24", boxstyle="round,pad=1")
        )
        self.help_overlay.set_visible(False)
        
        self.transition_overlay = self.ax3d.text2D(
            0.5, 0.5, "", transform=self.ax3d.transAxes,
            color="#fbbf24", fontsize=24, fontweight="bold", ha="center", va="center",
            bbox=dict(facecolor="#000000", alpha=0.8, edgecolor="#fbbf24", boxstyle="round,pad=1")
        )
        self.transition_overlay.set_visible(False)

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def rebuild_world(self, field) -> None:
        """Call when obstacle field changes between episodes."""
        self.scene.bind_field(field)

    def _on_key(self, event) -> None:
        key = (event.key or "").lower()
        if key in (" ", "space"):
            self.paused = not self.paused
            print("Paused" if self.paused else "Resumed")
        elif key == "r":
            if self.final_slide:
                self.final_slide.hide()
            self.force_mode = "restart"
        elif event.key == "1":
            self.force_mode = "apf"
        elif event.key == "2":
            self.force_mode = "td3"
        elif event.key == "3":
            self.force_mode = "apex"
        elif event.key == "4":
            self.force_mode = "iifds"
        elif event.key == "5":
            self.force_mode = "ddpg"
        elif key == "l":
            self.show_lidar = not self.show_lidar
            print(f"LiDAR overlay: {'ON' if self.show_lidar else 'OFF'}")
        elif key == "h":
            self.show_help = not self.show_help
            self.help_overlay.set_visible(self.show_help)
            print(f"Help overlay: {'ON' if self.show_help else 'OFF'}")
        elif key == "p":
            self.show_features = not self.show_features
            self.ax_features.set_visible(self.show_features)
            print(f"Feature Panel: {'ON' if self.show_features else 'OFF'}")
        elif key == "s":
            self._save_screenshot()
        elif key in ("q", "escape"):
            print("Quit")
            plt.close(self.fig)

    def show_final_slide(self) -> None:
        if self.final_slide:
            self.final_slide.show()

    def _save_screenshot(self) -> None:
        from pathlib import Path
        out = Path(__file__).resolve().parent.parent / "results"
        out.mkdir(parents=True, exist_ok=True)
        n = len(list(out.glob("screenshot_*.png"))) + 1
        path = out / f"screenshot_{n:03d}.png"
        self.fig.savefig(path, dpi=120, facecolor=self.fig.get_facecolor())
        print(f"Screenshot saved: {path}")

    def draw_lidar(self, env: UAVEnv) -> None:
        for ln in self.lidar_lines:
            ln.remove()
        self.lidar_lines = []
        if not self.show_lidar:
            return
        p = env.position()
        dists, ends = cast_rays(p, env.obstacle_field)
        idx = nearest_beam_indices(dists, 8)
        for i in idx:
            ln, = self.ax3d.plot(
                [p[0], ends[i, 0]], [p[1], ends[i, 1]], [p[2], ends[i, 2]],
                linestyle="--", color="#ffffff", linewidth=0.7, alpha=0.45,
            )
            self.lidar_lines.append(ln)

    def draw_forces(self, env: UAVEnv, apf_ctrl) -> None:
        for q in self.force_quiver:
            q.remove()
        self.force_quiver = []
        p = env.position()
        f_apf = apf_ctrl.total_force(p, env.obstacle_field)
        v_iifds = self.iifds_controller.modulated_velocity(p, env.obstacle_field)
        scale = 0.45
        if np.linalg.norm(f_apf) > 0.05:
            q1 = self.ax3d.quiver(
                p[0], p[1], p[2], f_apf[0], f_apf[1], f_apf[2],
                color="#ef4444", linewidth=1.5, arrow_length_ratio=0.3, length=scale,
            )
            self.force_quiver.append(q1)
        if np.linalg.norm(v_iifds) > 0.05:
            q2 = self.ax3d.quiver(
                p[0], p[1], p[2], v_iifds[0], v_iifds[1], v_iifds[2],
                color="#3b82f6", linewidth=1.5, arrow_length_ratio=0.3, length=scale,
            )
            self.force_quiver.append(q2)

    def flash(self, success: bool) -> None:
        color = "#22c55e" if success else "#ef4444"
        msg = "SUCCESS ✓" if success else "COLLISION ✗"
        if self.overlay_text:
            self.overlay_text.remove()
        self.overlay_text = self.ax3d.text2D(
            0.35, 0.55, msg, transform=self.ax3d.transAxes,
            fontsize=22, fontweight="bold", color=color,
            bbox=dict(facecolor="#000000", alpha=0.75, edgecolor=color),
        )

    def clear_flash(self) -> None:
        if self.overlay_text:
            self.overlay_text.remove()
            self.overlay_text = None

    def render_frame(self, field, pulse_phase: float) -> None:
        self.scene.update_frame(self.uavs, field, pulse_phase)
