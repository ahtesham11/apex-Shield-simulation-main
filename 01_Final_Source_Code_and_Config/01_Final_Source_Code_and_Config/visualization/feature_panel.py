"""
Live feature-extraction pipeline visualization (assignment requirement).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from environment.features import FeatureBundle, extract_features
from environment.uav_env import UAVEnv
from physics.apf import APFController


@dataclass
class FeaturePanel:
    ax: object
    _bars: object | None = None
    _title: object | None = None
    _caption: object | None = None

    def setup(self) -> None:
        self.ax.set_facecolor("#0a0a0a")
        self.ax.set_title("Feature Pipeline (live)", color="white", fontsize=9, pad=4)
        groups = ["Kin (9)", "LiDAR (24)", "Prior (9)"]
        x = np.arange(len(groups))
        self._bars = self.ax.bar(x, [0, 0, 0], color=["#60a5fa", "#e2e8f0", "#f97316"], width=0.55)
        self.ax.set_xticks(x, groups, color="#aaaaaa", fontsize=7)
        self.ax.set_ylim(0, 1.05)
        self.ax.tick_params(axis="y", colors="#666666", labelsize=7)
        self.ax.set_ylabel("mean |feature|", color="#888888", fontsize=7)
        for spine in self.ax.spines.values():
            spine.set_color("#333333")
        self._caption = self.ax.text(
            0.02, 0.02, "", transform=self.ax.transAxes, color="#94a3b8",
            fontsize=6, verticalalignment="bottom",
        )

    def update(self, env: UAVEnv, apf_ctrl: APFController | None = None) -> FeatureBundle:
        bundle = extract_features(env, apf=apf_ctrl)
        vals = [
            float(np.mean(np.abs(bundle.kinematic))),
            float(np.mean(bundle.lidar)),
            float(np.mean(np.abs(bundle.physics_prior))),
        ]
        for bar, v in zip(self._bars, vals):
            bar.set_height(v)
        self._caption.set_text(
            f"obs dim={len(bundle.observation)}  "
            f"min LiDAR={bundle.lidar.min():.2f}  "
            f"‖F_apf‖={np.linalg.norm(bundle.physics_prior[0:3]):.2f}"
        )
        return bundle
