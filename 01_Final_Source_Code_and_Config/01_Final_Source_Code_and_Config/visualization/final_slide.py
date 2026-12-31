"""Final summary slide after episode 20."""

from __future__ import annotations

from typing import List

import numpy as np

from visualization.stats_panel import METHOD_ORDER, PAPER_TARGETS, TIER_COLORS, load_benchmark

BG = "#0a0a0a"


class FinalSlide:
    def __init__(self, fig) -> None:
        self.fig = fig
        self.ax = None
        self.visible = False
        self._artists: List = []

    def show(self) -> None:
        if self.visible:
            return
        self.visible = True
        self.ax = self.fig.add_axes([0.08, 0.08, 0.84, 0.84], facecolor=BG)
        self.ax.axis("off")

        self.ax.text(
            0.5, 0.92, "APEX-NAV: Final Results",
            ha="center", va="top", color="white", fontsize=18, fontweight="bold",
            transform=self.ax.transAxes,
        )
        names = METHOD_ORDER
        bench = load_benchmark()
        if bench:
            srs = [bench.get(n, {}).get("success_rate_pct", 0.0) for n in names]
            n_eps = int(next(iter(bench.values())).get("episodes", 0))
            best = max(names, key=lambda n: bench.get(n, {}).get("success_rate_pct", 0.0))
            subtitle = f"Measured on {n_eps} seeded random scenarios: best = {best} ({max(srs):.1f}%)"
        else:
            srs = [PAPER_TARGETS[n][0] or 0.0 for n in names]
            subtitle = "Paper reference values (run run_benchmark.py for measured results)"
        self.ax.text(
            0.5, 0.84, subtitle,
            ha="center", va="top", color="#84cc16", fontsize=13, fontweight="bold",
            transform=self.ax.transAxes,
        )

        colors = [TIER_COLORS[n] for n in names]
        x = np.arange(len(names))
        bars = self.ax.bar(
            x, srs, color=colors, width=0.55, edgecolor="white", linewidth=0.6
        )
        self._artists.extend(bars)
        ref_x = [i for i, n in enumerate(names) if PAPER_TARGETS[n][0] is not None]
        ref_y = [PAPER_TARGETS[names[i]][0] for i in ref_x]
        ref = self.ax.scatter(ref_x, ref_y, marker="D", color="white", edgecolor="black", zorder=5, label="Paper (Table 1)")
        self._artists.append(ref)
        self.ax.legend(loc="lower right", fontsize=8, facecolor="#1f2937", labelcolor="white")
        self.ax.set_xlim(-0.6, len(names) - 0.4)
        self.ax.set_ylim(0, 105)
        self.ax.set_xticks(x)
        self.ax.set_xticklabels(names, color="white", fontsize=10)
        self.ax.set_ylabel("Success Rate (%)", color="#aaaaaa", fontsize=11)
        self.ax.tick_params(axis="y", colors="#888888")
        for spine in self.ax.spines.values():
            spine.set_color("#444444")

        for bar, sr in zip(bars, srs):
            self.ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{sr:.1f}%",
                ha="center",
                va="bottom",
                color="white",
                fontsize=10,
                fontweight="bold",
            )

        self.ax.text(
            0.5, 0.08,
            "Jawad Muhammad Khan Afridi  |  Muhammad Mudassar Asmat\n"
            "Press R to restart demo",
            ha="center", va="bottom", color="#94a3b8", fontsize=10,
            transform=self.ax.transAxes,
        )
        self.fig.canvas.draw_idle()

    def hide(self) -> None:
        if not self.visible or self.ax is None:
            return
        self.visible = False
        self.ax.remove()
        self.ax = None
        self._artists.clear()
