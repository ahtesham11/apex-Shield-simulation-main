"""
Right-hand Narrative panel replacing the cramped stats/features stack.
Provides storytelling elements: Legend, Live Status, Event Log, Reference Table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from visualization.metrics_tracker import MetricsTracker
from visualization.stats_panel import METHOD_ORDER, PAPER_TARGETS, fmt_ref, load_benchmark
from visualization.visual_constants import BG, UAV_STYLES, LEGEND_LINES

@dataclass
class NarrativePanel:
    ax_legend: object
    ax_status: object
    ax_log: object
    ax_table: object
    
    metrics: MetricsTracker = field(default_factory=MetricsTracker)
    event_log: List[str] = field(default_factory=list)
    method_status: Dict[str, str] = field(default_factory=dict)
    completed: set = field(default_factory=set)
    
    _status_text: object | None = None
    _log_text: object | None = None
    _table_texts: List = field(default_factory=list)
    
    def setup(self) -> None:
        for ax in (self.ax_legend, self.ax_status, self.ax_log, self.ax_table):
            ax.set_facecolor(BG)
            ax.axis("off")

        # --- 1. Legend ---
        self.ax_legend.set_title("Legend", color="#fbbf24", fontsize=11, fontweight="bold", pad=2, loc="left")
        y0 = 0.90
        for i, line in enumerate(LEGEND_LINES):
            self.ax_legend.text(0.02, y0 - i*0.14, line, color="#e5e7eb", fontsize=7, transform=self.ax_legend.transAxes)
            
        y0_uav = y0 - len(LEGEND_LINES)*0.14 - 0.05
        self.ax_legend.text(0.02, y0_uav, "UAV Types:", color="#94a3b8", fontsize=7, transform=self.ax_legend.transAxes)
        for i, method in enumerate(METHOD_ORDER):
            style = UAV_STYLES[method]
            self.ax_legend.text(0.05, y0_uav - (i+1)*0.10, f"{style['marker']} {method}", color=style['color'], fontsize=7, transform=self.ax_legend.transAxes)

        # --- 2. Live Status ---
        self.ax_status.set_title("Live Status", color="#fbbf24", fontsize=11, fontweight="bold", pad=2, loc="left")
        self._status_text = self.ax_status.text(
            0.02, 0.95, "Initializing...", color="#e5e7eb", fontsize=9,
            verticalalignment="top", family="monospace", transform=self.ax_status.transAxes
        )

        # --- 3. Event Log ---
        self.ax_log.set_title("Event Log", color="#fbbf24", fontsize=11, fontweight="bold", pad=2, loc="left")
        self._log_text = self.ax_log.text(
            0.02, 0.95, "", color="#94a3b8", fontsize=8,
            verticalalignment="top", family="monospace", transform=self.ax_log.transAxes
        )
        self.log_event("Simulation started")

        # --- 4. Benchmark table: measured (offline benchmark) next to the paper's reference ---
        bench = load_benchmark()
        n_eps = int(next(iter(bench.values())).get("episodes", 0)) if bench else 0
        title = f"Benchmark (measured, n={n_eps}) vs Paper" if bench else "Paper reference (run run_benchmark.py for measured)"
        self.ax_table.set_title(title, color="#94a3b8", fontsize=9, pad=2, loc="left")
        headers = ["Method", "SR%", "Path m", "Paper SR", "Status"]
        col_x = [0.02, 0.30, 0.46, 0.64, 0.82]

        for j, h in enumerate(headers):
            self.ax_table.text(
                col_x[j], 0.85, h, color="#6b7280", fontsize=8, fontweight="bold",
                transform=self.ax_table.transAxes,
            )

        self._table_texts = []
        for i, name in enumerate(METHOD_ORDER):
            y = 0.65 - i * 0.14
            color = UAV_STYLES[name]["color"]
            psr, _ = PAPER_TARGETS[name]
            m = bench.get(name)
            sr_txt = f"{m['success_rate_pct']:.1f}" if m else "--"
            path_txt = f"{m['mean_path_m']:.1f}" if m else "--"
            row = []
            for j, txt in enumerate([name, sr_txt, path_txt, fmt_ref(psr), "WAITING"]):
                t = self.ax_table.text(
                    col_x[j], y, txt, color=color if j == 0 else "#9ca3af",
                    fontsize=8, transform=self.ax_table.transAxes,
                )
                row.append(t)
            self._table_texts.append(row)
    def log_event(self, message: str, sim_time: float = 0.0) -> None:
        """Add an event to the scrolling log."""
        if sim_time > 0:
            ts = f"t={sim_time:.1f}s "
        else:
            ts = ""
        self.event_log.append(f"{ts}{message}")
        if len(self.event_log) > 10:  # Keep last 10 lines
            self.event_log = self.event_log[-10:]
        if self._log_text:
            self._log_text.set_text("\n".join(self.event_log))

    def set_method_status(self, active: str, phase: str) -> None:
        phase_runners = {
            "apf": {"APF"},
            "iifds": {"IIFDS"},
            "ddpg": {"DDPG"},
            "td3": {"TD3"},
            "apex": {"APEX-NAV"},
            "compare": {"APF", "TD3", "APEX-NAV"},
        }
        running = phase_runners.get(phase, {active})
        for i, name in enumerate(METHOD_ORDER):
            if name in running:
                st = "RUNNING"
            elif name in self.completed:
                st = "DONE"
            else:
                st = "WAITING"
            self.method_status[name] = st
            if i < len(self._table_texts):
                self._table_texts[i][4].set_text(st)

    def mark_completed(self, method: str) -> None:
        self.completed.add(method)

    def record_episode(self, method: str, success: bool, path_length: float, reward: float, steps: int) -> None:
        self.metrics.record(method, success, path_length, reward, steps)

    def update_live_stats(
        self,
        episode: int,
        total_episodes: int,
        method: str,
        distance: float,
        speed: float,
        path_length: float = 0.0,
        compare_paths: Dict[str, float] | None = None,
        **kwargs,
    ) -> None:
        extra = ""
        if compare_paths:
            apf_p = compare_paths.get("APF", 0.0)
            td3_p = compare_paths.get("TD3", 0.0)
            apex_p = compare_paths.get("APEX-NAV", 0.0)
            extra = f"\nCompare paths:\n  APF:  {apf_p:.1f}m\n  TD3:  {td3_p:.1f}m\n  APEX: {apex_p:.1f}m"
        
        txt = (
            f"Episode: {episode}/{total_episodes} | {method}\n\n"
            f"Path Length:  {path_length:.2f} m\n"
            f"Dist to Goal: {distance:.2f} m\n"
            f"Speed:        {speed:.2f} m/s\n"
            f"{extra}"
        )
        if self._status_text is not None:
            self._status_text.set_text(txt)

    def append_reward(self, method: str, value: float) -> None:
        pass # Not using reward plot in Narrative Panel
