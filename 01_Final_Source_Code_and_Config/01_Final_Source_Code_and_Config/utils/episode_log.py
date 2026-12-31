"""CSV episode logging for assignment / report export."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from visualization.stats_panel import METHOD_ORDER, PAPER_TARGETS
from visualization.metrics_tracker import MetricsTracker


@dataclass
class EpisodeLog:
    output_dir: Path = field(default_factory=lambda: Path("results"))
    rows: List[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "episodes.csv"

    def append(
        self,
        episode: int,
        method: str,
        success: bool,
        collision: bool,
        path_m: float,
        reward: float,
        steps: int,
        distance_final: float,
    ) -> None:
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "episode": episode,
            "method": method,
            "success": int(success),
            "collision": int(collision),
            "path_m": round(path_m, 3),
            "reward": round(reward, 3),
            "steps": steps,
            "distance_final_m": round(distance_final, 3),
            "paper_sr": PAPER_TARGETS.get(method, (0, 0))[0],
            "paper_path_m": PAPER_TARGETS.get(method, (0, 0))[1],
        }
        self.rows.append(row)
        self._write_csv()

    def _write_csv(self) -> None:
        if not self.rows:
            return
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)

    def write_summary(self, metrics: MetricsTracker) -> Path:
        path = self.output_dir / "summary_live.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "method",
                    "live_sr_pct",
                    "live_path_m",
                    "episodes",
                    "paper_sr_pct",
                    "paper_path_m",
                ]
            )
            for name in METHOD_ORDER:
                m = metrics.get(name)
                psr, pp = PAPER_TARGETS[name]
                writer.writerow(
                    [
                        name,
                        f"{m.success_rate:.1f}",
                        f"{m.mean_path:.1f}",
                        m.episodes,
                        psr,
                        pp,
                    ]
                )
        return path

    def summary_text(self, metrics: MetricsTracker) -> str:
        lines = ["=== APEX-NAV Live Results ==="]
        for name in METHOD_ORDER:
            m = metrics.get(name)
            psr, pp = PAPER_TARGETS[name]
            lines.append(
                f"{name:10}  live SR={m.success_rate:5.1f}%  path={m.mean_path:5.1f}m  "
                f"| paper SR={psr}% path={pp}m  (n={m.episodes})"
            )
        lines.append(f"\nSaved: {self.csv_path}")
        return "\n".join(lines)
