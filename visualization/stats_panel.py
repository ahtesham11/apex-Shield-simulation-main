"""Shared method order, colors, paper reference values and measured benchmark results."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional, Tuple

from visualization.visual_constants import UAV_STYLES

METHOD_ORDER = ["APF", "IIFDS", "DDPG", "TD3", "APEX-NAV"]

# (success rate %, mean path length m) from Table 1 of the paper.
# IIFDS is not a row of Table 1 (the paper only reports its ~18% path reduction over IFDS), so it has no reference value.
PAPER_TARGETS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "APF": (64.1, 85.2),
    "IIFDS": (None, None),
    "DDPG": (84.2, 62.4),
    "TD3": (98.0, 14.2),
    "APEX-NAV": (99.0, 13.9),
}

TIER_COLORS = {name: UAV_STYLES[name]["color"] for name in METHOD_ORDER}

BENCHMARK_CSV = Path(__file__).resolve().parents[1] / "results" / "summary.csv"


def fmt_ref(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def load_benchmark(path: Path = BENCHMARK_CSV) -> Dict[str, Dict[str, float]]:
    """Measured results written by run_benchmark.py (empty dict if it has not been run yet)."""
    if not path.exists():
        return {}
    out: Dict[str, Dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["method"]] = {k: float(v) for k, v in row.items() if k != "method" and v not in ("", None)}
    # Ignore files written by older versions with a different schema.
    if any("success_rate_pct" not in v for v in out.values()):
        return {}
    return out
