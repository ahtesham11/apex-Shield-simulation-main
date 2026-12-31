#!/usr/bin/env python3
"""
Headless benchmark on seeded random scenarios (same scenarios for every method).

Run: python run_benchmark.py [--episodes 100] [--seed0 1000] [--noise 0.0]
Writes results/summary.csv (read by the GUI panels) and results/episodes.csv.
"""
import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.apex_nav_agent import ApexNavAgent
from agents.apex_shield_agent import ApexShieldAgent
from agents.apf_agent import APFAgent
from agents.ddpg_agent import DDPGAgent
from agents.iifds_agent import IIFDSAgent
from agents.td3_agent import TD3Agent
from utils.runner import evaluate
from visualization.stats_panel import METHOD_ORDER, PAPER_TARGETS

AGENTS = {
    "APF": APFAgent,
    "IIFDS": IIFDSAgent,
    "DDPG": DDPGAgent,
    "TD3": TD3Agent,
    "APEX-NAV": ApexNavAgent,
    "APEX-Shield": ApexShieldAgent,  # our extension, not in the paper
}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--noise", type=float, default=0.0, help="LiDAR noise std (m)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    seeds = list(range(args.seed0, args.seed0 + args.episodes))

    summary, episodes = [], []
    for name in AGENTS:
        res = evaluate(AGENTS[name], seeds, args.noise)
        n = len(res)
        k = sum(r.success for r in res)
        coll = sum(r.collision for r in res)
        ok_paths = [r.path_length for r in res if r.success]
        lat = np.concatenate([r.latency_ms for r in res]) if res else np.zeros(1)
        lo, hi = wilson(k, n)
        psr, pp = PAPER_TARGETS.get(name, (None, None))
        summary.append({
            "method": name,
            "episodes": n,
            "success_rate_pct": round(100 * k / n, 1),
            "ci_lo_pct": round(lo, 1),
            "ci_hi_pct": round(hi, 1),
            "collision_rate_pct": round(100 * coll / n, 1),
            "mean_path_m": round(float(np.mean(ok_paths)), 2) if ok_paths else "",
            "std_path_m": round(float(np.std(ok_paths)), 2) if ok_paths else "",
            "mean_steps": round(float(np.mean([r.steps for r in res])), 1),
            "lat_mean_ms": round(float(lat.mean()), 3),
            "lat_p50_ms": round(float(np.percentile(lat, 50)), 3),
            "lat_p95_ms": round(float(np.percentile(lat, 95)), 3),
            "lat_p99_ms": round(float(np.percentile(lat, 99)), 3),
            "paper_sr_pct": "" if psr is None else psr,
            "paper_path_m": "" if pp is None else pp,
        })
        for s, r in zip(seeds, res):
            episodes.append({
                "method": name, "seed": s, "success": int(r.success),
                "collision": int(r.collision), "path_m": round(r.path_length, 3),
                "reward": round(r.reward, 3), "steps": r.steps,
                "distance_final_m": round(r.final_distance, 3),
            })
        s = summary[-1]
        print(f"{name:9} SR={s['success_rate_pct']:5.1f}% [{s['ci_lo_pct']:.1f},{s['ci_hi_pct']:.1f}] "
              f"coll={s['collision_rate_pct']:5.1f}% path={s['mean_path_m']}m "
              f"lat={s['lat_mean_ms']}ms (n={n})")

    for fname, rows in (("summary.csv", summary), ("episodes.csv", episodes)):
        with open(out / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"Saved {out / 'summary.csv'} and {out / 'episodes.csv'}")


if __name__ == "__main__":
    main()
