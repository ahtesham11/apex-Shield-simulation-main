#!/usr/bin/env python3
"""
Ablations for APEX-NAV (evaluated on seeded random scenarios):
  1. fixed beta sweep (replaces the learned gate by a constant) vs the learned gate
  2. robustness to LiDAR noise for all methods

Run: python run_ablation.py [--episodes 50]
Writes results/ablation_beta.csv and results/ablation_noise.csv (+ PNG plots when matplotlib is available).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.apex_nav_agent import ApexNavAgent
from agents.rl.checkpoint import load_actor
from run_benchmark import AGENTS
from utils.runner import evaluate
from visualization.stats_panel import METHOD_ORDER

BETAS = [0.0, 0.3, 0.5, 0.7, 1.0]
NOISES = [0.0, 0.1, 0.3, 0.5]


def stats(res):
    n = len(res)
    ok = [r.path_length for r in res if r.success]
    return {
        "success_rate_pct": round(100 * sum(r.success for r in res) / n, 1),
        "collision_rate_pct": round(100 * sum(r.collision for r in res) / n, 1),
        "mean_path_m": round(float(np.mean(ok)), 2) if ok else "",
    }


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=2000)
    args = ap.parse_args()
    seeds = list(range(args.seed0, args.seed0 + args.episodes))
    out = Path("results")
    out.mkdir(exist_ok=True)

    beta_rows = []
    for b in BETAS + ["learned"]:
        if b == "learned":
            factory = ApexNavAgent
        else:
            factory = lambda b=b: ApexNavAgent(load_actor("apex_nav", fixed_beta=b))
        row = {"beta": b, **stats(evaluate(factory, seeds))}
        beta_rows.append(row)
        print("beta", row)
    write(out / "ablation_beta.csv", beta_rows)

    noise_rows = []
    for name in METHOD_ORDER:
        for sd in NOISES:
            row = {"method": name, "lidar_noise_std_m": sd, **stats(evaluate(AGENTS[name], seeds, sd))}
            noise_rows.append(row)
            print(row)
    write(out / "ablation_noise.csv", noise_rows)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        labels = [str(r["beta"]) for r in beta_rows]
        ax[0].bar(labels, [r["success_rate_pct"] for r in beta_rows], color="#84cc16")
        ax[0].set(title="APEX-NAV: success vs beta", xlabel="beta", ylabel="success %", ylim=(0, 100))
        for name in METHOD_ORDER:
            rr = [r for r in noise_rows if r["method"] == name]
            ax[1].plot(NOISES, [r["success_rate_pct"] for r in rr], marker="o", label=name)
        ax[1].set(title="Success vs LiDAR noise", xlabel="noise std (m)", ylabel="success %", ylim=(0, 100))
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "ablation.png", dpi=120)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print("Saved ablation CSVs to results/")


if __name__ == "__main__":
    main()
