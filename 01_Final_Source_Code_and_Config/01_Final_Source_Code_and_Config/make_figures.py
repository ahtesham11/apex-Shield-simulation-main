#!/usr/bin/env python3
"""Generate paper figures from results/ and a trajectory example. Run: python make_figures.py"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment.obstacles import GOAL_POSITION
from run_benchmark import AGENTS
from utils.runner import make_random_env
from visualization import pro3d
from visualization.stats_panel import METHOD_ORDER, PAPER_TARGETS, TIER_COLORS

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


summ = {r["method"]: r for r in rows("results/summary.csv")}
cols = [TIER_COLORS[m] for m in METHOD_ORDER]
x = np.arange(len(METHOD_ORDER))

# Fig 1: success rate (measured with 95% CI vs paper)
fig, ax = plt.subplots(figsize=(6, 3.8))
sr = [float(summ[m]["success_rate_pct"]) for m in METHOD_ORDER]
lo = [sr[i] - float(summ[m]["ci_lo_pct"]) for i, m in enumerate(METHOD_ORDER)]
hi = [float(summ[m]["ci_hi_pct"]) - sr[i] for i, m in enumerate(METHOD_ORDER)]
ax.bar(x, sr, yerr=[lo, hi], color=cols, capsize=4, label="Measured (95% Wilson CI)")
px = [i for i, m in enumerate(METHOD_ORDER) if PAPER_TARGETS[m][0] is not None]
ax.scatter(px, [PAPER_TARGETS[METHOD_ORDER[i]][0] for i in px], marker="D", c="k", zorder=5, label="Paper Table 1")
ax.set_xticks(x, METHOD_ORDER); ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 105); ax.legend(loc="lower right")
ax.set_title("Success rate on 100 random scenarios")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_success_rate.png"); plt.close(fig)

# Fig 2: path length of successful episodes
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(x, [float(summ[m]["mean_path_m"]) for m in METHOD_ORDER], yerr=[float(summ[m]["std_path_m"]) for m in METHOD_ORDER],
       color=cols, capsize=4)
ax.axhline(13.9, ls="--", c="gray", label="Paper APEX-NAV (13.9 m)")
ax.set_xticks(x, METHOD_ORDER); ax.set_ylabel("Mean path length (m)"); ax.legend(); ax.set_title("Path length (successful episodes)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_path_length.png"); plt.close(fig)

# Fig 3: collision rate and latency
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].bar(x, [float(summ[m]["collision_rate_pct"]) for m in METHOD_ORDER], color=cols)
ax[0].set_xticks(x, METHOD_ORDER, fontsize=8); ax[0].set_ylabel("Collision rate (%)"); ax[0].set_title("Collisions")
ax[1].bar(x, [float(summ[m]["lat_mean_ms"]) for m in METHOD_ORDER],
          yerr=[[0] * 5, [float(summ[m]["lat_p99_ms"]) - float(summ[m]["lat_mean_ms"]) for m in METHOD_ORDER]], color=cols, capsize=4)
ax[1].set_xticks(x, METHOD_ORDER, fontsize=8); ax[1].set_ylabel("Latency per act() (ms)"); ax[1].set_title("Measured latency (mean, bar to p99)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_collision_latency.png"); plt.close(fig)

# Fig 4: training curves
fig, ax = plt.subplots(figsize=(6, 3.8))
for name, f in (("DDPG", "ddpg"), ("TD3", "td3"), ("APEX-NAV", "apex_nav")):
    d = json.load(open(f"results/train_{f}.json"))
    ax.plot([e["step"] for e in d], [e["eval_sr"] for e in d], marker="o", ms=3, label=name, c=TIER_COLORS[name])
ax.set_xlabel("Training steps"); ax.set_ylabel("Eval success (%) on 30 held-out seeds"); ax.legend(); ax.set_title("Training curves")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_training_curves.png"); plt.close(fig)

# Fig 5/6: ablations
b = rows("results/ablation_beta.csv")
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar([r["beta"] for r in b], [float(r["success_rate_pct"]) for r in b], color="#84cc16")
ax.set_xlabel("beta (fixed) / learned gate"); ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 105); ax.set_title("APEX-NAV: beta ablation (50 episodes)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_beta_ablation.png"); plt.close(fig)

n = rows("results/ablation_noise.csv")
fig, ax = plt.subplots(figsize=(6, 3.8))
for m in METHOD_ORDER:
    r = [q for q in n if q["method"] == m]
    ax.plot([float(q["lidar_noise_std_m"]) for q in r], [float(q["success_rate_pct"]) for q in r], marker="o", label=m, c=TIER_COLORS[m])
ax.set_xlabel("LiDAR noise std (m)"); ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 105); ax.legend(fontsize=8)
ax.set_title("Robustness to LiDAR noise")
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_noise_robustness.png"); plt.close(fig)

# Fig 7: trajectories (top-down + side) on a benchmark scenario
SEED = 1003
pro3d.apply_rc("light")
T3 = pro3d.THEMES["light"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
env0 = make_random_env(SEED)
for ax, (i, j, xl, yl) in zip(axes, [(0, 1, "x (m)", "y (m)"), (0, 2, "x (m)", "z (m)")]):
    for o in env0.obstacle_field.all_obstacles:
        col = T3["dynamic"] if o.is_dynamic else T3["static"]
        ax.add_patch(plt.Circle((o.center0[i], o.center0[j]), o.radius, facecolor=col, edgecolor=col, alpha=0.55, lw=1.2))
    ax.plot(GOAL_POSITION[i], GOAL_POSITION[j], "*", c="#16a34a", ms=16, mec=T3["text"])
    ax.set_xlim(0, 20 if i == 0 else 10); ax.set_ylim(0, 20 if j == 1 else 10); ax.set_aspect("equal")
    ax.set_facecolor(T3["floor"]); ax.grid(color="white", lw=1.0)
    for sp in ax.spines.values():
        sp.set_color(T3["grid"])
    ax.set_axisbelow(True); ax.set_xlabel(xl); ax.set_ylabel(yl)
for m in METHOD_ORDER:
    env = make_random_env(SEED)
    ag = AGENTS[m](); ag.reset()
    pts = [env.position().copy()]
    obs = env.get_observation()
    while env.step_count < 500:
        obs, _, done, _ = env.step(ag.act(env, obs))
        pts.append(env.position().copy())
        if done:
            break
    P = np.array(pts)
    axes[0].plot(P[:, 0], P[:, 1], c=TIER_COLORS[m], label=f"{m} ({env.path_length:.1f} m)")
    axes[1].plot(P[:, 0], P[:, 2], c=TIER_COLORS[m])
axes[0].legend(fontsize=7, loc="upper left"); axes[0].set_title(f"Top view, scenario seed {SEED}"); axes[1].set_title("Side view (grey static, red dynamic at t=0)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_trajectories.png"); plt.close(fig)
print("figures written to", OUT)
