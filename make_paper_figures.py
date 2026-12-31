#!/usr/bin/env python3
"""
Paper-style figures (3D trajectories, 3D bars, radar, Pareto, stress surface, convergence ribbons),
all filled with MEASURED data from this repository.   Run: python make_paper_figures.py
Writes figures_paper/*.png and results/stress_density.csv (obstacle-density stress test).
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment.obstacles import (GOAL_POSITION, START_CENTER, START_HI, START_LO, WORLD_SIZE, ObstacleField,
                                   SphereObstacle, _swept_clearance, create_random_field, sample_free_start)
from environment.uav_env import UAVEnv
from run_benchmark import AGENTS
from utils.runner import run_episode
from visualization import pro3d
from visualization.visual_constants import UAV_STYLES

METHODS = list(AGENTS)
COL = {m: UAV_STYLES[m]["color"] if m in UAV_STYLES else "#f59e0b" for m in METHODS}
OUT = "figures_paper"
os.makedirs(OUT, exist_ok=True)
pro3d.apply_rc("light")
summ = {r["method"]: r for r in csv.DictReader(open("results/summary.csv"))}


# ---- Fig. 8 style: dynamic trajectory comparison (3D) ------------------------------------------
SEED = 1003
rng = np.random.default_rng(SEED)
fig = plt.figure(figsize=(9, 6.4))
ax = fig.add_subplot(111, projection="3d")
pro3d.style_axes3d(ax, WORLD_SIZE)
env0 = UAVEnv(obstacle_field=create_random_field(np.random.default_rng(SEED)), rng=np.random.default_rng(SEED + 10000))
env0.reset()
pro3d.draw_obstacles(ax, env0.obstacle_field.all_obstacles)
for m in METHODS:
    env = UAVEnv(obstacle_field=create_random_field(np.random.default_rng(SEED)), rng=np.random.default_rng(SEED + 10000))
    env.reset()
    ag = AGENTS[m](); ag.reset()
    obs = env.get_observation(); pts = [env.position().copy()]
    while env.step_count < 500:
        obs, _, done, _ = env.step(ag.act(env, obs)); pts.append(env.position().copy())
        if done:
            break
    pro3d.draw_path(ax, np.array(pts), COL[m], f"{m} ({env.path_length:.1f} m)", lw=2.6 if m.startswith("APEX") else 1.4)
extra = pro3d.draw_markers(ax, env0.position(), GOAL_POSITION)
extra += [plt.Line2D([], [], marker="o", ls="", mfc=pro3d.THEMES["light"]["static"], mec="none", ms=8, label="Static obstacle"),
          plt.Line2D([], [], marker="o", ls="", mfc=pro3d.THEMES["light"]["dynamic"], mec="none", ms=8, label="Dynamic obstacle")]
pro3d.finish(fig, ax, "Dynamic trajectory comparison", f"Measured rollouts, scenario seed {SEED}", extra)
fig.savefig(f"{OUT}/paperfig8_trajectory3d.png", bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# ---- Fig. 6 style: training convergence ribbons ---------------------------------------------------
fig = plt.figure(figsize=(8, 5.4))
ax = fig.add_subplot(111, projection="3d")
pro3d.style_chart3d(ax, view=(22, -62))
for k, (m, f) in enumerate([("DDPG", "ddpg"), ("TD3", "td3"), ("APEX-NAV", "apex_nav")]):
    d = json.load(open(f"results/train_{f}.json"))
    st = np.array([e["step"] for e in d]); sr = np.array([e["eval_sr"] for e in d])
    yk = np.full_like(st, k, dtype=float)
    ax.plot(st, yk, sr, c=COL[m], marker="o", ms=4, lw=2.2, label=m, zorder=5)
    ax.plot(st, yk, np.zeros_like(sr), c=COL[m], alpha=0.25, lw=1.2)
    verts = [(st[i], k, 0) for i in range(len(st))] + [(st[i], k, sr[i]) for i in range(len(st) - 1, -1, -1)]
    ax.add_collection3d(Poly3DCollection([verts], facecolors=COL[m], alpha=0.18, linewidths=0))
ax.set_yticks([0, 1, 2], ["DDPG", "TD3", "APEX-NAV"]); ax.set(xlabel="Training steps", zlabel="Eval success (%)")
ax.legend(fontsize=7.5, loc="upper left", frameon=False)
pro3d.chart_title(fig, "Training convergence", "Evaluation success on held-out seeds")
fig.savefig(f"{OUT}/paperfig6_convergence3d.png", bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# ---- Fig. 12 style: multi-metric 3D bar chart ------------------------------------------------------
straight = float(np.linalg.norm(GOAL_POSITION - START_CENTER))
lat = {m: float(summ[m]["lat_mean_ms"]) for m in METHODS}
metrics = {
    "Success": [float(summ[m]["success_rate_pct"]) / 100 for m in METHODS],
    "Safety (1-coll)": [1 - float(summ[m]["collision_rate_pct"]) / 100 for m in METHODS],
    "Path efficiency": [min(1.0, straight / float(summ[m]["mean_path_m"])) for m in METHODS],
    "Speed (1/latency)": [min(lat.values()) / lat[m] for m in METHODS],
}
fig = plt.figure(figsize=(9, 5.8))
ax = fig.add_subplot(111, projection="3d")
pro3d.style_chart3d(ax, view=(24, -55))
for j, (name, vals) in enumerate(metrics.items()):
    for i, m in enumerate(METHODS):
        ax.bar3d(i, j, 0, 0.6, 0.5, vals[i], color=COL[m], alpha=0.95, shade=True, edgecolor="white", linewidth=0.3)
ax.set_xticks(np.arange(len(METHODS)) + 0.3, METHODS, fontsize=7, rotation=-35, ha="left", rotation_mode="anchor")
ax.set_yticks(np.arange(len(metrics)) + 0.25, list(metrics), fontsize=7); ax.set_zlabel("Normalised score")
ax.set_zlim(0, 1.05)
pro3d.chart_title(fig, "Multi-metric benchmark", "100 random scenarios, scores normalised to [0, 1]")
fig.savefig(f"{OUT}/paperfig12_bars3d.png", bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# ---- Fig. 20 style: radar --------------------------------------------------------------------------
labels = list(metrics)
ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist(); ang += ang[:1]
fig = plt.figure(figsize=(5.5, 5.5)); ax = fig.add_subplot(111, polar=True)
for i, m in enumerate(METHODS):
    v = [metrics[k][i] for k in labels]; v += v[:1]
    ax.plot(ang, v, c=COL[m], lw=2.2 if m.startswith("APEX") else 1.2, label=m); ax.fill(ang, v, c=COL[m], alpha=0.07)
ax.set_xticks(ang[:-1], labels, fontsize=8); ax.set_ylim(0, 1); ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=7)
ax.set_title("Performance radar (measured)", pad=18)
fig.tight_layout(); fig.savefig(f"{OUT}/paperfig20_radar.png"); plt.close(fig)

# ---- Fig. 14 style: Pareto (path vs success) --------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.8, 4.2))
for m in METHODS:
    ax.errorbar(float(summ[m]["mean_path_m"]), float(summ[m]["success_rate_pct"]),
                yerr=[[float(summ[m]["success_rate_pct"]) - float(summ[m]["ci_lo_pct"])], [float(summ[m]["ci_hi_pct"]) - float(summ[m]["success_rate_pct"])]],
                fmt="o", c=COL[m], capsize=3, ms=8, label=m)
ax.set(xlabel="Mean path length (m)  <- better", ylabel="Success rate (%)  better ->", title="Pareto trade-off (upper-left is best)")
ax.invert_xaxis(); ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/paperfig14_pareto.png"); plt.close(fig)

# ---- Fig. 15 style: obstacle-density stress test (new experiment) ----------------------------------------
DENS, N_EP, S0 = [0, 4, 8, 12], 30, 6000
CSV = "results/stress_density.csv"


def dense_env(seed, extra):
    rng = np.random.default_rng(seed)
    f = create_random_field(rng)
    tries = 0
    while extra > 0 and tries < 2000:
        tries += 1
        o = SphereObstacle(center0=rng.uniform([2.5, 2.5, 1.5], [14.0, 14.0, 8.5]), radius=float(rng.uniform(0.5, 1.2)))
        corners = [np.array([x, y, z]) for x in (START_LO[0], START_HI[0]) for y in (START_LO[1], START_HI[1])
                   for z in (START_LO[2], START_HI[2])] + [START_CENTER]
        if _swept_clearance(o, GOAL_POSITION) >= 1.5 and all(_swept_clearance(o, c) >= 1.2 for c in corners):
            f.static.append(o); extra -= 1
    env = UAVEnv(obstacle_field=f, rng=np.random.default_rng(seed + 10000))
    env.reset(sample_free_start(rng, f))
    return env


if not os.path.exists(CSV):
    rows = []
    for m in METHODS:
        ag = AGENTS[m]()
        for d in DENS:
            res = [run_episode(dense_env(S0 + s, d), ag, time_it=False) for s in range(N_EP)]
            rows.append({"method": m, "extra_obstacles": d, "episodes": N_EP,
                         "success_rate_pct": round(100 * np.mean([r.success for r in res]), 1),
                         "collision_rate_pct": round(100 * np.mean([r.collision for r in res]), 1)})
            print(rows[-1], flush=True)
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
st = list(csv.DictReader(open(CSV)))
Z = np.array([[float(next(r for r in st if r["method"] == m and int(r["extra_obstacles"]) == d)["success_rate_pct"])
               for d in DENS] for m in METHODS])
fig = plt.figure(figsize=(8.5, 5.8)); ax = fig.add_subplot(111, projection="3d")
pro3d.style_chart3d(ax, view=(26, -60))
X, Y = np.meshgrid(DENS, np.arange(len(METHODS)))
sf = ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.95, edgecolor="white", linewidth=0.4, antialiased=True)
ax.set_yticks(range(len(METHODS)), METHODS, fontsize=7); ax.set_xticks(DENS)
ax.set(xlabel="Extra static obstacles", zlabel="Success (%)", zlim=(0, 100))
cb = fig.colorbar(sf, ax=ax, shrink=0.55, pad=0.14, aspect=22); cb.set_label("Success (%)", fontsize=8); cb.ax.tick_params(labelsize=7)
pro3d.chart_title(fig, "Obstacle-density stress test", "Measured success rate vs. added static obstacles")
fig.savefig(f"{OUT}/paperfig15_density3d.png", bbox_inches="tight", pad_inches=0.15); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.8, 4))
for i, m in enumerate(METHODS):
    ax.plot(DENS, Z[i], marker="o", c=COL[m], lw=2.2 if m.startswith("APEX") else 1.2, label=m)
ax.set(xlabel="Extra static obstacles (baseline 6-8 static + 2-3 dynamic)", ylabel="Success rate (%)", ylim=(0, 102))
ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_title("Obstacle-density stress test")
fig.tight_layout(); fig.savefig(f"{OUT}/paperfig15_density2d.png"); plt.close(fig)
print("written to", OUT)
