"""More paper-style figures (APF surface, spatio-temporal tubes, LiDAR cloud, clearance, robustness, distributions).

Run: python make_paper_figures2.py   -> figures_paper/paperfig*.png
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from environment.obstacles import GOAL_POSITION, WORLD_SIZE, create_random_field
from environment.uav_env import UAVEnv
from run_benchmark import AGENTS
from visualization import pro3d
from visualization.visual_constants import UAV_STYLES

METHODS = list(AGENTS)
COL = {m: UAV_STYLES[m]["color"] if m in UAV_STYLES else "#f59e0b" for m in METHODS}
OUT = "figures_paper"
os.makedirs(OUT, exist_ok=True)
pro3d.apply_rc("light")
T_ = pro3d.THEMES["light"]
SEED = 1003


def save3d(fig, name):
    fig.savefig(f"{OUT}/{name}", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def make_env():
    env = UAVEnv(obstacle_field=create_random_field(np.random.default_rng(SEED)), rng=np.random.default_rng(SEED + 10000))
    env.reset()
    return env


def rollout(m, record=None):
    env = make_env()
    ag = AGENTS[m](); ag.reset()
    obs = env.get_observation()
    P, clr, snaps = [env.position().copy()], [], []
    while env.step_count < 500:
        obs, _, done, _ = env.step(ag.act(env, obs))
        P.append(env.position().copy())
        clr.append(env.obstacle_field.min_distance_to_surface(env.position()))
        if record:
            snaps.append(record(env))
        if done:
            break
    return env, np.array(P), np.array(clr), snaps


# ---- Fig. 3 style: APF potential surface (z = goal height slice) -------------------------------
env = make_env()
obst = env.obstacle_field.all_obstacles
zs = float(env.position()[2])
X, Y = np.meshgrid(np.linspace(0, 14, 120), np.linspace(0, 14, 120))
U = 0.5 * 0.4 * ((X - GOAL_POSITION[0]) ** 2 + (Y - GOAL_POSITION[1]) ** 2 + (zs - GOAL_POSITION[2]) ** 2)
for o in obst:
    c = o.center0
    d = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (zs - c[2]) ** 2) - o.radius
    d = np.maximum(d, 0.15)
    U += np.where(d < 3.0, 0.5 * 6.0 * (1 / d - 1 / 3.0) ** 2, 0.0)
U = np.minimum(U, np.percentile(U, 97))
fig = plt.figure(figsize=(8.5, 5.8)); ax = fig.add_subplot(111, projection="3d")
pro3d.style_chart3d(ax, view=(30, -58))
s = ax.plot_surface(X, Y, U, cmap="viridis", linewidth=0, antialiased=True, rcount=120, ccount=120)
ax.contour(X, Y, U, 12, zdir="z", offset=0, cmap="viridis", alpha=0.7, linewidths=0.8)
ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="Potential U"); ax.set_zlim(bottom=0)
cb = fig.colorbar(s, ax=ax, shrink=0.55, pad=0.14, aspect=22); cb.set_label("Potential U", fontsize=8); cb.ax.tick_params(labelsize=7)
pro3d.chart_title(fig, "APF potential field", "Attractive + repulsive terms at goal height slice")
save3d(fig, "paperfig3_apf_surface.png")

# ---- Fig. 9 style: spatio-temporal tubes (x, y, t) -------------------------------------------------
fig = plt.figure(figsize=(8.5, 6)); ax = fig.add_subplot(111, projection="3d")
pro3d.style_chart3d(ax, view=(22, -55))
T = np.arange(0, 500) * env.dt if hasattr(env, "dt") else np.arange(0, 500) * 0.05
th = np.linspace(0, 2 * np.pi, 20)
for o in obst:
    if not o.is_dynamic:
        continue
    pts = np.array([o.position_at(t) for t in T[::10]])
    for k in range(0, len(pts), 3):
        ax.plot(pts[k, 0] + o.radius * np.cos(th), pts[k, 1] + o.radius * np.sin(th), np.full_like(th, T[::10][k]), c=T_["dynamic"], alpha=0.35, lw=0.8)
    ax.plot(pts[:, 0], pts[:, 1], T[::10], c="#b91c1c", lw=1.6)
for m in ["APF", "TD3", "APEX-NAV", "APEX-Shield"]:
    _, P, _, _ = rollout(m)
    ax.plot(P[:, 0], P[:, 1], np.arange(len(P)) * T[1], c=COL[m], lw=2.4, label=m)
ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="time (s)")
ax.legend(fontsize=7.5, loc="upper left", frameon=False)
pro3d.chart_title(fig, "Spatio-temporal obstacle tubes", "Dynamic obstacles (red) and UAV paths in (x, y, t)")
save3d(fig, "paperfig9_spacetime_tubes.png")

# ---- Fig. 13 style: simulated LiDAR point cloud ------------------------------------------------------
env, P, _, _ = rollout("APEX-Shield")
pos = P[len(P) // 2]
rng = np.random.default_rng(0)
az, el = np.meshgrid(np.linspace(-np.pi, np.pi, 240), np.linspace(-0.6, 0.6, 32))
dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
hit = np.full(len(dirs), np.inf)
for o in obst:
    oc = o.center0 - pos
    b = dirs @ oc
    disc = b ** 2 - (oc @ oc - o.radius ** 2)
    t = np.where(disc > 0, b - np.sqrt(np.maximum(disc, 0)), np.inf)
    hit = np.minimum(hit, np.where(t > 0, t, np.inf))
ok = hit < 10
cloud = pos + dirs[ok] * (hit[ok, None] + rng.normal(0, 0.05, (ok.sum(), 1)))
fig = plt.figure(figsize=(9, 6.4)); ax = fig.add_subplot(111, projection="3d")
pro3d.style_axes3d(ax, WORLD_SIZE)
for o in obst:
    pro3d.shaded_sphere(ax, o.center0, o.radius, T_["dynamic"] if o.is_dynamic else T_["static"], alpha=0.12, n=20)
sc = ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c=hit[ok], s=5, cmap="turbo", depthshade=False, linewidths=0)
ax.scatter(*pos, marker="^", c="#f59e0b", s=90, edgecolor=T_["text"], linewidth=0.8, depthshade=False, label="UAV")
pro3d.finish(fig, ax, "Simulated LiDAR point cloud", "10 m range, 5 cm Gaussian noise, 240 x 32 rays", None, legend_cols=1)
cb = fig.colorbar(sc, cax=fig.add_axes([0.07, 0.22, 0.014, 0.32]))
cb.set_label("range (m)", fontsize=8); cb.outline.set_edgecolor(T_["grid"]); cb.ax.tick_params(labelsize=7)
save3d(fig, "paperfig13_lidar_cloud.png")

# ---- Clearance over time (safety margin) -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for m in METHODS:
    _, _, clr, _ = rollout(m)
    ax.plot(np.arange(len(clr)) * 0.05, clr, c=COL[m], lw=2 if m.startswith("APEX") else 1.1, label=m)
ax.axhline(0, c="k", lw=0.8); ax.set(xlabel="time (s)", ylabel="clearance to nearest obstacle (m)", title="Safety clearance, seed 1003")
ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/paperfig_clearance.png"); plt.close(fig)

# ---- Fig. 16/17 style: shield authority surface w(r_min, goal progress stalled) -----------------------
R_ON, R_OFF = 4.0, 1.5
r = np.linspace(0, 6, 100); beta = np.linspace(0.1, 0.9, 100)
Rg, Bg = np.meshgrid(r, beta)
w = np.clip((R_ON - Rg) / (R_ON - R_OFF), 0, 1)
fig = plt.figure(figsize=(8.5, 5.8)); ax = fig.add_subplot(111, projection="3d")
pro3d.style_chart3d(ax, view=(28, -125))
s = ax.plot_surface(Rg, Bg, Bg * (1 - w), cmap="coolwarm", linewidth=0, antialiased=True, rcount=100, ccount=100)
ax.set(xlabel="closest LiDAR range (m)", ylabel="learned gate beta", zlabel="effective beta")
cb = fig.colorbar(s, ax=ax, shrink=0.55, pad=0.14, aspect=22); cb.set_label("effective beta", fontsize=8); cb.ax.tick_params(labelsize=7)
pro3d.chart_title(fig, "APEX-Shield: learned authority vs. obstacle proximity", "Effective gate beta falls as the shield takes control")
save3d(fig, "paperfig17_shield_surface.png")

# ---- Fig. 21 style: robustness to LiDAR noise (3D bars) -----------------------------------------------
rows = list(csv.DictReader(open("results/ablation_noise.csv")))
ms = [m for m in METHODS if any(r["method"] == m for r in rows)]
noises = sorted({float(r["lidar_noise_std_m"]) for r in rows})
fig = plt.figure(figsize=(8.5, 5.8)); ax = fig.add_subplot(111, projection="3d")
pro3d.style_chart3d(ax, view=(24, -55))
for i, m in enumerate(ms):
    for j, n in enumerate(noises):
        v = float(next(r for r in rows if r["method"] == m and float(r["lidar_noise_std_m"]) == n)["success_rate_pct"])
        ax.bar3d(j, i, 0, 0.6, 0.6, v, color=COL[m], alpha=0.95, shade=True, edgecolor="white", linewidth=0.3)
ax.set_xticks(np.arange(len(noises)) + 0.3, [str(n) for n in noises]); ax.set_yticks(np.arange(len(ms)) + 0.3, ms, fontsize=7)
ax.set(xlabel="LiDAR noise sigma (m)", zlabel="Success (%)", zlim=(0, 100))
pro3d.chart_title(fig, "Robustness to sensor noise", "50 episodes per cell; APEX-Shield not included")
save3d(fig, "paperfig21_noise_robustness.png")

# ---- Path-length distribution (violin) --------------------------------------------------------------------
ep = list(csv.DictReader(open("results/episodes.csv")))
data = [[float(e["path_m"]) for e in ep if e["method"] == m and e["success"] == "1"] for m in METHODS]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
vp = ax.violinplot(data, showmedians=True)
for b, m in zip(vp["bodies"], METHODS):
    b.set_facecolor(COL[m]); b.set_alpha(0.6)
ax.set_xticks(range(1, len(METHODS) + 1), METHODS, fontsize=8)
ax.set(ylabel="path length of successful episodes (m)", title="Path-length distribution, 100 scenarios")
ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/paperfig_path_violin.png"); plt.close(fig)
print("done")
