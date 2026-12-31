#!/usr/bin/env python3
"""Professional 3D environment figures: scene + trajectories (light/dark) and LiDAR scan.

Run: python make_3d_environment.py   -> figures_paper/env3d_*.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment.obstacles import GOAL_POSITION, WORLD_SIZE, create_random_field
from environment.uav_env import UAVEnv
from run_benchmark import AGENTS
from visualization import pro3d
from visualization.visual_constants import UAV_STYLES

SEED = 1003
OUT = "figures_paper"
os.makedirs(OUT, exist_ok=True)
METHODS = list(AGENTS)
COL = {m: UAV_STYLES[m]["color"] if m in UAV_STYLES else "#f59e0b" for m in METHODS}


def make_env():
    env = UAVEnv(obstacle_field=create_random_field(np.random.default_rng(SEED)), rng=np.random.default_rng(SEED + 10000))
    env.reset()
    return env


def rollout(m):
    env = make_env()
    ag = AGENTS[m](); ag.reset()
    obs = env.get_observation()
    P = [env.position().copy()]
    while env.step_count < 500:
        obs, _, done, _ = env.step(ag.act(env, obs))
        P.append(env.position().copy())
        if done:
            break
    return env, np.array(P)


def scene(theme):
    pro3d.apply_rc(theme)
    fig = plt.figure(figsize=(9, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    pro3d.style_axes3d(ax, WORLD_SIZE, theme)
    env0 = make_env()
    pro3d.draw_obstacles(ax, env0.obstacle_field.all_obstacles, theme)
    for m in METHODS:
        env, P = rollout(m)
        pro3d.draw_path(ax, P, COL[m], f"{m} ({env.path_length:.1f} m)", lw=2.6 if m.startswith("APEX") else 1.4, theme=theme)
    extra = pro3d.draw_markers(ax, env0.position(), GOAL_POSITION, theme)
    t = pro3d.THEMES[theme]
    extra += [plt.Line2D([], [], marker="o", ls="", mfc=t["static"], mec="none", ms=8, label="Static obstacle"),
              plt.Line2D([], [], marker="o", ls="", mfc=t["dynamic"], mec="none", ms=8, label="Dynamic obstacle")]
    pro3d.finish(fig, ax, "UAV navigation in a cluttered 3D environment",
                 f"Scenario seed {SEED}  |  {WORLD_SIZE[0]:.0f} x {WORLD_SIZE[1]:.0f} x {WORLD_SIZE[2]:.0f} m arena  |  "
                 "dashed lines: dynamic obstacle motion", extra, theme, legend_cols=4)
    fig.savefig(f"{OUT}/env3d_scene_{theme}.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def lidar(theme="light"):
    pro3d.apply_rc(theme)
    t = pro3d.THEMES[theme]
    env, P = rollout("APEX-Shield")
    pos = P[len(P) // 2]
    obst = env.obstacle_field.all_obstacles
    rng = np.random.default_rng(0)
    az, el = np.meshgrid(np.linspace(-np.pi, np.pi, 240), np.linspace(-0.6, 0.6, 32))
    dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
    hit = np.full(len(dirs), np.inf)
    for o in obst:
        oc = o.center0 - pos
        b = dirs @ oc
        disc = b ** 2 - (oc @ oc - o.radius ** 2)
        tt = np.where(disc > 0, b - np.sqrt(np.maximum(disc, 0)), np.inf)
        hit = np.minimum(hit, np.where(tt > 0, tt, np.inf))
    ok = hit < 10
    cloud = pos + dirs[ok] * (hit[ok, None] + rng.normal(0, 0.05, (ok.sum(), 1)))
    fig = plt.figure(figsize=(9, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    pro3d.style_axes3d(ax, WORLD_SIZE, theme)
    for o in obst:
        pro3d.shaded_sphere(ax, o.center0, o.radius, t["dynamic"] if o.is_dynamic else t["static"], alpha=0.12, n=20)
    sc = ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], c=hit[ok], s=5, cmap="turbo", depthshade=False, linewidths=0)
    ax.plot(P[: len(P) // 2 + 1, 0], P[: len(P) // 2 + 1, 1], P[: len(P) // 2 + 1, 2], c=COL["APEX-Shield"], lw=2)
    ax.scatter(*pos, marker="^", c="#f59e0b", s=90, edgecolor=t["text"], linewidth=0.8, depthshade=False, label="UAV")
    pro3d.finish(fig, ax, "Simulated 3D LiDAR scan", "10 m range, 5 cm Gaussian noise, 240 x 32 rays", None, theme, legend_cols=1)
    cax = fig.add_axes([0.07, 0.22, 0.014, 0.32])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("range (m)", fontsize=8); cb.outline.set_edgecolor(t["grid"]); cb.ax.tick_params(labelsize=7)
    fig.savefig(f"{OUT}/env3d_lidar_{theme}.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    for th in ("light", "dark"):
        scene(th)
    lidar("light")
    print("written to", OUT)
