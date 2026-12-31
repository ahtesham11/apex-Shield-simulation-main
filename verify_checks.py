#!/usr/bin/env python3
"""Automated checks for demo requirements (no GUI window)."""
import os
import sys
import time

os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt

from agents.apex_nav_agent import ApexNavAgent
from agents.apf_agent import APFAgent
from environment.obstacles import create_default_field
from environment.uav_env import MAX_STEPS, UAVEnv
from utils.runner import run_episode
from visualization.narrative_panel import NarrativePanel
from visualization.stats_panel import METHOD_ORDER, PAPER_TARGETS, load_benchmark


def default_env() -> UAVEnv:
    env = UAVEnv(obstacle_field=create_default_field(seed=42))
    env.reset([2.0, 2.0, 2.0])
    return env


def test_startup_under_3s() -> bool:
    from visualization.animator import DemoAnimator
    t0 = time.perf_counter()
    anim = DemoAnimator()
    anim.build_figure()
    anim.fig.canvas.draw()
    elapsed = time.perf_counter() - t0
    plt.close(anim.fig)
    print(f"[1] startup draw: {elapsed:.2f}s {'OK' if elapsed < 3 else 'FAIL'}")
    return elapsed < 3.0


def test_apf_local_minimum() -> bool:
    """APF must get trapped by the obstacle sitting on the start->goal line (deterministic scenario)."""
    env = default_env()
    agent = APFAgent()
    agent.reset()
    saw_stuck = False
    obs = env.get_observation()
    while env.step_count < MAX_STEPS:
        obs, _, done, _ = env.step(agent.act(env, obs))
        saw_stuck |= agent.local_minimum
        if done:
            break
    print(f"[2] APF local minimum detected on trap scenario: {saw_stuck} {'OK' if saw_stuck else 'FAIL'}")
    return saw_stuck


def test_apex_reaches_goal() -> bool:
    try:
        res = run_episode(default_env(), ApexNavAgent())
    except FileNotFoundError as e:
        print(f"[3] APEX-NAV checkpoint missing ({e}); run train_rl.py FAIL")
        return False
    print(f"[3] APEX-NAV on trap scenario: success={res.success} path={res.path_length:.1f}m "
          f"{'OK' if res.success else 'FAIL'}")
    return res.success


def test_table_numbers() -> bool:
    """The on-screen table must show the measured benchmark values and the paper's reference values."""
    bench = load_benchmark()
    fig, axes = plt.subplots(1, 4, figsize=(10, 4))
    panel = NarrativePanel(axes[0], axes[1], axes[2], axes[3])
    panel.setup()
    ok = bool(bench)
    for i, name in enumerate(METHOD_ORDER):
        if name not in bench:
            ok = False
            continue
        sr = float(panel._table_texts[i][1].get_text())
        if abs(sr - bench[name]["success_rate_pct"]) > 0.05:
            ok = False
        paper_txt = panel._table_texts[i][3].get_text()
        psr = PAPER_TARGETS[name][0]
        if paper_txt != ("n/a" if psr is None else f"{psr:.1f}"):
            ok = False
    plt.close(fig)
    print(f"[4] table shows measured + paper values: {'OK' if ok else 'FAIL (run run_benchmark.py?)'}")
    return ok


def main() -> None:
    results = [
        test_startup_under_3s(),
        test_apf_local_minimum(),
        test_apex_reaches_goal(),
        test_table_numbers(),
    ]
    print(f"\nPassed {sum(results)}/{len(results)} automated checks")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
