#!/usr/bin/env python3
"""
APEX-NAV live demo — run: python demo.py

Episodes 1-5:   APF
Episodes 6-8:   IIFDS
Episodes 9-11:  DDPG
Episodes 12-14: TD3
Episodes 15-17: APEX-NAV
Episodes 18-20: APF + TD3 + APEX-NAV (comparison)

Keys: SPACE pause | R restart | 1-5 select method | Q quit
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Stable GUI backend (avoids Qt/Wayland plugin issues on Linux)
import matplotlib

if not os.environ.get("MPLBACKEND"):
    for _backend in ("TkAgg", "Qt5Agg", "QtAgg", "GTK3Agg"):
        try:
            matplotlib.use(_backend, force=True)
            break
        except (ImportError, ValueError):
            continue

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import matplotlib.pyplot as plt

from agents.apex_nav_agent import ApexNavAgent
from agents.apf_agent import APFAgent
from agents.ddpg_agent import DDPGAgent
from agents.iifds_agent import IIFDSAgent
from agents.td3_agent import TD3Agent
from environment.obstacles import GOAL_POSITION, create_random_field, sample_free_start

_scenario_counter = 0
from environment.uav_env import DT, MAX_STEPS, UAVEnv
from visualization.animator import DemoAnimator, UAVVisual
from visualization.metrics_tracker import MetricsTracker
from utils.episode_log import EpisodeLog

TOTAL_EPISODES = 20
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FPS_INTERVAL_MS = 50
PAUSE_FRAMES = 40  # 2 s at 20 FPS

# Keep reference so FuncAnimation is not garbage-collected before plt.show()
_ANIMATION = None


@dataclass
class DemoState:
    episode: int = 1
    frame_in_episode: int = 0
    pause_frames_left: int = 0
    phase: str = "apf"
    episode_reward: float = 0.0
    pending_next: bool = False
    per_uav_reward: Dict[str, float] = field(default_factory=dict)
    apf_agent: APFAgent = field(default_factory=APFAgent)
    logged_events: set = field(default_factory=set)


def phase_for_episode(ep: int) -> str:
    if ep <= 5:
        return "apf"
    if ep <= 8:
        return "iifds"
    if ep <= 11:
        return "ddpg"
    if ep <= 14:
        return "td3"
    if ep <= 17:
        return "apex"
    return "compare"


def active_method_for_phase(phase: str) -> str:
    return {
        "apf": "APF",
        "iifds": "IIFDS",
        "ddpg": "DDPG",
        "td3": "TD3",
        "apex": "APEX-NAV",
        "compare": "APEX-NAV",
    }[phase]


def setup_uavs(anim: DemoAnimator, phase: str, state: DemoState) -> None:
    anim.scene.clear_uavs()
    anim.uavs.clear()
    anim.clear_flash()
    for ln in anim.lidar_lines:
        ln.remove()
    anim.lidar_lines = []
    for q in anim.force_quiver:
        q.remove()
    anim.force_quiver = []

    # A new random scenario per episode; all UAVs of an episode share it.
    global _scenario_counter
    _scenario_counter += 1
    rng = np.random.default_rng(_scenario_counter)
    shared_field = create_random_field(rng)
    base_start = sample_free_start(rng, shared_field)
    anim.rebuild_world(shared_field)

    def add(key, color, marker, agent, offset):
        env = UAVEnv(obstacle_field=shared_field)
        start = base_start + np.array(offset, dtype=np.float64)
        env.reset(start)
        u = UAVVisual(key, color, marker, env, agent)
        u.finished = False
        anim.uavs[key] = u
        p = env.position()
        u.trail = [p.copy()]
        anim.scene.register_uav(key)
        agent.reset()
        u.last_info = {
            "distance_to_goal": float(np.linalg.norm(p - GOAL_POSITION)),
            "speed": 0.0,
            "obstacles_avoided": 0,
            "success": False,
            "collision": False,
        }

    state.per_uav_reward = {}

    if phase == "apf":
        anim.story_text.set_text("Classical APF — watch for LOCAL MINIMUM")
        add("APF", "#fb923c", "^", APFAgent(), [0, 0, 0])
    elif phase == "iifds":
        anim.story_text.set_text("Flow field (IIFDS) — flow field direction")
        add("IIFDS", "#a78bfa", "s", IIFDSAgent(), [0, 0, 0])
    elif phase == "ddpg":
        anim.story_text.set_text("RL baseline (DDPG) — may cut corners")
        add("DDPG", "#f472b6", "D", DDPGAgent(), [0, 0, 0])
    elif phase == "td3":
        anim.story_text.set_text("Strong RL (TD3) — smoother paths")
        add("TD3", "#22d3ee", "o", TD3Agent(), [0, 0, 0])
    elif phase == "apex":
        anim.story_text.set_text("Hybrid (APEX-NAV) — learned β gate")
        add("APEX-NAV", "#84cc16", "*", ApexNavAgent(), [0, 0, 0])
    else:
        anim.story_text.set_text("Compare: Split trails APF vs TD3 vs APEX + live path length")
        add("APF", "#fb923c", "^", APFAgent(), [0, 0, 0])
        add("TD3", "#22d3ee", "o", TD3Agent(), [0.5, 0, 0])
        add("APEX-NAV", "#84cc16", "*", ApexNavAgent(), [0, 0.5, 0])


def _episode_complete(phase: str, uavs: Dict[str, UAVVisual]) -> bool:
    if phase == "compare":
        return all(getattr(u, "finished", False) for u in uavs.values())
    u = next(iter(uavs.values()))
    return bool(getattr(u, "finished", False))


def run_demo() -> None:
    global _ANIMATION

    anim = DemoAnimator()
    t_build = __import__("time").perf_counter()
    anim.build_figure()
    anim.fig.canvas.draw()
    anim.fig.canvas.flush_events()
    print(f"Window ready in {__import__('time').perf_counter() - t_build:.2f}s")
    episode_log = EpisodeLog(output_dir=Path(RESULTS_DIR))
    state = DemoState()
    state.phase = phase_for_episode(state.episode)
    setup_uavs(anim, state.phase, state)
    anim.stats.set_method_status(active_method_for_phase(state.phase), state.phase)

    def _start_next_episode():
        nonlocal state
        anim.clear_flash()
        anim.transition_overlay.set_visible(False)
        if state.phase != "compare":
            anim.stats.mark_completed(active_method_for_phase(state.phase))

        state.episode += 1
        state.frame_in_episode = 0
        state.episode_reward = 0.0
        state.pending_next = False

        if state.episode > TOTAL_EPISODES:
            summary_path = episode_log.write_summary(anim.stats.metrics)
            summary_txt = episode_log.summary_text(anim.stats.metrics)
            print("\n" + summary_txt)
            print(f"Summary CSV: {summary_path}")
            anim.show_final_slide()
            anim.label_text.set_text("Episode 20 complete — see final results slide")
            anim.paused = True
            return

        state.phase = phase_for_episode(state.episode)
        setup_uavs(anim, state.phase, state)
        anim.stats.set_method_status(active_method_for_phase(state.phase), state.phase)

    def update(_frame):
        nonlocal state

        if anim.force_mode == "restart":
            if anim.final_slide:
                anim.final_slide.hide()
            state = DemoState()
            anim.stats.completed.clear()
            anim.stats.metrics = MetricsTracker()
            episode_log.rows.clear()
            for line in anim.stats.reward_lines.values():
                line.set_data([], [])
            state.phase = phase_for_episode(state.episode)
            setup_uavs(anim, state.phase, state)
            anim.force_mode = None
            anim.clear_flash()
            anim.paused = False
            anim.stats.set_method_status(active_method_for_phase(state.phase), state.phase)
            return []

        if anim.force_mode in ("apf", "td3", "apex", "iifds", "ddpg"):
            state = DemoState()
            state.phase = anim.force_mode
            setup_uavs(anim, state.phase, state)
            anim.force_mode = None
            anim.clear_flash()
            anim.paused = False
            anim.stats.set_method_status(active_method_for_phase(state.phase), state.phase)
            return []

        if anim.paused:
            return []

        if state.pending_next:
            if state.pause_frames_left > 0:
                state.pause_frames_left -= 1
                return []
            _start_next_episode()
            return []

        anim.pulse_phase += 0.15

        primary = (
            anim.uavs.get("APEX-NAV")
            or anim.uavs.get("TD3")
            or anim.uavs.get("IIFDS")
            or anim.uavs.get("DDPG")
            or anim.uavs.get("APF")
        )

        for key, u in anim.uavs.items():
            if getattr(u, "finished", False):
                continue

            obs = u.env.get_observation()
            action = u.agent.act(u.env, obs)
            _, r, done, info = u.env.step(action)
            state.per_uav_reward[key] = state.per_uav_reward.get(key, 0.0) + r
            if state.phase != "compare":
                state.episode_reward += r

            p = u.env.position()
            u.trail.append(p.copy())
            if len(u.trail) > 40:
                u.trail = u.trail[-40:]
            u.last_info = info
            if done or u.env.step_count >= MAX_STEPS:
                u.finished = True

        field = primary.env.obstacle_field
        anim.render_frame(field, anim.pulse_phase)
        anim.draw_lidar(primary.env)

        apf_ctrl = state.apf_agent.controller
        for u in anim.uavs.values():
            if isinstance(u.agent, APFAgent):
                apf_ctrl = u.agent.controller
                break
        anim.draw_forces(primary.env, apf_ctrl)
        anim.features.update(primary.env, apf_ctrl)

        labels = []
        sim_time = state.frame_in_episode * DT
        for key, u in anim.uavs.items():
            if isinstance(u.agent, APFAgent) and u.agent.local_minimum:
                lbl = f"{key}: LOCAL MINIMUM"
                labels.append(lbl)
                if f"loc_min_{key}" not in state.logged_events:
                    anim.stats.log_event(lbl, sim_time)
                    state.logged_events.add(f"loc_min_{key}")
            elif hasattr(u.agent, "status_label"):
                lbl = u.agent.status_label()
                if lbl:
                    labels.append(lbl)
                    if f"status_{key}_{lbl}" not in state.logged_events:
                        anim.stats.log_event(f"{key}: {lbl}", sim_time)
                        state.logged_events.add(f"status_{key}_{lbl}")
        anim.label_text.set_text("\n".join(labels))

        last_info = primary.last_info
        beta = (
            primary.agent.beta_value
            if isinstance(primary.agent, ApexNavAgent)
            else 0.0
        )
        fmag = float(np.linalg.norm(apf_ctrl.total_force(primary.env.position(), primary.env.obstacle_field)))
        method_name = active_method_for_phase(state.phase)
        compare_paths = None
        if state.phase == "compare":
            compare_paths = {k: u.env.path_length for k, u in anim.uavs.items()}
        anim.stats.update_live_stats(
            episode=state.episode,
            total_episodes=TOTAL_EPISODES,
            method=method_name,
            distance=last_info["distance_to_goal"],
            speed=last_info["speed"],
            path_length=primary.env.path_length,
            compare_paths=compare_paths,
        )
        anim.stats.set_method_status(active_method_for_phase(state.phase), state.phase)
        state.frame_in_episode += 1

        if _episode_complete(state.phase, anim.uavs):
            if state.phase == "compare":
                for key, u in anim.uavs.items():
                    ok = u.last_info.get("success", False)
                    col = u.last_info.get("collision", False)
                    anim.stats.record_episode(
                        key,
                        ok,
                        u.env.path_length,
                        state.per_uav_reward.get(key, 0.0),
                        u.env.step_count,
                    )
                    episode_log.append(
                        state.episode, key, ok, col,
                        u.env.path_length, state.per_uav_reward.get(key, 0.0),
                        u.env.step_count, u.last_info["distance_to_goal"],
                    )
                    anim.stats.append_reward(key, state.per_uav_reward.get(key, 0.0))
                    
                    if ok and f"success_{key}" not in state.logged_events:
                        anim.stats.log_event(f"{key} REACHED GOAL", state.frame_in_episode * DT)
                        state.logged_events.add(f"success_{key}")
                    if col and f"col_{key}" not in state.logged_events:
                        anim.stats.log_event(f"{key} COLLISION", state.frame_in_episode * DT)
                        state.logged_events.add(f"col_{key}")
                
                any_ok = any(u.last_info.get("success") for u in anim.uavs.values())
                any_col = any(u.last_info.get("collision") for u in anim.uavs.values())
                anim.flash(any_ok and not any_col)
            else:
                u = next(iter(anim.uavs.values()))
                ok = u.last_info.get("success", False)
                collision = u.last_info.get("collision", False)
                method_name = active_method_for_phase(state.phase)
                
                if ok and f"success_{method_name}" not in state.logged_events:
                    anim.stats.log_event(f"{method_name} REACHED GOAL", state.frame_in_episode * DT)
                    state.logged_events.add(f"success_{method_name}")
                if collision and f"col_{method_name}" not in state.logged_events:
                    anim.stats.log_event(f"{method_name} COLLISION", state.frame_in_episode * DT)
                    state.logged_events.add(f"col_{method_name}")

                anim.stats.record_episode(
                    method_name,
                    ok,
                    u.env.path_length,
                    state.episode_reward,
                    u.env.step_count,
                )
                episode_log.append(
                    state.episode, method_name, ok, collision,
                    u.env.path_length, state.episode_reward,
                    u.env.step_count, u.last_info["distance_to_goal"],
                )
                anim.stats.append_reward(method_name, state.episode_reward)
                anim.flash(ok and not collision)

            state.pending_next = True
            state.pause_frames_left = PAUSE_FRAMES
            if state.episode < TOTAL_EPISODES:
                next_phase = phase_for_episode(state.episode + 1)
                next_method = active_method_for_phase(next_phase)
                anim.transition_overlay.set_text(f"Episode {state.episode + 1} / {TOTAL_EPISODES} — {next_method}")
                anim.transition_overlay.set_visible(True)

        return []

    from matplotlib.animation import FuncAnimation

    plt.ion()
    _ANIMATION = FuncAnimation(
        anim.fig,
        update,
        interval=FPS_INTERVAL_MS,
        blit=False,
        cache_frame_data=False,
    )
    anim.anim = _ANIMATION
    plt.show(block=True)


if __name__ == "__main__":
    print("APEX-NAV Demo — Jawad Muhammad Khan Afridi, Muhammad Mudassar Asmat")
    print("Controls: SPACE pause | R restart | 1-5 methods | L LiDAR | S screenshot | Q quit")
    run_demo()
