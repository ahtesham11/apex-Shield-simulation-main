"""Shared episode runner used by the benchmark, ablations and tests."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from environment.obstacles import create_random_field
from environment.uav_env import MAX_STEPS, UAVEnv


@dataclass
class EpisodeResult:
    success: bool
    collision: bool
    path_length: float
    reward: float
    steps: int
    final_distance: float
    latency_ms: List[float]


def run_episode(env: UAVEnv, agent, max_steps: int = MAX_STEPS, time_it: bool = True) -> EpisodeResult:
    """Run one episode on an already-reset env and return its outcome."""
    agent.reset()
    obs = env.get_observation()
    total_r = 0.0
    latencies: List[float] = []
    info: Dict = {"success": False, "collision": False, "distance_to_goal": 99.0}
    while env.step_count < max_steps:
        t0 = time.perf_counter() if time_it else 0.0
        action = agent.act(env, obs)
        if time_it:
            latencies.append((time.perf_counter() - t0) * 1000.0)
        obs, r, done, info = env.step(action)
        total_r += r
        if done:
            break
    return EpisodeResult(
        success=bool(info["success"]),
        collision=bool(info["collision"]),
        path_length=env.path_length,
        reward=total_r,
        steps=env.step_count,
        final_distance=float(info["distance_to_goal"]),
        latency_ms=latencies,
    )


def make_random_env(seed: int, lidar_noise_std: float = 0.0) -> UAVEnv:
    """Seeded random scenario, identical across methods for a given seed."""
    rng = np.random.default_rng(seed)
    env = UAVEnv(
        obstacle_field=create_random_field(rng),
        rng=np.random.default_rng(seed + 10_000),
        lidar_noise_std=lidar_noise_std,
    )
    env.reset()
    return env


def evaluate(
    agent_factory: Callable[[], object],
    seeds: List[int],
    lidar_noise_std: float = 0.0,
) -> List[EpisodeResult]:
    agent = agent_factory()
    return [run_episode(make_random_env(s, lidar_noise_std), agent) for s in seeds]
