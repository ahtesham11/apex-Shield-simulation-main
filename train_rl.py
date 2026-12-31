#!/usr/bin/env python3
"""
Train DDPG, TD3 or APEX-NAV on randomised obstacle fields and save checkpoints/<name>.pt.

Usage:
    python train_rl.py --algo td3 --steps 200000
    python train_rl.py --algo apex --steps 200000      # beta-gated hybrid, annealed APF reward

Training reward = environment reward (paper Eqs. 9-11)
    + C_PROGRESS * (reduction in distance to goal)     potential-based shaping, all methods
    + COLLISION_PENALTY on collision                   all methods
    + w_APF(k) * F_APF . dp                            APEX-NAV only, w_APF(k) = w0 exp(-lambda k/kmax)
The best checkpoint is selected on held-out evaluation seeds (disjoint from the benchmark seeds).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.rl.algos import Learner, LearnerConfig, ReplayBuffer
from agents.rl.checkpoint import save_actor
from agents.rl.physics_prior import prior_np
from environment.uav_env import ACTION_MAX
from utils.runner import make_random_env, run_episode

CKPT_NAME = {"ddpg": "ddpg", "td3": "td3", "apex": "apex_nav"}
C_PROGRESS = 0.5
COLLISION_PENALTY = -5.0
W0, LAMBDA_ANN = 0.3, 3.0
EXPLORE_NOISE = 0.25
WARMUP_STEPS = 5_000
UPDATE_EVERY = 2  # one gradient step per two environment steps (CPU budget)
TRAIN_HORIZON = 300
EVAL_SEEDS = list(range(50_000, 50_030))


class _EvalAgent:
    """Adapter so run_episode can drive the learner's current actor."""

    def __init__(self, learner: Learner) -> None:
        self.learner = learner

    def reset(self) -> None:
        pass

    def act(self, env, obs):
        return self.learner.act(obs)


def evaluate(learner: Learner) -> tuple[float, float]:
    results = [run_episode(make_random_env(s), _EvalAgent(learner), time_it=False) for s in EVAL_SEEDS]
    return (
        100.0 * float(np.mean([r.success for r in results])),
        100.0 * float(np.mean([r.collision for r in results])),
    )


def train(algo: str, total_steps: int, seed: int, eval_every: int) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)

    learner = Learner(LearnerConfig(algo=algo))
    buf = ReplayBuffer()
    name = CKPT_NAME[algo]

    env_seed = seed * 1_000_003
    env = make_random_env(env_seed)
    obs = env.get_observation()
    ep_steps, ep_count, ep_return, recent = 0, 0, 0.0, []
    best_key, t0 = (-1.0, 0.0), time.time()
    log = []

    for step in range(1, total_steps + 1):
        if algo != "apex" and step <= WARMUP_STEPS:
            action = rng.uniform(-ACTION_MAX, ACTION_MAX, size=3)
        else:
            action = learner.act(obs, EXPLORE_NOISE, rng)

        p0 = env.position()
        d0 = float(np.linalg.norm(env.goal - p0))
        force = prior_np(obs)[0] if algo == "apex" else None
        next_obs, r_env, done, info = env.step(action)
        ep_steps += 1

        r = r_env + C_PROGRESS * (d0 - info["distance_to_goal"])
        if info["collision"]:
            r += COLLISION_PENALTY
        if algo == "apex":
            w_apf = W0 * math.exp(-LAMBDA_ANN * step / total_steps)
            r += w_apf * float(np.dot(force, env.position() - p0))

        terminal = bool(info["success"] or info["collision"])
        buf.add(obs, action, r, next_obs, terminal)
        ep_return += r
        obs = next_obs

        if done or ep_steps >= TRAIN_HORIZON:
            recent.append((float(info["success"]), float(info["collision"]), ep_return))
            ep_count += 1
            ep_steps, ep_return = 0, 0.0
            env = make_random_env(env_seed + ep_count)
            obs = env.get_observation()

        if step > WARMUP_STEPS and step % UPDATE_EVERY == 0:
            learner.update(buf, rng)

        if step % eval_every == 0:
            sr, col = evaluate(learner)
            tr = np.array(recent[-100:]) if recent else np.zeros((1, 3))
            beta = ""
            if algo == "apex":
                sample = torch.as_tensor(buf.obs[: min(buf.size, 2000)])
                with torch.no_grad():
                    beta = f" beta={float(learner.actor.components(sample)[1].mean()):.2f}"
            print(
                f"[{algo}] step {step:>7} | train SR {100*tr[:,0].mean():5.1f}% | "
                f"eval SR {sr:5.1f}% coll {col:5.1f}%{beta} | {time.time()-t0:6.0f}s",
                flush=True,
            )
            log.append({"step": step, "eval_sr": sr, "eval_collision": col})
            key = (sr, -col)
            if key > best_key:
                best_key = key
                save_actor(
                    name, learner.actor,
                    {"algo": algo, "step": step, "eval_sr": sr, "eval_collision": col,
                     "total_steps": total_steps, "seed": seed},
                )
                print(f"    saved checkpoint (eval SR {sr:.1f}%)", flush=True)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"train_{name}.json"), "w") as f:
        json.dump(log, f, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=list(CKPT_NAME), required=True)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10_000)
    args = ap.parse_args()
    train(args.algo, args.steps, args.seed, args.eval_every)


if __name__ == "__main__":
    main()
