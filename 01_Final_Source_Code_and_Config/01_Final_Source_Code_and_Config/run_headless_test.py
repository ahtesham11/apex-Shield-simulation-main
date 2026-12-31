#!/usr/bin/env python3
"""Smoke test without opening a GUI."""
import os
import sys

os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from demo import setup_uavs, DemoState, phase_for_episode, active_method_for_phase
from visualization.animator import DemoAnimator

anim = DemoAnimator()
anim.build_figure()
state = DemoState()
setup_uavs(anim, "apf", state)

frames = 0

def tick(_):
    global frames
    u = anim.uavs["APF"]
    if getattr(u, "finished", False):
        return []
    obs = u.env.get_observation()
    a = u.agent.act(u.env, obs)
    _, r, done, info = u.env.step(a)
    u.last_info = info
    if done:
        u.finished = True
    frames += 1
    return []

fa = FuncAnimation(anim.fig, tick, frames=120, interval=50, repeat=False)
plt.pause(6)
u = anim.uavs["APF"]
print("headless_ok", frames, u.last_info.get("distance_to_goal"))
plt.close("all")
