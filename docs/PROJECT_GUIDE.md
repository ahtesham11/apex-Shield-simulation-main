---
title: "APEX-NAV — Project Setup & Demonstration Guide"
subtitle: "Complete instructions for running the 3D UAV Navigation Simulation"
date: "May 2026"
geometry: margin=2.5cm
fontsize: 11pt
colorlinks: true
toc: true
---

\newpage

# 1. What Is This Project?

**APEX-NAV** is a **hybrid autonomous UAV (drone) navigation system** that combines classical physics-based control with deep reinforcement learning. The project includes:

- A **research paper** (`paper.pdf`) that describes the mathematical foundations, algorithms, and experimental results.
- A **live 3D web simulation** that visually demonstrates and compares 5 different navigation algorithms flying a drone through a dynamic obstacle field.

The simulation runs **in your browser** — no special hardware or GPU is needed.

---

# 2. The Five Algorithms Being Compared

| # | Algorithm | Type | Key Idea |
|---|-----------|------|----------|
| 1 | **APF** (Artificial Potential Field) | Classical | Uses attractive force toward goal + repulsive force from obstacles. Gets stuck in "local minima." |
| 2 | **IIFDS** (Improved Interference Fluid Dynamical System) | Classical | Treats airspace as fluid flow — smooth avoidance but imprecise. |
| 3 | **DDPG** (Deep Deterministic Policy Gradient) | Deep RL | Neural network policy with single critic. Suffers from Q-value overestimation. |
| 4 | **TD3** (Twin Delayed DDPG) | Deep RL | Fixes DDPG with twin critics + delayed policy updates. Much more stable. |
| 5 | **APEX-NAV** (Hybrid β-Gated Fusion) | **Hybrid (Ours)** | Fuses TD3 neural policy with APF classical physics via a learned β gate. Achieves ~99% success. |

**Key result:** APEX-NAV outperforms all others because it combines the *adaptability* of neural learning with the *safety guarantees* of physics-based control.

---

# 3. What to Read in the Paper

If you have limited time, focus on these sections of `paper.pdf`:

1. **Abstract** (page 1) — 1 paragraph summary of the whole contribution.
2. **Section III: System Model** — Describes the UAV dynamics (equations of motion), the 3D obstacle environment (20×20×10m), and the 24-beam LiDAR sensor model.
3. **Section V: APEX-NAV Architecture** — The core contribution. Explains the β-gated fusion equation:
   $$a_t = \beta \cdot a_\pi + (1 - \beta) \cdot a_{\text{phy}}$$
   where $a_\pi$ is the neural policy action and $a_{\text{phy}}$ is the classical APF action.
4. **Section VII: Results** — Tables and figures showing APEX-NAV achieves 99% success rate with 13.9m mean path length.
5. **Table II** — The main comparison table (success rate, path length, latency for all 5 methods).

---

# 4. Project File Structure

> **Update (current repository state).** The agents are now genuinely trained (`python train_rl.py --algo ddpg|td3|apex`,
> checkpoints in `checkpoints/`), the goal is (10.5, 10.5, 5.5), every episode uses a random field, results shown in
> the GUI are measured (`python run_benchmark.py`) with the paper's Table 1 as reference, and the React `web-ui/`
> folder described below is **not included** in this download (use `python demo.py`, or `server.py` for the backend).
> See `README.md` for the current workflow; older numbers in this guide describe the original demo.

```
apex_nav_demo/
├── server.py              ← Python backend (runs physics + AI agents)
├── start_web_demo.sh      ← One-command startup script
├── requirements.txt       ← Python dependencies
├── paper.pdf              ← The research paper
│
├── agents/                ← All 5 navigation algorithms
│   ├── apf_agent.py       ← APF (classical)
│   ├── iifds_agent.py     ← IIFDS (classical)
│   ├── ddpg_agent.py      ← DDPG (deep RL)
│   ├── td3_agent.py       ← TD3 (deep RL)
│   └── apex_nav_agent.py  ← APEX-NAV (hybrid — our method)
│
├── environment/           ← Simulation physics
│   ├── uav_env.py         ← UAV dynamics, reward function, observation space
│   ├── obstacles.py       ← Static + dynamic spherical obstacles
│   └── lidar.py           ← 24-beam LiDAR raycast sensor
│
├── physics/               ← Classical controllers
│   ├── apf.py             ← Attractive/Repulsive potential field
│   └── iifds.py           ← Fluid dynamics flow field
│
└── web-ui/                ← React + Three.js frontend
    ├── package.json
    └── src/
        ├── App.tsx                    ← Main app (3-screen state machine)
        └── components/
            ├── WelcomeScreen.tsx       ← Landing page
            ├── WorldScene.tsx          ← 3D visualization (drones, obstacles, LiDAR)
            ├── Dashboard.tsx           ← HUD overlay with controls
            └── ResultsScreen.tsx       ← Final comparison charts
```

---

# 5. How to Run the Project (Step by Step)

## Prerequisites

You need these installed on your system:

- **Python 3.10+** (check: `python --version`)
- **Node.js 18+** and **npm** (check: `node --version` and `npm --version`)
- A modern web browser (Chrome, Firefox, Edge)

## Step 1: Unzip the project

```bash
unzip apex_nav_demo.zip -d ~/
cd ~/apex_nav_demo
```

## Step 2: Install Python dependencies

```bash
pip install -r requirements.txt
```

This installs: `numpy`, `fastapi`, `uvicorn`, `websockets`

## Step 3: Install frontend dependencies

```bash
cd web-ui
npm install
cd ..
```

This installs React, Three.js, and the UI libraries (~400MB, takes 1-2 minutes).

## Step 4: Run everything with one command

```bash
./start_web_demo.sh
```

Or manually start both servers:

```bash
# Terminal 1: Start the Python backend
python server.py

# Terminal 2: Start the React frontend
cd web-ui && npm run dev
```

## Step 5: Open in browser

Go to: **http://localhost:5173**

---

# 6. Using the Simulation

## Screen 1: Welcome Page

You'll see the project title, all 5 algorithms listed with descriptions, and a green **"Launch Simulation"** button. Click it.

## Screen 2: Live 3D Simulation

The simulation runs 20 episodes across 6 phases:

| Episodes | Algorithm | What to Watch |
|----------|-----------|---------------|
| 1–5 | APF | May get stuck in a local minimum behind the obstacle on the start→goal line (every episode uses a new random field) |
| 6–8 | IIFDS | Smooth flow around obstacles but sometimes misses the goal |
| 9–11 | DDPG | Erratic trajectories, frequent collisions |
| 12–14 | TD3 | Stable flight, good success rate |
| 15–17 | APEX-NAV | Best performance — smooth + reliable |
| 18–20 | Head-to-Head | All methods race simultaneously |

**Controls (bottom toolbar):**

- **Play/Pause** — Freeze or resume the simulation
- **1x/2x/4x** — Speed up (click to cycle)
- **Skip** — Jump to next episode
- **Restart** — Go back to episode 1
- **Camera** — Toggle camera follow mode (locks camera on the drone)
- **Help (?)** — Show help overlay
- **Mouse drag** — Rotate the 3D camera
- **Scroll wheel** — Zoom in/out

**What you see in the 3D scene:**

- **Gold glowing sphere** = Goal destination (10.5, 10.5, 5.5)
- **Gray spheres** = Static obstacles
- **Red glowing spheres with "⚠ MOVING"** = Dynamic obstacles (sinusoidal motion)
- **Colored quadcopter drone** = The active navigation agent
- **Colored trailing line** = Flight path history
- **Cyan dashed lines** = LiDAR sensor beams (8 nearest shown)
- **Red arrow** = APF force vector (during APF/APEX-NAV phases)

## Screen 3: Results Dashboard

After all 20 episodes complete, you automatically see:

- **Bar charts** comparing success rate and path length
- **Winner banner** highlighting the best method
- **Detailed metrics table** with per-algorithm statistics
- **Key observations** explaining WHY each method performs as it does
- Buttons to **Run Again** or go **Back to Start**

---

# 7. Key Talking Points for Presentation

If you need to present or explain this project, here are the main points:

1. **Problem:** Autonomous UAV navigation in 3D with static and dynamic obstacles is hard. Classical methods are safe but get stuck. RL methods are adaptive but unsafe.

2. **Our Solution (APEX-NAV):** A β-gated hybrid that blends classical APF forces with a TD3 neural policy. The β parameter controls how much to trust each component.

3. **Why it works:** Classical physics provides safety guarantees (repulsion from obstacles), while the neural network learns optimal paths the classical controller can't find.

4. **Results:** The paper (Table 1) reports 99.0% success and 13.9 m mean path for APEX-NAV vs 64.1% / 85.2 m for APF, 84.2% / 62.4 m for DDPG and 98.0% / 14.2 m for TD3. This repository reports its **own measured** numbers (`python run_benchmark.py`, see `results/summary.csv`); they differ from the paper because the paper's environment is not public.

5. **The simulation demonstrates this visually** — you can literally watch APF get stuck, DDPG crash, and APEX-NAV smoothly navigate through.

---

# 8. Troubleshooting

| Problem | Solution |
|---------|----------|
| `python: command not found` | Try `python3` instead of `python` |
| `npm: command not found` | Install Node.js from https://nodejs.org |
| Port 8000 already in use | Run: `fuser -k 8000/tcp` |
| Port 5173 already in use | Run: `fuser -k 5173/tcp` |
| Page shows "Connecting to Server" | Make sure `python server.py` is running in another terminal |
| 3D scene is very slow | This is normal on old hardware. Use the speed controls to fast-forward |

---

*Generated for APEX-NAV Simulation Demo — May 2026*
