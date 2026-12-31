# APEX-Shield Simulation

[![CI](https://github.com/ahtesham11/apex-Shield-simulation-main/actions/workflows/ci.yml/badge.svg)](https://github.com/ahtesham11/apex-Shield-simulation-main/actions)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A 3D UAV (drone) navigation simulator that compares **six** controllers flying through a cluttered, partly
moving obstacle field using a simulated 24-beam LiDAR:

| # | Method | Type | Idea |
|---|--------|------|------|
| 1 | **APF** | Classical | Attractive pull to the goal + repulsive push from obstacles. Can get stuck in local minima. |
| 2 | **IIFDS** | Classical | Interfered Fluid Dynamical System: airflow-style smooth avoidance. |
| 3 | **DDPG** | Deep RL | Actor-critic with one critic. |
| 4 | **TD3** | Deep RL | DDPG with twin critics, target smoothing and delayed actor updates. |
| 5 | **APEX-NAV** | Hybrid | TD3 policy fused with an APF/LiDAR physics prior through a learned gate β: `a = β(s)·a_π + (1−β(s))·a_phy`, β ∈ [0.1, 0.9]. |
| 6 | **APEX-Shield** | Hybrid + safety layer (this project's extension) | Wraps the trained APEX-NAV actor and fades the learned policy out near obstacles, with a stall detector that hands control to the physics prior. No retraining needed. |

Everything runs on CPU. The project is a re-implementation of the APEX-NAV paper plus the APEX-Shield extension.

Authors of the original simulation: Jawad Muhammad Khan Afridi, Muhammad Mudassar Asmat.

---

## Table of contents

1. [Headline results](#headline-results)
2. [Repository layout](#repository-layout)
3. [Installation](#installation)
4. [Quick start / workflow](#quick-start--workflow)
5. [How it works](#how-it-works)
6. [Results and data](#results-and-data)
7. [Backend server](#backend-server-fastapi--websocket)
8. [Tests and CI](#tests-and-ci)
9. [Known limitations](#known-limitations)
10. [Documentation and references](#documentation-and-references)
11. [License](#license)

---

## Headline results

Measured on 100 unseen scenarios (seeds 1000–1099), identical for every method
([`results/summary.csv`](results/summary.csv)):

| Method | Success % | 95% CI | Collision % | Mean path (m) |
|--------|-----------|--------|-------------|---------------|
| APF | 74 | 64.6–81.6 | 0 | 18.91 |
| IIFDS | 84 | 75.6–89.9 | 15 | 13.40 |
| DDPG | 88 | 80.2–93.0 | 5 | 22.70 |
| TD3 | 91 | 83.8–95.2 | 2 | 17.22 |
| APEX-NAV | 95 | 88.8–97.8 | 1 | 14.47 |
| **APEX-Shield** | **99** | 94.6–99.8 | **0** | **13.67** |

In the obstacle-density stress test (0/4/8/12 extra obstacles, 30 episodes per cell) APEX-Shield succeeded in every cell.

> These are numbers from *this* re-implementation (shorter training, single seed per method). The original paper's
> numbers come from an unpublished environment, so absolute values are not expected to match; do not mix the two in
> one table without saying so. See [Known limitations](#known-limitations).

---

## Repository layout

```
apex-Shield-simulation-main/
├── README.md                    <- you are here
├── LICENSE                      MIT
├── requirements.txt             core dependencies (numpy, scipy, matplotlib, torch, pytest)
├── requirements-web.txt         extra dependencies for the FastAPI/WebSocket backend
├── .github/workflows/ci.yml     GitHub Actions: runs the test suite on every push/PR
│
├── agents/                      the navigation controllers
│   ├── apf_agent.py             APF baseline
│   ├── iifds_agent.py           IIFDS baseline
│   ├── ddpg_agent.py            DDPG (loads checkpoints/ddpg.pt)
│   ├── td3_agent.py             TD3 (loads checkpoints/td3.pt)
│   ├── apex_nav_agent.py        APEX-NAV hybrid (loads checkpoints/apex_nav.pt)
│   ├── apex_shield_agent.py     APEX-Shield safety wrapper around APEX-NAV
│   └── rl/                      RL internals
│       ├── algos.py             DDPG / TD3 / APEX-NAV learners and replay buffer
│       ├── networks.py          actor, critic and gated-actor networks
│       ├── physics_prior.py     APF/LiDAR physics prior used by the gate
│       ├── policy_agent.py      common act() wrapper around a trained actor
│       └── checkpoint.py        save/load helpers for checkpoints/<name>.pt
│
├── environment/                 the simulator
│   ├── uav_env.py               UAV dynamics, observation (33-D), action (3-D), reward
│   ├── obstacles.py             static and dynamic spherical obstacles, random scenario generation
│   ├── lidar.py                 24-beam LiDAR ray casting
│   └── features.py              observation features
│
├── physics/                     classical controllers' maths
│   ├── apf.py                   artificial potential field
│   └── iifds.py                 interfered fluid dynamical system
│
├── utils/
│   ├── runner.py                runs one episode for any agent and collects metrics
│   └── episode_log.py           episode logging to CSV
│
├── visualization/               live matplotlib 3D GUI (animator, renderers, panels, final slide)
│
├── tests/test_core.py           29 automated tests
├── checkpoints/                 trained actors: ddpg.pt, td3.pt, apex_nav.pt
│
├── train_rl.py                  train DDPG / TD3 / APEX-NAV
├── run_benchmark.py             100-scenario benchmark of all methods
├── run_ablation.py              β sweep and LiDAR-noise ablations
├── run_headless_test.py         headless smoke test (no GUI)
├── verify_checks.py             end-to-end sanity checks
├── demo.py                      live 3D GUI demo
├── server.py                    FastAPI + WebSocket backend
├── start_server.ps1             Windows launcher for the backend
├── make_figures.py              basic figures from results/
├── make_paper_figures.py        paper-style figures + stress test
├── make_paper_figures2.py       more paper-style figures
├── make_architecture.py         architecture diagrams
├── make_3d_environment.py       3D scene / LiDAR figures
│
├── results/                     measured data (CSV/Excel) and training/verification logs
│   ├── summary.csv              benchmark summary per method
│   ├── episodes.csv             every benchmark episode
│   ├── ablation_beta.csv        fixed β vs learned β
│   ├── ablation_noise.csv       LiDAR-noise robustness
│   ├── stress_density.csv       obstacle-density stress test
│   ├── all_results.xlsx         all tables in one workbook
│   ├── train_{ddpg,td3,apex_nav}.json   training curves
│   └── verify_last_run.txt      output of the last verification run
│
└── docs/
    ├── PROJECT_GUIDE.md         original setup and demonstration guide
    ├── simulation/              simulation parameters and seed provenance
    │   ├── SIMULATION_DETAILS.md
    │   └── scenario_seed_manifest.csv
    ├── baseline_comparison/     comparison tables and PDF reports
    └── papers/                  related research papers, README and references.bib
```

---

## Installation

Requires Python 3.12 (as used in CI; other recent 3.x versions are likely fine).

```powershell
git clone https://github.com/ahtesham11/apex-Shield-simulation-main.git
cd apex-Shield-simulation-main

python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt     # numpy, matplotlib, scipy, torch, pytest
pip install -r requirements-web.txt # optional: only for the FastAPI/WebSocket backend
```

Run every command below from the repository root: scripts read and write `results/` and `checkpoints/` relative to it.

---

## Quick start / workflow

Trained checkpoints are already included, so you can run the demo and benchmark straight away.

| Step | Command | Output |
|------|---------|--------|
| 1. Train the RL agents (optional, already done) | `python train_rl.py --algo ddpg --steps 120000`<br>`python train_rl.py --algo td3 --steps 120000`<br>`python train_rl.py --algo apex --steps 120000` | `checkpoints/{ddpg,td3,apex_nav}.pt`, `results/train_*.json` |
| 2. Benchmark (100 seeded scenarios, same for every method) | `python run_benchmark.py` | `results/summary.csv`, `results/episodes.csv` |
| 3. Ablations (β sweep, LiDAR noise) | `python run_ablation.py` | `results/ablation_*.csv`, `results/ablation.png` |
| 4. Live 3D GUI demo | `python demo.py` | window. Keys: `SPACE` pause, `R` restart, `1`–`5` select method, `L` LiDAR, `Q` quit |
| 5. Figures | `python make_paper_figures.py`, `python make_paper_figures2.py`, `python make_architecture.py`, `python make_3d_environment.py`, `python make_figures.py` | `figures_paper/`, `figures/` (git-ignored) |
| 6. Checks | `python -m pytest tests` and `python verify_checks.py` | pass/fail |
| 7. Backend only (Windows) | `.\start_server.ps1` | http://localhost:8000/health |

`DDPGAgent`, `TD3Agent` and `ApexNavAgent` load the trained checkpoints and fail with a clear error if they are missing.

---

## How it works

### The world ([`environment/`](environment/))

| Item | Value |
|------|-------|
| World | 20 × 20 × 10 m box |
| Start | random in [1, 3]³ m, resampled until collision-free |
| Goal | (10.5, 10.5, 5.5) m, success radius 0.2 m |
| Static obstacles | 6–8 spheres, radius 0.5–1.5 m (some placed near the start→goal line, a classical APF local-minimum trap) |
| Dynamic obstacles | 2–3 spheres moving sinusoidally (amplitude 2 m) |
| Collision | UAV centre within obstacle radius + 0.3 m |
| Time step / horizon | 0.05 s, at most 500 steps |
| State | 9-D: position, velocity, roll/pitch/yaw |
| Observation | 33-D: 9 normalised kinematic values + 24 LiDAR ranges (max 20 m) |
| Action | 3-D velocity increment, clipped to ±3 per axis |
| Dynamics | drag + Gaussian disturbance, speed capped at 6 m/s |

Every scenario is generated from an integer seed, so all results are reproducible. There is no external dataset
(see [`docs/simulation/SIMULATION_DETAILS.md`](docs/simulation/SIMULATION_DETAILS.md)).

### Classical controllers ([`physics/`](physics/))

* **APF**: surface-distance repulsion with stuck detection.
* **IIFDS**: modulation matrix `M = I + M_rep + M_tan` bends the flow around obstacles.

Both output a desired velocity that is converted to the environment's Δv action by velocity tracking.

### Reinforcement learning ([`agents/rl/`](agents/rl/), [`train_rl.py`](train_rl.py))

* **DDPG**: single critic. **TD3**: twin critics, target-policy smoothing, delayed actor updates.
* **APEX-NAV**: TD3 with a gated actor `a = β(s)·a_π + (1−β(s))·a_phy`, β bounded to [0.1, 0.9], plus an annealed
  APF-alignment reward `w_APF(k)·F·Δp`. The learned branch is a zero-initialised bounded residual around the physics prior.
* The trainer adds progress shaping (coefficient 0.5) and a collision penalty (−5) equally for all three algorithms.
  Replay is uniform (the paper's prioritised replay is not implemented).

### APEX-Shield ([`agents/apex_shield_agent.py`](agents/apex_shield_agent.py))

A runtime safety layer, not part of the original paper:

1. **Proximity fade**: the learned policy's weight is faded out as the closest LiDAR return drops below 4 m, giving full
   prior control at 1.5 m.
2. **Stall detector**: if goal distance improves by less than 0.5 m in 60 steps, control goes to the physics prior for 80 steps.

### Evaluation seeds

| Purpose | Seeds |
|---------|-------|
| Training evaluation | 50000+ |
| Main benchmark | 1000–1099 |
| β / noise ablation | 2000–2049 |
| APEX-Shield threshold tuning | 4000–4059 |
| Obstacle-density stress test | 6000+ |

Details and caveats: [`docs/simulation/scenario_seed_manifest.csv`](docs/simulation/scenario_seed_manifest.csv).

---

## Results and data

All measured outputs live in [`results/`](results/):

* `summary.csv` / `episodes.csv`: benchmark success rate with 95% confidence interval, collision rate, path length and per-step latency.
* `ablation_beta.csv`: fixed β ∈ {0, 0.3, 0.5, 0.7, 1.0} vs. the learned β.
* `ablation_noise.csv`: success under LiDAR noise.
* `stress_density.csv`: success with 0/4/8/12 extra obstacles.
* `train_*.json`: training curves for each RL algorithm.
* `all_results.xlsx`: everything in one Excel workbook.

Comparison tables and PDF reports are in [`docs/baseline_comparison/`](docs/baseline_comparison/).
Regenerate any CSV by running the corresponding script from the workflow table.

---

## Backend server (FastAPI + WebSocket)

[`server.py`](server.py) runs the simulation and streams state to a front-end.

```powershell
pip install -r requirements-web.txt
.\start_server.ps1                  # or: python server.py
```

* `GET /health` – health check (http://localhost:8000/health)
* `WS /ws` – real-time simulation stream

The React front-end (`web-ui/`) mentioned in the older guide is **not included**; use `python demo.py` for the GUI.

---

## Tests and CI

```powershell
python -m pytest tests -q     # 29 tests (~2 min on CPU)
python verify_checks.py       # end-to-end checks
```

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the test suite on Python 3.12 for every push and pull request.

---

## Known limitations

* **Single training seed per method** (120k steps), so differences between close methods are not statistically established.
* **Physics prior dominates**: in the β ablation the prior alone (β = 0) is a very strong controller, and the learned β saturates
  near its upper bound; the benefit of the learned gate over fixed β is not established with 50 episodes.
* **APF and IIFDS read true obstacle geometry**, so LiDAR noise only affects the RL agents.
* **APEX-Shield tuning provenance**: thresholds are reported as tuned on seeds 4000–4059, but the tuning log is unavailable, so
  independence from the benchmark cannot be verified. It is also slower per step.
* **Paper comparison**: start/goal coordinates are not given in the paper (our choice); the paper's numbers are only a labelled reference.
* Latency was measured on a loaded 8-core CPU; only the ordering is meaningful.

---

## Documentation and references

* [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) – original setup and demo guide (parts predate the current workflow).
* [`docs/simulation/SIMULATION_DETAILS.md`](docs/simulation/SIMULATION_DETAILS.md) – every simulation parameter and known deviations from the paper.
* [`docs/baseline_comparison/`](docs/baseline_comparison/) – comparison tables and reports.
* [`docs/papers/`](docs/papers/) – related research papers and `references.bib`.
* [`visualization/VISUAL_SPEC.md`](visualization/VISUAL_SPEC.md) – GUI design specification.

---

## License

Released under the [MIT License](LICENSE).
