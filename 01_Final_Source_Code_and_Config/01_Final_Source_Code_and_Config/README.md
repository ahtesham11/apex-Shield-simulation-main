# APEX-NAV Simulation

Live 3D UAV navigation comparing **APF, IIFDS, DDPG, TD3 and APEX-NAV**
(physics-guided hybrid of a TD3 policy and an APF/LiDAR prior with a learned β gate).
Runs on CPU. Authors: Jawad Muhammad Khan Afridi, Muhammad Mudassar Asmat.

## Setup

```powershell
pip install -r requirements.txt          # numpy, matplotlib, scipy, torch, pytest
pip install -r requirements-web.txt      # only for the FastAPI/WebSocket backend
```

## Workflow

| Step | Command | Output |
|------|---------|--------|
| 1. Train the RL agents (once) | `python train_rl.py --algo ddpg --steps 120000`<br>`python train_rl.py --algo td3 --steps 120000`<br>`python train_rl.py --algo apex --steps 120000` | `checkpoints/{ddpg,td3,apex_nav}.pt`, `results/train_*.json` |
| 2. Benchmark (100 seeded random scenarios, same for every method) | `python run_benchmark.py` | `results/summary.csv`, `results/episodes.csv` |
| 3. Ablations (β sweep, LiDAR noise) | `python run_ablation.py` | `results/ablation_*.csv`, `results/ablation.png` |
| 4. Live GUI demo | `python demo.py` | window (SPACE pause, R restart, 1–5 select method, L LiDAR, Q quit) |
| 5. Checks | `python -m pytest tests` and `python verify_checks.py` | |
| Backend only (Windows) | `.\start_server.ps1` | http://localhost:8000/health |

`DDPGAgent`, `TD3Agent` and `ApexNavAgent` load the trained checkpoints and fail with a clear error
if they are missing.

## Geometry

World 20×20×10 m, start zone [1,3]³, goal (10.5, 10.5, 5.5) (≈12.5 m from the start-zone centre, which matches
the ≈13.9 m mean path of the paper). The paper does not state start/goal coordinates, so this is our choice.
The demo's default field has a large obstacle on the start→goal line, a classical APF local-minimum trap.
Every demo episode and every benchmark seed uses a new random obstacle field and start.

## Measured vs. paper results

The GUI table and final slide show **measured** results from `results/summary.csv`
(run `run_benchmark.py` first) next to the paper's Table 1 as a labelled reference. The paper's
numbers come from its own, unpublished environment, so absolute values are not expected to match
here; IIFDS is not a Table 1 row, so its reference is "n/a". Latency is measured per `act()` call.

## Method notes

* **Classical controllers** (`physics/`): APF with surface-distance repulsion and stuck detection;
  IIFDS with a modulation matrix `M = I + M_rep + M_tan`. Both output a desired velocity that is
  converted to the environment's Δv action by velocity tracking.
* **RL** (`agents/rl/`, `train_rl.py`): DDPG (single critic), TD3 (twin critics, target smoothing,
  delayed actor) and APEX-NAV (TD3 + gated actor `a = β(s)·a_π + (1−β(s))·a_phy`, β bounded to
  [0.1, 0.9], plus the annealed APF-alignment reward `w_APF(k)·F·Δp`). The trainer adds progress
  shaping and a collision penalty to the paper's reward for all three algorithms equally; the
  environment reward itself is unchanged. Prioritised replay from the paper is not implemented.
* **Evaluation seeds**: training eval 50000+, benchmark 1000+, ablation 2000+ (disjoint).

## Known limitations (honest notes)

* The gated actor's learned branch is a bounded residual around the physics prior (zero-initialised), because a
  plain random-init policy made the hybrid worse than the prior alone early in training.
* In `run_ablation.py` the prior alone (β=0) is a very strong controller on these scenarios, and the learned β
  saturates near its upper bound; the benefit of the learned gate over fixed β is therefore not statistically
  established with 50 episodes. APF and IIFDS read the true obstacle geometry, so LiDAR noise only affects the RL agents.
* Results come from a single training seed per method.

## APEX-Shield (our extension, not in the paper)

`agents/apex_shield_agent.py` wraps the trained APEX-NAV actor: the learned policy is faded out as the closest
LiDAR return drops below 4 m (full prior control at 1.5 m), and a stall detector (goal distance improves
< 0.5 m in 60 steps) hands control to the physics prior for 80 steps. No retraining is needed. Its two thresholds
are reported in project notes as having been chosen on tuning seeds 4000-4059, but the tuning log and complete
training-scenario seed range are unavailable, so independence from the benchmark cannot be verified.
It is slower per step (extra bookkeeping) and, like APEX-NAV, depends on the physics prior doing most of the work.
`python make_paper_figures.py` writes the paper-style figures to `figures_paper/` (and runs the obstacle-density stress test).

## Web UI

The React front-end (`web-ui/`) referenced by earlier docs is **not included** in this download.
`server.py` (FastAPI + WebSocket) works standalone; `start_web_demo.sh` expects a `web-ui/` folder.
