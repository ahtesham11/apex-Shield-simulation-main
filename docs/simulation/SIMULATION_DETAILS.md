# Simulation details (no external dataset)

The study uses a procedurally generated simulation; there is no fixed dataset. Every scenario is reproducible from an integer seed.
Source: [`environment/`](../../environment/).

| Item | Value |
|---|---|
| World | 20 x 20 x 10 m box |
| Start | uniform in [1,3]^3 m, resampled until collision-free |
| Goal | (10.5, 10.5, 5.5) m, success radius 0.2 m |
| Static obstacles | 6-8 spheres, radius 0.5-1.5 m (some placed near the start-goal line) |
| Dynamic obstacles | 2-3 spheres, sinusoidal motion, amplitude 2.0 m, omega 0.5 rad/s |
| Collision | UAV centre within obstacle radius + 0.3 m |
| Time step / horizon | dt = 0.05 s, at most 500 steps |
| UAV state | 9-D: position, velocity, roll/pitch/yaw |
| Action | 3-D velocity increment, clipped to +-3 per axis (non-zero magnitudes at least 0.1) |
| Dynamics | m v' = R F_thrust - m g e_z - k_d v + w; k_d = 0.1, w ~ N(0, 0.1^2 I); blended 0.72/0.28 with the commanded-velocity update; speed capped at 6 m/s |
| Observation | 33-D: 9 normalised kinematic values + 24 LiDAR ranges (max range 20 m) |
| Evaluation reward | goal +3, collision shaping, step -0.01, smoothness -0.001 |
| Training reward (extra) | progress coefficient 0.5 and collision penalty -5 for all learned methods; APEX-NAV also uses an annealed force-displacement bonus (`train_rl.py`) |

## Seed provenance
See `scenario_seed_manifest.csv` for the recorded evaluation ranges. Training scenarios use incrementing seeds starting at 0 for the saved seed-0 models; the logs do not establish how many training episodes ran. Training overlap with evaluation seeds therefore cannot be ruled out. Project notes identify 4000-4059 as shield tuning seeds, but the underlying tuning log and full selection procedure are not available.

## Reproduce
```
pip install -r requirements.txt
python train_rl.py --algo apex --steps 120000     # also: ddpg, td3
python run_benchmark.py                           # results/summary.csv, episodes.csv
python run_ablation.py                            # beta sweep and LiDAR-noise sweep
python make_paper_figures.py ; python make_paper_figures2.py ; python make_architecture.py
python -m pytest tests                            # 29 tests
```
Trained checkpoints are in [`checkpoints/`](../../checkpoints/).

## Known deviations from the paper (be explicit in the manuscript)
- Replay is uniform, not prioritised.
- APF and IIFDS baselines read true obstacle geometry; LiDAR noise only affects learning-based agents.
- Each RL method is trained with a single seed for 120k steps.
- Latency was measured on a loaded 8-core CPU; only the ordering is meaningful.
