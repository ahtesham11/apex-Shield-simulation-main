# Comparison with baselines

`baseline_comparison.csv`: 100 unseen scenarios (seeds 1000-1099), identical for every method; paper values shown where the paper reports them.

| Method | Success % | 95% CI | Collision % | Path m |
|---|---|---|---|---|
| APF | 74 | 64.6-81.6 | 0 | 18.91 |
| IIFDS | 84 | 75.6-89.9 | 15 | 13.40 |
| DDPG | 88 | 80.2-93.0 | 5 | 22.70 |
| TD3 | 91 | 83.8-95.2 | 2 | 17.22 |
| APEX-NAV | 95 | 88.8-97.8 | 1 | 14.47 |
| **APEX-Shield (new)** | **99** | 94.6-99.8 | **0** | **13.67** |

Stress test (30 episodes per cell, +0/4/8/12 obstacles): APEX-Shield 100% in all cells; APEX-NAV 83-93%.
Our measured numbers differ from the paper's (e.g. TD3 98% in the paper vs 91% here) because this is a re-implementation with
shorter training; do not mix the two sets in one table without saying so.
PDF reports: `APEX-Shield_Comparison_Report.pdf` (this work), `APEX-NAV_Update_Report.pdf`, `APEX-NAV_Improvement_Guide.pdf`.
