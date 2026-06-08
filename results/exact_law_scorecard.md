# Exact-Law Validation Scorecard

This file is generated from aggregate CSV artifacts. It checks whether Monte Carlo selected-utility estimates agree with the exact finite-pool Best-of-N law.

## Summary

- Families audited: `6`
- Total aggregate rows audited: `245`
- Max exact-vs-MC real-utility MAE: `0.006609`
- Max exact-vs-MC selected-score MAE: `0.008388`
- Families below real-MAE threshold 0.03: `6`
- Families below score-MAE threshold 0.03: `6`

## Rows

| Family | Rows | Scorers | Max real MAE | Mean real MAE | Max score MAE | Mean score MAE |
|---|---:|---:|---:|---:|---:|---:|
| controlled_latent_distortion | 35 | 5 | 0.003412 | 0.003003 | 0.007414 | 0.004911 |
| learned_jepa | 49 | 7 | 0.006609 | 0.003422 | 0.006778 | 0.003955 |
| visual_jepa | 56 | 8 | 0.006046 | 0.004199 | 0.008388 | 0.004789 |
| multimodal_latent | 21 | 3 | 0.002870 | 0.002772 | 0.005651 | 0.004780 |
| observability_ablation | 35 | 5 | 0.005311 | 0.003671 | 0.003885 | 0.002351 |
| representation_comparison | 49 | 7 | 0.005831 | 0.003334 | 0.005439 | 0.004009 |

Boundary: Monte Carlo is used as a check. Exact finite-pool curves are the source of monotonic selected-score claims.
