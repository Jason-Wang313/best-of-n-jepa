# Exact-Law Validation Scorecard

This file is generated from aggregate CSV artifacts. It checks whether Monte Carlo selected-utility estimates agree with the exact finite-pool Best-of-N law.

## Summary

- Families audited: `6`
- Total aggregate rows audited: `392`
- Max exact-vs-MC real-utility MAE: `0.012166`
- Max exact-vs-MC selected-score MAE: `0.023167`
- Families below real-MAE threshold 0.03: `6`
- Families below score-MAE threshold 0.03: `6`

## Rows

| Family | Rows | Scorers | Max real MAE | Mean real MAE | Max score MAE | Mean score MAE |
|---|---:|---:|---:|---:|---:|---:|
| controlled_latent_distortion | 63 | 9 | 0.003412 | 0.002943 | 0.007414 | 0.004135 |
| learned_jepa | 77 | 11 | 0.006609 | 0.003207 | 0.006778 | 0.003822 |
| visual_jepa | 84 | 12 | 0.006046 | 0.004008 | 0.008388 | 0.004566 |
| multimodal_latent | 56 | 8 | 0.002931 | 0.002815 | 0.005651 | 0.003474 |
| observability_ablation | 35 | 5 | 0.005311 | 0.003671 | 0.003885 | 0.002351 |
| representation_comparison | 77 | 11 | 0.012166 | 0.007941 | 0.023167 | 0.012850 |

Boundary: Monte Carlo is used as a check. Exact finite-pool curves are the source of monotonic selected-score claims.
