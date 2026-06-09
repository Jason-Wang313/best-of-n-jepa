# Repair Ablation Scorecard

This generated scorecard attributes high-N repair to ordinary calibration, selected-tail weighting, uncertainty lower-confidence scoring, false-positive penalties, and the full safe scorer.

## Summary

- Ablation families: `5`
- Full safe scorer beats ordinary calibration in: `5` families
- Full safe scorer beats tail-only calibration in: `5` families
- Learned JEPA safe beats tail-only: `True`
- Visual JEPA safe beats tail-only: `True`
- Pilot budgets audited: `[1, 2, 4, 6, 8, 12]`

## Ablations

| Family | Ordinary-raw | Tail increment | Uncertainty increment | FP increment | Full safe increment | Safe-raw |
|---|---:|---:|---:|---:|---:|---:|
| controlled_shortcut | 1.3229 | -0.0036 | 0.3355 | 0.3373 | 0.3354 | 1.6547 |
| learned_jepa | 1.4634 | 0.0442 | 0.3129 | 0.3130 | 0.3129 | 1.8205 |
| visual_jepa | 1.3878 | 0.0385 | 0.2918 | 0.2770 | 0.2911 | 1.7174 |
| multimodal_latent | 0.1457 | 0.0370 | 0.3047 | 0.3016 | 0.3004 | 0.4832 |
| representation_comparison | 0.0316 | 0.0078 | 0.2900 | 0.2918 | 0.2900 | 0.3295 |

## Pilot Budget Robustness

| Pilot states | Ordinary | Tail | Safe | Safe-tail |
|---:|---:|---:|---:|---:|
| 1 | 0.8731 | 0.7946 | 1.0032 | 0.2086 |
| 2 | 0.8514 | 0.7990 | 1.0078 | 0.2088 |
| 4 | 0.8414 | 0.8124 | 1.1282 | 0.3158 |
| 6 | 0.7952 | 0.8234 | 1.1407 | 0.3173 |
| 8 | 0.8086 | 0.8185 | 1.1393 | 0.3209 |
| 12 | 0.7837 | 0.8280 | 1.1409 | 0.3129 |

Boundary: ablations reuse fitted toy artifacts and do not tune hyperparameters on eval utilities.
