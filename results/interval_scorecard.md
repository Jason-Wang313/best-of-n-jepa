# Interval Robustness Scorecard

This file is generated from aggregate CSV confidence intervals. It checks whether key effect directions survive conservative interval arithmetic.

## Summary

- Families audited: `6`
- Interval-supported score-up/utility-down families: `4`
- Interval-supported large-regret families: `5`
- Interval-supported weak-tail-rank families: `5`
- Interval-supported calibrated-repair families: `6`
- Interval-supported value-repair families: `6`

## Rows

| Family | Score gain lower | Real change upper | Regret lower | Tail-rank upper | Cal repair lower | Value repair lower |
|---|---:|---:|---:|---:|---:|---:|
| controlled_shortcut | 2.7200 | -0.5926 | 1.5817 | -0.0080 | 1.5714 | 1.5800 |
| learned_jepa | 2.1619 | -0.7431 | 1.7342 | -0.0646 | 1.7251 | 1.7306 |
| visual_jepa | 2.0165 | -0.6427 | 1.6422 | -0.0360 | 1.6070 | 1.6415 |
| visual_nonlinear_jepa | 1.8725 | -0.7350 | 1.7338 | -0.0868 | 1.7203 | 1.7338 |
| multimodal_latent | 2.7045 | 0.5676 | 0.4409 | -0.0933 | 0.4191 | 0.4198 |
| representation_comparison | 2.2338 | 0.8540 | 0.2569 | 0.2578 | 0.0345 | 0.0420 |

Boundary: intervals are based on the small seed counts in the CPU toy artifacts.
