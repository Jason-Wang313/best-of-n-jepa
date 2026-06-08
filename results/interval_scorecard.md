# Interval Robustness Scorecard

This file is generated from aggregate CSV confidence intervals. It checks whether key effect directions survive conservative interval arithmetic.

## Summary

- Families audited: `5`
- Interval-supported score-up/utility-down families: `3`
- Interval-supported large-regret families: `5`
- Interval-supported weak-tail-rank families: `5`
- Interval-supported calibrated-repair families: `4`
- Interval-supported value-repair families: `5`

## Rows

| Family | Score gain lower | Real change upper | Regret lower | Tail-rank upper | Cal repair lower | Value repair lower |
|---|---:|---:|---:|---:|---:|---:|
| controlled_shortcut | 2.7200 | -0.5926 | 1.5817 | -0.0080 | 1.1884 | 1.5800 |
| learned_jepa | 2.1619 | -0.7431 | 1.7342 | -0.0646 | 1.3327 | 1.7306 |
| visual_jepa | 2.0165 | -0.6427 | 1.6422 | -0.0360 | 1.2436 | 1.6415 |
| multimodal_latent | 2.7045 | 0.5676 | 0.4409 | -0.0933 | 0.4198 | 0.4198 |
| representation_comparison | 2.3022 | 0.6713 | 0.3390 | 0.0185 | -0.0834 | 0.3162 |

Boundary: intervals are based on the small seed counts in the CPU toy artifacts.
