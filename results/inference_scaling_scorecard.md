# Inference-Scaling Scorecard

This file is generated from aggregate CSV artifacts. It audits whether adding candidates keeps improving latent score after real-utility gains have stalled or reversed.

## Summary

- Families audited: `6`
- Raw families with positive latent-score gain: `6`
- Raw families where score improves at every doubling step: `6`
- Raw score-up/utility-down families: `4`
- Raw families with any negative real marginal step: `6`
- Raw families whose stop rule is before high N: `6`
- Calibrated or mode-aware high-N repairs: `5`
- Value-shaped or mode-aware high-N repairs: `6`

## Rows

| Family | Score gain | Real change | Negative marginal steps | Stop rule N | Raw regret | Cal/mode repair | Value/mode repair |
|---|---:|---:|---:|---:|---:|---:|---:|
| controlled_shortcut | 2.7388 | -0.6610 | 6 | 2.00 | 1.6606 | 1.3229 | 1.6605 |
| learned_jepa | 2.8207 | -0.8268 | 6 | 2.00 | 1.8264 | 1.5030 | 1.8263 |
| visual_jepa | 2.1255 | -0.7377 | 6 | 2.00 | 1.7346 | 1.3916 | 1.7346 |
| multimodal_latent | 2.7493 | 0.5094 | 3 | 16.00 | 0.4901 | 0.4901 | 0.4901 |
| observability_ablation | 1.4698 | -0.6610 | 6 | 2.00 | 1.6606 | 1.6605 | 1.6605 |
| representation_comparison | 2.3345 | 0.6144 | 1 | 21.33 | 0.3852 | 0.0335 | 0.3851 |

Boundary: this is a finite-pool toy audit of inference scaling. It is not a runtime policy for unvalidated physical systems.
