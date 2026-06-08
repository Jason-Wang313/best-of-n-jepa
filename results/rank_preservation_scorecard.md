# Rank-Preservation Scorecard

This file is generated from aggregate CSV artifacts. It audits the paper's rank-preservation requirement: high-N latent planning should preserve real-utility ordering or at least avoid selected-tail real-utility loss.

## Summary

- Families audited: `6`
- Raw high-N rank-preservation violations: `6`
- Raw selected tails with low real-utility quality: `4`
- Calibrated or mode-aware tail repairs: `5`
- Value-shaped or mode-aware tail repairs: `6`
- Value-shaped or mode-aware selected tails passing the toy safety proxy: `6`

## Rows

| Family | Raw tail rank | Raw tail gap | Raw tail quantile | Raw regret | Raw violation | Cal/mode repair | Value/mode repair |
|---|---:|---:|---:|---:|---:|---:|---:|
| controlled_shortcut | -0.0694 | -0.6129 | 0.2494 | 1.6606 | True | True | True |
| learned_jepa | -0.1530 | -0.7002 | 0.2202 | 1.8264 | True | True | True |
| visual_jepa | -0.0935 | -0.6884 | 0.2281 | 1.7346 | True | True | True |
| multimodal_latent | -0.2039 | 0.5533 | 0.7104 | 0.4901 | True | True | True |
| observability_ablation | 0.1099 | -0.5995 | 0.2557 | 1.6606 | True | True | True |
| representation_comparison | -0.0855 | 0.6165 | 0.7397 | 0.3852 | True | False | True |

Boundary: this is a selected-tail diagnostic for toy artifacts. It does not certify a representation or planner outside these generated pools.
