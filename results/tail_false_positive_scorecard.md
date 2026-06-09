# Tail False-Positive Scorecard

This file is generated from aggregate CSV artifacts. It summarizes whether the upper latent-score tail contains low-real-utility candidates.

## Summary

- Families audited: `6`
- Raw families with bottom-quartile enrichment above 1.0: `4`
- Raw families with mean tail real-utility quantile below 0.50: `4`
- Calibrated or mode-aware families reducing bottom-quartile tail rate: `4`
- Value or mode-aware families reducing bottom-quartile tail rate: `4`

## Rows

| Family | Raw bottom-q rate | Raw bottom-q enrich | Raw real quantile | Cal/mode bottom-q reduction | Value/mode bottom-q reduction |
|---|---:|---:|---:|---:|---:|
| controlled_shortcut | 0.4675 | 1.8701 | 0.2494 | 0.4675 | 0.4675 |
| learned_jepa | 0.5563 | 2.2251 | 0.2202 | 0.5563 | 0.5563 |
| visual_jepa | 0.5312 | 2.1250 | 0.2281 | 0.5312 | 0.5312 |
| multimodal_latent | 0.0000 | 0.0000 | 0.7104 | 0.0000 | 0.0000 |
| observability_ablation | 0.4524 | 1.8095 | 0.2557 | 0.4524 | 0.4524 |
| representation_comparison | 0.0000 | 0.0000 | 0.7648 | 0.0000 | 0.0000 |

Boundary: false-positive rates are pool-relative diagnostics for toy artifacts, not external safety certification.
