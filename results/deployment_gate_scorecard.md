# Deployment Gate Scorecard

This file is generated from per-seed curve CSV artifacts. It summarizes high-N deployment gates, regret, stop rules, and repair-induced gate changes.

## Summary

- Families audited: `5`
- Raw families blocked or sent to pilot labels: `5`
- Value-shaped families allowed or stopped early: `5`
- Calibrated gate improvements: `4`
- Value-shaped gate improvements: `5`
- Mean value-shaped high-N real-utility improvement: `1.2193`

## Rows

| Family | Raw gate | Calibrated gate | Value gate | Calibrated minus raw | Value minus raw | Raw regret |
|---|---|---|---|---:|---:|---:|
| controlled_shortcut | block_high_n | collect_pilot_labels | allow_high_n | 1.3229 | 1.6605 | 1.6606 |
| learned_jepa | block_high_n | collect_pilot_labels | allow_high_n | 1.5030 | 1.8263 | 1.8264 |
| visual_jepa | block_high_n | collect_pilot_labels | allow_high_n | 1.3916 | 1.7346 | 1.7346 |
| multimodal_latent | collect_pilot_labels | allow_high_n | allow_high_n | 0.4901 | 0.4901 | 0.4901 |
| representation_comparison | collect_pilot_labels | collect_pilot_labels | allow_high_n | 0.0335 | 0.3851 | 0.3852 |

Boundary: gates are diagnostic policies for toy artifacts, not deployment certification.
