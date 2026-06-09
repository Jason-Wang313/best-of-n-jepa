# Deployment Gate Scorecard

This file is generated from per-seed curve CSV artifacts. It summarizes high-N deployment gates, regret, stop rules, and repair-induced gate changes.

## Summary

- Families audited: `5`
- Raw families blocked or sent to pilot labels: `5`
- Value-shaped families allowed or stopped early: `5`
- Calibrated gate improvements: `5`
- Value-shaped gate improvements: `5`
- Mean value-shaped high-N real-utility improvement: `1.2089`

## Rows

| Family | Raw gate | Calibrated gate | Value gate | Calibrated minus raw | Value minus raw | Raw regret |
|---|---|---|---|---:|---:|---:|
| controlled_shortcut | block_high_n | allow_high_n | allow_high_n | 1.6547 | 1.6605 | 1.6606 |
| learned_jepa | block_high_n | allow_high_n | allow_high_n | 1.8205 | 1.8263 | 1.8264 |
| visual_jepa | block_high_n | allow_high_n | allow_high_n | 1.7174 | 1.7346 | 1.7346 |
| multimodal_latent | collect_pilot_labels | allow_high_n | allow_high_n | 0.4832 | 0.4901 | 0.4901 |
| representation_comparison | collect_pilot_labels | allow_high_n | allow_high_n | 0.3295 | 0.3331 | 0.3331 |

Boundary: gates are diagnostic policies for toy artifacts, not deployment certification.
