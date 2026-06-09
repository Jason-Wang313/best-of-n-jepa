# Overselection Scorecard

This file is generated from aggregate CSV artifacts. It audits whether real utility peaks at a smaller candidate count while latent score keeps improving up to high `N`.

## Summary

- Families audited: `6`
- Raw families whose real-utility peak occurs before high `N`: `6`
- Raw families with over-selection loss above 0.03: `5`
- Raw families with severe over-selection loss above 0.50: `4`
- Raw families where score keeps improving after the real peak: `6`
- Raw families whose stop rule triggers before high `N`: `6`
- Value-shaped or mode-aware high-N repairs: `6`

## Rows

| Family | Peak N | High N | Peak real | High-N real | Overselect loss | Score gain after peak | Stop rule N | Value/mode repair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| controlled_shortcut | 1 | 64 | 0.1472 | -0.5138 | 0.6610 | 2.7388 | 2.00 | 1.6605 |
| learned_jepa | 1 | 64 | 0.1472 | -0.6796 | 0.8268 | 2.8207 | 2.00 | 1.8263 |
| visual_jepa | 1 | 64 | 0.1573 | -0.5804 | 0.7377 | 2.1255 | 2.00 | 1.7346 |
| multimodal_latent | 8 | 64 | 0.6964 | 0.6566 | 0.0398 | 0.2863 | 16.00 | 0.4901 |
| observability_ablation | 1 | 64 | 0.1472 | -0.5138 | 0.6610 | 1.4698 | 2.00 | 1.6605 |
| representation_comparison | 16 | 64 | 0.8052 | 0.8038 | 0.0015 | 0.0476 | 32.00 | 0.3331 |

Boundary: over-selection loss is measured on finite toy candidate pools. It is a diagnostic for these artifacts, not a universal stopping guarantee.
