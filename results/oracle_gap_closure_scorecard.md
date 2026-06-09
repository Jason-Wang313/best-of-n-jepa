# Oracle Gap Closure Scorecard

This generated scorecard measures how much of the high-N oracle gap is closed by the full safe scorer and whether selected-tail false positives are reduced.

## Summary

- Families audited: `5`
- Learned JEPA safe gap closed: `0.9968`
- Visual JEPA safe gap closed: `0.9901`
- Core families with at least 50% bottom-quartile reduction: `3`
- Learned and visual positive conservative repair lower bounds: `True`

## Rows

| Family | Safe gap closed | Conservative lower | Bottom-q reduction | Safe lower real | Safe regret |
|---|---:|---:|---:|---:|---:|
| controlled_shortcut | 0.9965 | 0.9463 | 1.0000 | 1.1242 | 0.0058 |
| learned_jepa | 0.9968 | 0.9445 | 1.0000 | 1.1273 | 0.0058 |
| visual_jepa | 0.9901 | 0.9264 | 1.0000 | 1.1106 | 0.0172 |
| multimodal_latent | 0.9858 | 0.8550 | 0.0000 | 1.1321 | 0.0070 |
| representation_comparison | 0.9889 | 0.1035 | 0.0000 | 1.0216 | 0.0037 |

Boundary: oracle-gap closure is computed against finite toy candidate pools and is not an external validation claim.
