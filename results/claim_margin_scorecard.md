# Claim Margin Scorecard

This generated scorecard uses conservative interval arithmetic on aggregate CSV artifacts. It reports lower bounds for score gains and repair effects, and upper bounds for real-utility change, tail rank, and exact-law error.

## Summary

- Families audited: `6`
- Robust score-gain families: `6`
- Robust real-drop families: `4`
- Robust hallucination-margin families: `3`
- Robust calibrated/mode repair families: `6`
- Robust value/mode repair families: `6`
- Learned JEPA robust hallucination margin: `True`
- Visual JEPA robust hallucination margin: `True`

## Rows

| Family | Score gain lower | Real change upper | Regret lower | Tail-rank upper | Cal/mode repair lower | Value/mode repair lower | Exact-law MAE upper |
|---|---:|---:|---:|---:|---:|---:|---:|
| controlled_shortcut | 2.7200 | -0.5926 | 1.5817 | -0.0080 | 1.5714 | 1.5800 | 0.0055 |
| learned_jepa | 2.1619 | -0.7431 | 1.7342 | -0.0646 | 1.7251 | 1.7306 | 0.0037 |
| visual_jepa | 2.0165 | -0.6427 | 1.6422 | -0.0360 | 1.6070 | 1.6415 | 0.0079 |
| multimodal_latent | 2.7045 | 0.5676 | 0.4409 | -0.0933 | 0.4191 | 0.4198 | 0.0030 |
| observability_ablation | 1.4574 | -0.5926 | 1.5817 | 0.2093 | 1.5800 | 1.5800 | 0.0055 |
| representation_comparison | 2.2338 | 0.8540 | 0.2569 | 0.2578 | 0.0345 | 0.0420 | 0.0119 |

Boundary: these margins are conservative checks over small CPU-toy seed intervals. They strengthen toy claims but do not constitute benchmark or robot validation.
