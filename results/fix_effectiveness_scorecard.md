# Fix Effectiveness Scorecard

This generated scorecard compares raw latent scoring, ordinary calibration, selected-tail calibration, the full safe scorer, value-shaped scoring, and the oracle high-N curve.

## Summary

- Families audited: `5`
- Safe scorer improves high-N real utility in: `5` families
- Safe scorer improves deployment gate in: `5` families
- Mean safe oracle-gap closure: `0.9916`

## Rows

| Family | Raw | Ordinary | Tail | Safe | Value | Oracle | Safe gap closed | Raw gate | Safe gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| controlled_shortcut | -0.5138 | 0.8091 | 0.8055 | 1.1409 | 1.1467 | 1.1467 | 0.9965 | block_high_n | allow_high_n |
| learned_jepa | -0.6796 | 0.7837 | 0.8280 | 1.1409 | 1.1467 | 1.1467 | 0.9968 | block_high_n | allow_high_n |
| visual_jepa | -0.5804 | 0.8074 | 0.8459 | 1.1370 | 1.1542 | 1.1542 | 0.9901 | block_high_n | allow_high_n |
| multimodal_latent | 0.6566 | 0.8024 | 0.8394 | 1.1398 | 1.1467 | 1.1467 | 0.9858 | collect_pilot_labels | allow_high_n |
| representation_comparison | 0.8038 | 0.8354 | 0.8432 | 1.1332 | 1.1369 | 1.1369 | 0.9889 | collect_pilot_labels | allow_high_n |

Boundary: safe scoring is evaluated only in controlled CPU toy settings with pilot labels and toy value-shaped features.
