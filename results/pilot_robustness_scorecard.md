# Pilot Robustness Scorecard

This generated scorecard audits pilot-label budget sensitivity for learned and visual JEPA-style repairs.

## Summary

- Learned budgets: `[1, 2, 4, 6, 8, 12]`
- Visual budgets: `[1, 2, 4, 6, 8, 12]`
- Learned canonical budget grid present: `True`
- Visual budget rows present: `True`
- No-value positive counts: `6`
- Full safe positive counts: `12`

## Rows

| Family | Pilot states | Ordinary | Tail | Safe no-value | Safe value |
|---|---:|---:|---:|---:|---:|
| learned_jepa | 1 | 0.8731 | 0.7946 | 0.8201 | 1.0032 |
| learned_jepa | 2 | 0.8514 | 0.7990 | 0.8185 | 1.0078 |
| learned_jepa | 4 | 0.8414 | 0.8124 | 0.8031 | 1.1282 |
| learned_jepa | 6 | 0.7952 | 0.8234 | 0.8095 | 1.1407 |
| learned_jepa | 8 | 0.8086 | 0.8185 | 0.8231 | 1.1393 |
| learned_jepa | 12 | 0.7837 | 0.8280 | 0.8103 | 1.1409 |
| visual_jepa | 1 | 0.8624 | 0.8628 | 0.7888 | 0.8838 |
| visual_jepa | 2 | 0.7900 | 0.8041 | 0.7991 | 1.1220 |
| visual_jepa | 4 | 0.8058 | 0.8221 | 0.8218 | 1.1267 |
| visual_jepa | 6 | 0.7872 | 0.8071 | 0.8480 | 1.1421 |
| visual_jepa | 8 | 0.8067 | 0.8184 | 0.8006 | 1.1405 |
| visual_jepa | 12 | 0.8074 | 0.8459 | 0.8032 | 1.1370 |

Boundary: budget robustness is measured on small pilot-label toy artifacts, not as a universal sample-complexity guarantee.
