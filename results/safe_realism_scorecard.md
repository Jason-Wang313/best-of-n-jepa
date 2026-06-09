# Safe-Scorer Realism Scorecard

This generated scorecard compares selected-tail safe scoring with and without the toy value-shaped channel.

## Summary

- Families audited: `2`
- No-value safe improves raw in learned and visual: `True`
- Positive no-value conservative lower bounds: `True`
- Realism guard passed: `True`

## Rows

| Family | No-value - raw | Value - raw | Conservative lower | No-value channel | Guard |
|---|---:|---:|---:|---|---:|
| learned_jepa | 1.4900 | 1.8205 | 1.3608 | False | True |
| visual_jepa | 1.3836 | 1.7174 | 1.2337 | False | True |

Boundary: the no-value safe scorer still uses pilot real-utility labels, but not eval real utilities or the value-shaped feature channel.
