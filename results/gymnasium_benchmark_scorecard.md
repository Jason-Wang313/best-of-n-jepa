# Gymnasium Benchmark Scorecard

This generated scorecard audits the guarded external benchmark artifacts. The scope is classic-control Gymnasium environments only.

## Summary

- Dependency available: `True`
- Environments audited: `2`
- Environments passing all gates: `2`
- Benchmark guard passed: `True`

## Rows

| Env | Score gain | Real change | Raw regret | Exact law | Risk | Safe no-value | Safe value |
|---|---:|---:|---:|---:|---:|---:|---:|
| mountain_car_continuous | 0.5751 | -0.6103 | 2.2636 | True | True | True | True |
| pendulum | 0.7614 | -10.6161 | 42.9529 | True | True | True | True |

Boundary: this is external classic-control validation. It is not robotics, Fetch, Meta-World, or real-robot validation.
