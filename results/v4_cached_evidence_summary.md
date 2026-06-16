# V4 Cached Evidence Summary

This generated report layers benchmark discipline, protocol-freeze gates, and reviewer-rubric checks on top of the canonical v3 artifact synthesis. It reads existing CSV/JSON artifacts and does not rerun the expensive profile.

## Global Gates

- Families audited in the v4 matrix: `7`
- Guarded Gymnasium environments passing: `2/2`
- Protocol-freeze gates passing: `12/12`
- ICLR-style rubric axes passing: `7/7`
- Reviewer attack rounds passing: `60/60`
- Artifact integrity: `173` / `173` checks

## Benchmark Rows

| Environment | Score gain | Real change | Regret | No-value gain | Value gain | Guard |
|---|---:|---:|---:|---:|---:|---:|
| MountainCarContinuous-v0 | 0.5751 | -0.6103 | 2.2636 | 2.2622 | 2.2628 | True |
| Pendulum-v1 | 0.7614 | -10.6161 | 42.9529 | 24.5371 | 11.0606 | True |

## Family Rows

| Family | Score gain | Real change | Regret | Tail rank | Repair gain |
|---|---:|---:|---:|---:|---:|
| Controlled shortcut | 2.7388 | -0.6610 | 1.6606 | -0.0694 | 1.6547 |
| Learned JEPA-style | 2.8207 | -0.8268 | 1.8264 | -0.1530 | 1.8205 |
| Flattened visual JEPA-style | 2.1255 | -0.7377 | 1.7346 | -0.0935 | 1.7174 |
| Nonlinear visual JEPA-style | 2.0382 | -0.7471 | 1.7441 | -0.1132 | 1.7323 |
| Multimodal latent | 2.7493 | 0.5094 | 0.4901 | -0.2039 | 0.4832 |
| Representation comparison | 2.3268 | 0.6571 | 0.3331 | -0.0229 | 0.3295 |
| Observability ablation | 1.4698 | -0.6610 | 1.6606 | 0.1099 | 1.6605 |

## Protocol Gates

| Gate | Status | Evidence |
|---|---:|---|
| Code freeze | PASS | Generated scripts rebuild v4 evidence, PDF, Desktop copy, manifest, and final audit. |
| Seeds and tasks frozen | PASS | Canonical learned/visual pilot budgets are {1,2,4,6,8,12}; Gymnasium tasks are MountainCarContinuous-v0 and Pendulum-v1. |
| Metrics frozen | PASS | Exact selected utility, score gain, regret, tail rank, false-positive rate, marginal value, and gate status are schema-checked. |
| Baselines frozen | PASS | Random, raw latent, ordinary calibration, tail calibration, no-value safe, value-channel safe, explicit-state/value, and oracle rows remain separated. |
| Stress conditions frozen | PASS | Rank-preservation, false-positive, inference-scaling, over-selection, observability, multimodal, and benchmark stress tests are generated artifacts. |
| Claim gates frozen | PASS | Central claim scorecard supports all components and strict claim audit has zero unsupported promotable claims. |
| Benchmark guard frozen | PASS | Both classic-control environments pass exact-law, high-N risk, and repair gates under actual rollout returns. |
| No-value repair gate frozen | PASS | Learned and visual no-value safe scorers improve raw high-N utility without value-channel features. |
| Conservative margin gate frozen | PASS | Claim-margin scorecard supports learned and visual hallucination margins and repair lower bounds. |
| Negative controls frozen | PASS | Value or mode-aware scorers repair high-N tails where raw latent search over-selects. |
| Harsh-reviewer loop frozen | PASS | 60 reviewer attacks pass, including v4 benchmark, protocol, and reproducibility attacks. |
| Final reporting is measurement-only | PASS | Final v4 synthesis reads frozen CSV/JSON artifacts; it does not use benchmark failures as training feedback. |

Boundary: v4 remains a controlled JEPA-style mechanism paper plus guarded classic-control stress tests. It still does not claim real-robot, Fetch, Meta-World, broad benchmark, universal JEPA, or universal repair validation.
