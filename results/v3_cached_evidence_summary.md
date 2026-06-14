# V3 Cached Evidence Summary

This generated report synthesizes existing canonical JSON/CSV artifacts for the v3 manuscript. It does not rerun the expensive experiment profile.

## Global Gates

- Families audited in the v3 matrix: `7`
- Score-up/utility-down families: `5`
- Large-regret families: `7`
- Weak-tail-rank families: `7`
- Positive safe/mode repairs: `7`
- Positive value/mode repairs: `7`
- Harsh-reviewer attack rounds: `50/50`
- Strict claim audit support: `28` supported, `0` unsupported promotable claims
- Artifact integrity: `173` / `173` checks

## Family Rows

| Family | Score gain | Real change | Regret | Tail rank | Tail false-positive | Repair gain | Value/mode gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Controlled shortcut | 2.7388 | -0.6610 | 1.6606 | -0.0694 | 0.4675 | 1.6547 | 1.6605 |
| Learned JEPA-style | 2.8207 | -0.8268 | 1.8264 | -0.1530 | 0.5563 | 1.8205 | 1.8263 |
| Flattened visual JEPA-style | 2.1255 | -0.7377 | 1.7346 | -0.0935 | 0.5312 | 1.7174 | 1.7346 |
| Nonlinear visual JEPA-style | 2.0382 | -0.7471 | 1.7441 | -0.1132 | 0.5461 | 1.7323 | 1.7440 |
| Multimodal latent | 2.7493 | 0.5094 | 0.4901 | -0.2039 | 0.0000 | 0.4832 | 0.4901 |
| Representation comparison | 2.3268 | 0.6571 | 0.3331 | -0.0229 | 0.0000 | 0.3295 | 0.3331 |
| Observability ablation | 1.4698 | -0.6610 | 1.6606 | 0.1099 | 0.4524 | 1.6605 | 1.6605 |

Boundary: v3 remains a controlled mechanism paper with guarded classic-control evidence. It does not claim real-robot, Fetch, Meta-World, or universal JEPA validation.
