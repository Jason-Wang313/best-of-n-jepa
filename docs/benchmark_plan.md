# Benchmark Plan

No optional robotics or heavy benchmark adapter is part of the core v1/v2 artifact set.

The current repository is CPU-first and toy-level. Optional benchmark validation is future work unless it is guarded by separate scripts, dependency probes, artifact checks, and explicit claim boundaries.

Potential future adapters:

- Gymnasium classic control or simple navigation for cheap state-space validation;
- visual toy observations with a learned encoder before real robotics;
- FetchReach or FetchPush only if dependencies are already available;
- Meta-World only if installation and runtime are stable.

Any future benchmark claim must report:

- dependency availability;
- exact environment/task name;
- candidate generator;
- latent encoder/predictor/scorer;
- real utility definition;
- exact finite-pool law validation;
- selected latent score and selected real utility vs `N`;
- not-real-robot boundary unless a real robot is actually used.

Until then, benchmark and robotics claims remain unsupported future work.
