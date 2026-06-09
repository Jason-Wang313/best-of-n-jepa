# Guarded Benchmark Boundary

The repository now includes one guarded external benchmark artifact:

- `experiments/gymnasium_latent_benchmark.py`
- `experiments/gymnasium_benchmark_scorecard.py`
- `results/gymnasium_latent_benchmark_summary.json`
- `results/gymnasium_benchmark_scorecard_summary.json`

Scope: Gymnasium classic control only, currently `MountainCarContinuous-v0` and `Pendulum-v1`.

The benchmark claim is promoted only when the scorecard verifies:

- dependency availability for `gymnasium[classic-control]>=1.2`;
- exact environment names;
- deterministic candidate pools by seed/state;
- lossy proxy raw scoring;
- actual Gymnasium rollout return as real utility;
- exact finite-pool/Monte Carlo diagnostics;
- high-N selected-tail risk;
- repair by pilot-label safe scoring with and without a value-shaped proxy channel.

Still unsupported:

- FetchReach, FetchPush, Meta-World, or robotics benchmark validation;
- real-robot validation;
- broad benchmark generalization;
- universal repair or representation-training claims.
