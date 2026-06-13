# Differentiation From Rollout-Mismatch Papers

## What Is Reused Mathematically

The finite top-score law is support machinery from the general selection theorem. Given a fixed candidate pool distribution, a fixed scalar score `S`, and real utility `R`, the expected utility of selecting the maximum-score candidate among `N` samples is determined by the finite joint distribution of `(S, R)` with random tie handling.

This repository uses the same mathematical selection object, but instantiates `S` as a latent compatibility, latent value, or negative latent energy score.

## What Is New Scientifically

The scientific object here is representation-space planning:

- learned or controlled latent encoder `phi(o_t) -> z_t`;
- action-conditioned latent predictor `P(z_t, a_1:H) -> z_hat_{t+H}`;
- target or goal embedding `z_g`;
- latent score such as `-d(z_hat, z_g)`, `S=-E`, or latent value;
- true task utility `R` after executing the selected action sequence.

The failure mode is latent tail hallucination: high latent scores can select candidates whose real utility is poor because the latent representation or latent scorer does not preserve real-utility ordering in the upper score tail.

## Forbidden Claims

Do not claim:

- physical robot evidence;
- a general JEPA training recipe;
- that high `N` is safe without tail-rank evidence;
- that a controlled hand-designed encoder experiment is a JEPA-style learned model;
- that the theorem proves the representation is good;
- that this project studies imagined-vs-real rollout dynamics mismatch as its main contribution.

## Experiments Required To Avoid A Rename-Only Project

The repository must include all of the following:

- controlled latent bottleneck distortion with multiple encoders;
- a learned JEPA-style encoder and action-conditioned latent predictor trained with a joint-embedding predictive loss;
- a visual-observation JEPA-style toy where the encoder consumes flattened image observations rather than explicit state variables;
- multimodal latent futures where hidden modes are collapsed or misrepresented;
- explicit latent-real rank and tail-rank diagnostics;
- generated selected-tail false-positive and rank-preservation scorecards;
- generated inference-scaling marginal-value and stop-rule scorecard;
- generated over-selection scorecard comparing real-utility peak `N` against high-N latent score gains;
- risk-sensitive selected-tail calibration and value-shaped latent scoring repair;
- a state-space planner baseline named as such, not as a WAM scorer.

If these artifacts are absent, the build should be treated as scientifically incomplete.
