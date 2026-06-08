# Claims And Artifact Requirements

## JEPA Validity Checklist

An experiment may be labeled **JEPA-style** only when it has all of the following:

- learned latent encoder `phi(o_t)`;
- learned action-conditioned predictor `P(phi(o_t), a_1:H)`;
- predictive target embedding `phi_target(o_{t+H})`;
- latent-space prediction and latent-space scoring;
- no raw observation or raw state reconstruction objective as the main training objective or planner score.

Experiments that use hand-designed encoders must be labeled **controlled latent-planning toy**.

## Claim Categories

The claim audit separates:

1. theorem claims;
2. controlled latent-planning toy claims;
3. learned JEPA-style toy claims;
4. visual JEPA-style toy claims;
5. multimodal latent-future claims;
6. controlled observability-ablation claims;
7. repair and calibration claims;
8. cross-family paper scorecard claims;
9. exact-law validation claims;
10. interval robustness claims;
11. deployment-gate claims;
12. selected-tail false-positive scorecard claims;
13. rank-preservation scorecard claims;
14. inference-scaling scorecard claims;
15. over-selection scorecard claims;
16. central-claim scorecard claims;
17. conservative claim-margin scorecard claims;
18. artifact-integrity claims;
19. optional benchmark claims;
20. unsupported future robotics claims;
21. forbidden/overclaim checks.

Promotable claims must be `SUPPORTED` for `scripts/run_claim_audit.sh --fail-on-error` to pass. Unsupported future claims are kept as explicit non-claims and do not become paper results.

## Core Supported Claim Target

The repository should support this paper sentence:

> Best-of-N latent planning can amplify representation-space rank errors: as `N` grows, the best-looking JEPA latent future can become worse or no better in real utility, but value-shaped or calibrated latent scoring can repair the selected tail.

Support requires artifacts showing:

- exact selected latent score improves with `N`;
- exact selected real utility saturates or drops;
- tail rank correlation is weak or negative;
- high-N regret is meaningful;
- calibrated or value-shaped scoring improves high-N real utility;
- tail-aware pilot calibration is separated from ordinary calibration when the artifact includes it;
- exact finite-pool law and Monte Carlo estimates agree.

## Required Artifact Evidence

- `latent_distortion_summary.json`: controlled encoder distortion, calibrated shortcut repair, and value-shaped repair.
- `multimodal_latent_summary.json`: collapsed or optimistic latent futures with high-N risk.
- `learned_jepa_summary.json`: learned joint-embedding predictive model, JEPA checklist, ordinary pilot calibration, and tail-aware pilot calibration.
- `visual_jepa_summary.json`: learned joint-embedding predictive model over flattened visual toy observations.
- `representation_comparison_summary.json`: random, oracle, state-space planner baseline, latent distance/energy, calibrated, and value-shaped comparisons.
- `observability_ablation_summary.json`: controlled hidden-mode observability ablation showing how selected-tail risk changes as the latent score can use more task-relevant mode information.
- `repair_deployment_summary.json`: raw-vs-repaired high-N utility and deployment-gate transitions.
- `paper_scorecard_summary.json`: cross-family effect-size summary generated from canonical CSV artifacts.
- `exact_law_scorecard_summary.json`: exact finite-pool law versus Monte Carlo validation summary.
- `interval_scorecard_summary.json`: confidence-interval robustness summary for failure and repair directions.
- `deployment_gate_scorecard_summary.json`: high-N deployment-gate, regret, stop-rule, and gate-repair summary.
- `tail_false_positive_scorecard_summary.json`: selected high-score tail false-positive rates, bottom-quartile enrichment, and repair reductions across core families.
- `rank_preservation_scorecard_summary.json`: high-N selected-tail rank/quality violation counts and calibrated/value-shaped or mode-aware repair counts.
- `inference_scaling_scorecard_summary.json`: candidate-count marginal value, score-up/utility-down, stop-rule, and high-N repair counts across core families.
- `overselection_scorecard_summary.json`: real-utility peak `N`, high-N over-selection loss, post-peak latent-score gain, and repair counts across core families.
- `central_claim_scorecard_summary.json`: generated audit of the exact paper claim sentence across learned JEPA validity, learned high-N failure, repair, selected-tail distortion, inference pressure, exact-law checks, and deployment gates.
- `claim_margin_scorecard_summary.json`: conservative interval lower-bound/upper-bound audit for score gains, real-utility drops, high-N regret, tail rank, exact-law error, and repair margins.
- `artifact_integrity_summary.json`: generated file/schema/effect-size/exact-law/interval/gate/JEPA-validity consistency report.
- `claims_status.json`: grouped claims and not-WAM-clone checks.

## Required Metrics

Core CSV artifacts must include:

- selected real utility vs `N`;
- selected latent score vs `N`;
- exact finite-pool selected utility;
- Monte Carlo selected utility estimate;
- exact-law prediction error;
- latent-real tail gap;
- top-score-tail real utility;
- rank correlation;
- tail rank correlation;
- high-N regret;
- oracle-minus-latent gap;
- marginal value per added candidate;
- deployment gate decision;
- calibration improvement;
- selected-tail false-positive rate;
- selected-tail bottom-quartile enrichment;
- selected-tail real-utility quantile;
- rank-preservation violation proxy;
- selected-tail repair proxy;
- marginal real utility per additional candidate;
- stop-rule trigger summary;
- real-utility peak candidate count;
- high-N over-selection loss;
- latent-score gain after the real-utility peak;
- seed-level variance or confidence intervals.

## Forbidden Claims

Do not claim:

- “We prove JEPA works.”
- “We solve robot planning.”
- “We validate on real robots.”
- “This is a universal JEPA training recipe.”
- “Best-of-N always helps.”
- “Calibration always fixes latent planning.”
- “This is not toy evidence.”

## Claim Discipline

Selected latent-score monotonicity claims must use exact finite-pool curves. Real-utility claims must use confidence intervals from seeds or state-conditioned pools. Controlled latent-planning toy results cannot be promoted as JEPA-style learned results. Unsupported robotics and benchmark claims belong in limitations or future work.
