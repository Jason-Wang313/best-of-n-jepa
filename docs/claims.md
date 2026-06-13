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
5. nonlinear visual JEPA-style toy claims;
6. multimodal latent-future claims;
7. controlled observability-ablation claims;
8. repair and calibration claims;
9. safe no-value selected-tail repair claims;
10. pilot-budget robustness claims;
11. guarded Gymnasium classic-control benchmark claims;
12. cross-family paper scorecard claims;
13. exact-law validation claims;
14. interval robustness claims;
15. deployment-gate claims;
16. selected-tail false-positive scorecard claims;
17. rank-preservation scorecard claims;
18. inference-scaling scorecard claims;
19. over-selection scorecard claims;
20. central-claim scorecard claims;
21. conservative claim-margin scorecard claims;
22. safe selected-tail repair scorecard claims;
23. paper-strengthening acceptance-criteria claims;
24. artifact-integrity claims;
25. unsupported future robotics/heavy-benchmark claims;
26. forbidden/overclaim checks.

Promotable claims must be `SUPPORTED` for `scripts/run_claim_audit.sh --fail-on-error` to pass. Unsupported future claims are kept as explicit non-claims and do not become paper results.

## Core Supported Claim Target

The repository should support this paper sentence:

> JEPA-style latent planners can chase representation shadows: as the candidate budget `N` grows, the top-scored latent future can become worse or no better in real utility, while risk-sensitive selected-tail calibration and value-shaped scoring can repair the selected tail in the controlled toy settings audited here.

The stronger repair target is scoped more narrowly:

> In these controlled JEPA-style toy settings, pilot-label tail calibration with uncertainty and false-positive penalties can nearly close the high-N oracle gap when the pilot labels or value-shaped feature channel reveal the missing task information.

Support requires artifacts showing:

- exact selected latent score improves with `N`;
- exact selected real utility saturates or drops;
- tail rank correlation is weak or negative;
- high-N regret is meaningful;
- calibrated or value-shaped scoring improves high-N real utility;
- tail-aware pilot calibration is separated from ordinary calibration when the artifact includes it;
- the full safe scorer is separated from ordinary calibration, tail-only calibration, uncertainty-only scoring, and false-positive-only scoring;
- learned JEPA safe repair closes at least `90%` of the high-N oracle gap in canonical artifacts;
- visual JEPA safe repair closes at least `80%` of the high-N oracle gap in canonical artifacts;
- no-value safe scorers improve raw high-N real utility in learned and visual artifacts without eval real utilities or the value-shaped feature channel;
- the safe scorer reduces selected-tail bottom-quartile false positives by at least `50%` in the strongest core failure families;
- learned and visual safe repairs have positive conservative lower-bound margins;
- the nonlinear visual JEPA artifact has a nonlinear learned encoder, decreasing predictive loss, raw score-up/utility-down failure, and safe repair;
- the guarded benchmark artifact passes exact-law diagnostics, high-N risk, and repair gates on both classic-control Gymnasium environments;
- exact finite-pool law and Monte Carlo estimates agree.

## Required Artifact Evidence

- `latent_distortion_summary.json`: controlled encoder distortion, calibrated shortcut repair, and value-shaped repair.
- `multimodal_latent_summary.json`: collapsed or optimistic latent futures with high-N risk.
- `learned_jepa_summary.json`: learned joint-embedding predictive model, JEPA checklist, ordinary pilot calibration, and tail-aware pilot calibration.
- `visual_jepa_summary.json`: learned joint-embedding predictive model over flattened visual toy observations.
- `visual_nonlinear_jepa_summary.json`: nonlinear one-hidden-layer visual JEPA-style model with no raw reconstruction objective.
- `gymnasium_latent_benchmark_summary.json`: guarded external classic-control benchmark over Gymnasium `MountainCarContinuous-v0` and `Pendulum-v1` when the optional benchmark extra is installed.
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
- `fix_effectiveness_scorecard_summary.json`: raw, ordinary, tail-aware, safe, value-shaped, and oracle high-N repair comparison.
- `oracle_gap_closure_scorecard_summary.json`: percent of oracle gap closed, conservative safe lower bounds, and selected-tail false-positive reduction.
- `repair_ablation_scorecard_summary.json`: attribution across ordinary calibration, tail weighting, uncertainty, false-positive penalty, full safe scoring, and learned JEPA pilot budgets.
- `nonlinear_visual_scorecard_summary.json`: claim gate for nonlinear visual JEPA validity, raw failure, exact-law diagnostics, and repair.
- `gymnasium_benchmark_scorecard_summary.json`: claim gate for guarded classic-control external validation.
- `safe_realism_scorecard_summary.json`: no-value versus value-channel safe scorer realism gate.
- `pilot_robustness_scorecard_summary.json`: learned and visual pilot-budget robustness gate.
- `acceptance_criteria_scorecard_summary.json`: direct acceptance gate for the paper-strengthening plan requirements.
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
- upper-score-tail real utility;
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
- seed-level variance or confidence intervals;
- oracle gap closed by the safe scorer;
- conservative safe repair lower bound;
- no-value safe repair lower bound;
- selected-tail bottom-quartile reduction;
- ablation attribution for tail weighting, uncertainty, and false-positive penalties;
- pilot-budget robustness at the available budgets from `{1, 2, 4, 6, 8, 12}`.

## Forbidden Claims

Do not claim:

- “We prove JEPA works.”
- “We solve robot planning.”
- “We validate on real robots.”
- “This is a universal JEPA training recipe.”
- “More candidates always help.”
- “Calibration always fixes latent planning.”
- “A universal fix for latent planning.”
- “JEPA solved.”
- “This is not toy evidence.”

## Claim Discipline

Selected latent-score monotonicity claims must use exact finite-pool curves. Real-utility claims must use confidence intervals from seeds or state-conditioned pools. Controlled latent-planning toy results cannot be promoted as JEPA-style learned results. The guarded benchmark claim is classic-control Gymnasium only; unsupported Fetch, Meta-World, robotics, and broad benchmark claims belong in limitations or future work.

Value-shaped scoring is a best-case representation baseline. When the safe scorer uses a value-shaped feature channel, the result should be described as controlled evidence that task information can repair selected-tail ranking, not as a deployable oracle or general calibration guarantee.
