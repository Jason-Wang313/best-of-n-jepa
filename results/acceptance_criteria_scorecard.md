# Acceptance Criteria Scorecard

This generated scorecard audits the paper-strengthening acceptance criteria against current canonical artifacts.

## Summary

- Overall status: `PASS`
- Criteria passed: `15`
- Criteria failed: `0`

## Criteria

| Category | Criterion | Status | Evidence |
|---|---|---:|---|
| claim_gates | strict claim audit has zero partial and zero unsupported promotable claims | PASS | {"num_partial": 0, "num_supported": 28, "num_unsupported": 0} |
| claim_gates | artifact integrity passes all canonical checks | PASS | {"num_checks": 173, "num_fail": 0, "overall_status": "PASS"} |
| safe_repair | learned full safe scorer closes at least 90 percent of high-N oracle gap | PASS | {"learned_jepa_safe_gap_closed": 0.9968042809885118, "threshold": 0.9} |
| safe_repair | visual full safe scorer closes at least 80 percent of high-N oracle gap | PASS | {"threshold": 0.8, "visual_jepa_safe_gap_closed": 0.9900597672604823} |
| safe_repair | safe scorer reduces selected-tail bottom-quartile mass in at least three core failure families | PASS | {"num_core_bottom_quartile_reduction_50": 3, "threshold": 3} |
| safe_realism | no-value safe scorer improves raw high-N utility in learned and visual artifacts | PASS | {"learned_visual_no_value_improves_raw": true, "num_families": 2} |
| safe_realism | no-value safe scorer has positive conservative lower-bound repair | PASS | {"learned_visual_positive_no_value_lower": true, "safe_realism_guard_passed": true} |
| nonlinear_visual | nonlinear visual JEPA passes representation, loss, failure, and repair guard | PASS | {"artifact_present": true, "nonlinear_visual_guard_passed": true, "num_rows": 1} |
| nonlinear_visual | nonlinear visual summary records JEPA checklist with no raw reconstruction objective | PASS | {"latent_space_prediction_and_scoring": true, "learned_action_conditioned_predictor": true, "learned_latent_encoder": true, "nonlinear_encoder": true, "predictive_target_embedding": true, "raw_reconstruction_main_objective": false, "visual_observations": true} |
| benchmark | Gymnasium classic-control benchmark guard passes in both audited environments | PASS | {"benchmark_guard_passed": true, "dependency_available": true, "num_envs": 2, "num_envs_passing_guard": 2} |
| benchmark | benchmark optional dependency is guarded rather than core | PASS | {"optional_dependency_present": true} |
| pilot_robustness | learned and visual pilot-budget grids cover ordinary, tail, no-value safe, and full safe repairs | PASS | {"learned_budget_states": [1, 2, 4, 6, 8, 12], "pilot_robustness_guard_passed": true, "visual_budget_states": [1, 2, 4, 6, 8, 12]} |
| jepa_validity | learned and visual JEPA artifacts use learned encoders, action-conditioned predictors, and target embeddings | PASS | {"learned": {"latent_space_prediction_and_scoring": true, "learned_action_conditioned_predictor": true, "learned_latent_encoder": true, "predictive_target_embedding": true, "raw_reconstruction_main_objective": false}, "visual": {"latent_space_prediction_and_scoring": true, "learned_action_conditioned_predictor": true, "learned_latent_encoder": true, "predictive_target_embedding": true, "raw_reconstruction_main_objective": false, "visual_observations": true}, "visual_nonlinear": {"latent_space_prediction_and_scoring": true, "learned_action_conditioned_predictor": true, "learned_latent_encoder": true, "nonlinear_encoder": true, "predictive_target_embedding": true, "raw_reconstruction_main_objective": false, "visual_observations": true}} |
| claim_boundaries | paper docs state Gymnasium evidence is classic-control only and not robotics validation | PASS | {"classic_control_mentions": 24, "real_robot_mentions": 4, "robotics_mentions": 12} |
| claim_boundaries | forbidden overclaim audit has no hits | PASS | {"forbidden_hits": []} |

Boundary: this scorecard proves the stated canonical artifact gates, not broad robotics or universal-repair claims.
