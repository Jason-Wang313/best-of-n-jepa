# Claims Status

## Not WAM Clone
- differentiation_doc_exists: `True`
- jepa_checklist_exists: `True`
- learned_encoder_and_predictor_exist: `True`
- target_future_embedding_exists: `True`
- latent_score_not_real_utility_only: `True`
- latent_scorer_comparison_artifact_exists: `True`
- tail_rank_artifact_exists: `True`
- learned_jepa_artifact_exists: `True`
- visual_jepa_artifact_exists: `True`
- observability_ablation_exists: `True`
- repair_artifact_exists: `True`
- paper_scorecard_exists: `True`
- exact_law_scorecard_exists: `True`
- interval_scorecard_exists: `True`
- deployment_gate_scorecard_exists: `True`
- tail_false_positive_scorecard_exists: `True`
- rank_preservation_scorecard_exists: `True`
- inference_scaling_scorecard_exists: `True`
- overselection_scorecard_exists: `True`
- central_claim_scorecard_exists: `True`
- claim_margin_scorecard_exists: `True`
- artifact_integrity_exists: `True`
- forbidden_hits: `[]`

## Theorem
- Claim 1: **SUPPORTED** - Exact finite tie-aware Best-of-N law is implemented and documented for latent scores. Evidence: src/latent_best_of_n/theorem.py; docs/theory.md
- Claim 2: **SUPPORTED** - Core experiments report exact finite-pool curves, Monte Carlo estimates, and exact-law error diagnostics. Evidence: required curve columns checked in results/tables/*.csv

## Controlled Latent Planning Toy
- Claim 3: **SUPPORTED** - Controlled latent bottleneck distortion has large latent-tail hallucination and repair margins. Evidence: {"calibrated_minus_shortcut_high_n": 1.3229101330498219, "good_tail_rank": 0.9949758031096382, "shortcut_high_n_regret": 1.6605573905510018, "shortcut_real_change": -0.6609945980130898, "shortcut_score_gain": 2.7388334937996204, "shortcut_tail_gap": -0.6129210463817693, "value_minus_shortcut_high_n": 1.660536716084633, "value_tail_rank": 0.9949758031096382}

## Learned Jepa Style Toy
- Claim 4: **SUPPORTED** - At least one experiment satisfies the JEPA-style validity checklist. Evidence: learned_jepa_summary.jepa_validity_checklist={'latent_space_prediction_and_scoring': True, 'learned_action_conditioned_predictor': True, 'learned_latent_encoder': True, 'predictive_target_embedding': True, 'raw_reconstruction_main_objective': False}
- Claim 5: **SUPPORTED** - Learned JEPA-style experiment shows latent false positives, high-N degradation, exact-law agreement, and strong repair. Evidence: {"calibrated_minus_learned_high_n": 1.4748326904145086, "calibrated_repair_seed_count": 3, "learned_exact_vs_mc_mae": 0.0028828111703194576, "learned_high_n_regret": 1.8263682643278918, "learned_real_change": -0.82680547178998, "learned_score_gain": 2.8207357711029672, "learned_tail_rank": -0.15297042857841062, "loss_decreased_seed_count": 3, "max_val_loss_ratio": 0.41226005454324627, "random_minus_learned_high_n": 0.8277237941830521, "tail_budget_max_minus_ordinary_high_n": 0.028159287686714496, "tail_calibrated_minus_calibrated_high_n": 0.028159287686714496, "tail_calibrated_minus_learned_high_n": 1.502991978101223, "tail_calibrated_repair_seed_count": 3, "value_minus_learned_high_n": 1.826347589861523}

## Visual Jepa Style Toy
- Claim 6: **SUPPORTED** - Visual-observation JEPA-style toy reproduces latent tail hallucination and selected-tail repair. Evidence: {"calibrated_minus_visual_high_n": 1.3915779559285268, "calibrated_repair_seed_count": 3, "loss_decreased_seed_count": 3, "max_val_loss_ratio": 0.33732485827682995, "tail_calibrated_minus_visual_high_n": 1.383486132674201, "tail_calibrated_repair_seed_count": 3, "value_minus_visual_high_n": 1.7345970268742263, "visual_high_n_regret": 1.73462745732577, "visual_observations": true, "visual_real_change": -0.7377067472583555, "visual_score_gain": 2.12549295564338, "visual_tail_rank": -0.09350807886682326}

## Multimodal Latent Futures
- Claim 7: **SUPPORTED** - Multimodal latent futures expose high-N risk from collapsed or optimistic latent modes. Evidence: {"all_seed_risk_records": true, "collapsed_high_n_drop_from_peak": 0.03978915877038969, "collapsed_score_gain": 2.7492991786293404, "collapsed_tail_rank": -0.2038728167250352, "mode_preserving_gap_high_n": 0.49011115183404474}

## Controlled Observability Ablation
- Claim 8: **SUPPORTED** - Controlled hidden-mode observability ablation shows latent-tail failure weakens when the score can use task-relevant mode information. Evidence: {"hidden_blind_high_n_regret": 1.6605573905510018, "hidden_blind_real_change": -0.6609945980130898, "hidden_blind_score_gain": 1.4697762438428301, "mode_aware_high_n_regret": 2.0674466368886257e-05, "mode_aware_minus_hidden_blind_real": 1.660536716084633, "regret_reduction": 1.660536716084633, "supports_observability_mechanism": true, "tail_gap_improvement": 1.3683980892501166}

## Repair And Calibration
- Claim 9: **SUPPORTED** - Representation-space comparison separates random, oracle, baseline, latent, calibrated, and value-shaped scorers. Evidence: {"calibrated_minus_random_high_n": 0.5491306090939323, "jepa_high_n_regret": 0.38515125902832376, "oracle_minus_random_high_n": 0.9007978304423611, "value_high_n_regret": 2.0674466368886257e-05, "value_minus_jepa_high_n": 0.3851305845619549}
- Claim 10: **SUPPORTED** - Repair/deployment summary shows raw high-N risk gates can be improved by value-shaped or calibrated scoring. Evidence: num_gate_repairs_value_shaped=5; table=results\tables\repair_deployment_summary.csv

## Paper Scorecard
- Claim 11: **SUPPORTED** - Cross-family scorecard summarizes core latent-tail failure and repair effect sizes. Evidence: {"figure": "results\\figures\\fig10_paper_scorecard.png", "num_calibrated_repairs_tail": 5, "num_families": 5, "num_large_high_n_regret": 5, "num_score_up_utility_down": 3, "num_value_repairs_tail": 5, "num_weak_or_negative_tail_rank": 5, "table": "results\\tables\\paper_scorecard.csv"}

## Exact Law Validation
- Claim 12: **SUPPORTED** - Exact finite-pool Best-of-N curves agree with Monte Carlo checks across experiment families. Evidence: {"figure": "results\\figures\\fig11_exact_law_scorecard.png", "max_exact_vs_mc_real_mae": 0.0066088047575072, "max_exact_vs_mc_score_mae": 0.0083879752205087, "num_families": 6, "table": "results\\tables\\exact_law_scorecard.csv", "total_rows": 245}

## Interval Robustness
- Claim 13: **SUPPORTED** - Core failure and repair directions survive conservative confidence-interval checks. Evidence: {"figure": "results\\figures\\fig12_interval_scorecard.png", "num_families": 5, "num_interval_calibrated_repair": 4, "num_interval_large_regret": 5, "num_interval_score_up_utility_down": 3, "num_interval_value_repair": 5, "num_interval_weak_tail_rank": 5, "table": "results\\tables\\interval_scorecard.csv"}

## Deployment Gates
- Claim 14: **SUPPORTED** - Deployment-gate scorecard flags raw high-N latent planners and shows repair-induced gate improvements. Evidence: {"figure": "results\\figures\\fig13_deployment_gate_scorecard.png", "mean_value_minus_raw_high_n_real": 1.2193446138432762, "num_calibrated_gate_improvements": 4, "num_families": 5, "num_raw_block_or_collect": 5, "num_value_allow_or_stop": 5, "num_value_gate_improvements": 5, "table": "results\\tables\\deployment_gate_scorecard.csv"}

## Tail False Positive Scorecard
- Claim 15: **SUPPORTED** - Selected-tail false-positive scorecard shows high latent-score tails contain bottom-quartile real-utility candidates in the strongest failure families and repairs reduce that tail mass. Evidence: {"figure": "results\\figures\\fig16_tail_false_positive_scorecard.png", "num_calibrated_or_mode_reduces_bottom_quartile": 4, "num_families": 6, "num_raw_bottom_quartile_enriched": 4, "num_raw_tail_quantile_below_half": 4, "num_value_or_mode_reduces_bottom_quartile": 4, "table": "results\\tables\\tail_false_positive_scorecard.csv"}

## Rank Preservation Scorecard
- Claim 16: **SUPPORTED** - Rank-preservation scorecard shows raw high-N latent planners violate selected-tail rank/quality diagnostics and repaired scorers reduce selected-tail risk in the toy artifacts. Evidence: {"figure": "results\\figures\\fig17_rank_preservation_scorecard.png", "num_calibrated_or_mode_tail_repairs": 5, "num_families": 6, "num_raw_rank_preservation_violations": 6, "num_raw_tail_quality_bad": 4, "num_value_or_mode_tail_repairs": 6, "num_value_or_mode_tail_safe": 6, "table": "results\\tables\\rank_preservation_scorecard.csv"}

## Inference Scaling Scorecard
- Claim 17: **SUPPORTED** - Inference-scaling scorecard shows raw latent scores keep improving with more candidates after real-utility marginal value becomes negative or stop rules trigger in the toy artifacts. Evidence: {"figure": "results\\figures\\fig18_inference_scaling_scorecard.png", "num_families": 6, "num_raw_any_negative_real_marginal": 6, "num_raw_positive_score_gain": 6, "num_raw_score_improves_all_steps": 6, "num_raw_score_up_utility_down": 4, "num_raw_stop_before_high_n": 6, "num_value_or_mode_high_n_repairs": 6, "table": "results\\tables\\inference_scaling_scorecard.csv"}

## Overselection Scorecard
- Claim 18: **SUPPORTED** - Over-selection scorecard shows real utility often peaks before high N while latent score continues improving, exposing a concrete stopping target in the toy artifacts. Evidence: {"figure": "results\\figures\\fig19_overselection_scorecard.png", "num_families": 6, "num_raw_overselection_loss_gt_0_03": 5, "num_raw_real_peak_before_high_n": 5, "num_raw_score_keeps_improving_after_peak": 5, "num_raw_severe_overselection_loss": 4, "num_raw_stop_before_high_n": 6, "num_value_or_mode_high_n_repairs": 6, "table": "results\\tables\\overselection_scorecard.csv"}

## Central Claim Scorecard
- Claim 19: **SUPPORTED** - Central claim scorecard ties the one-sentence paper claim to learned JEPA failure, selected-tail distortion, exact-law checks, and repair evidence. Evidence: {"central_claim_supported": true, "figure": "results\\figures\\fig20_central_claim_scorecard.png", "learned_calibrated_repair": 1.4748326904145086, "learned_high_n_regret": 1.826368264327892, "learned_raw_real_change": -0.82680547178998, "learned_raw_score_gain": 2.8207357711029672, "learned_tail_rank_correlation": -0.1529704285784106, "learned_value_repair": 1.8263475898615233, "num_components": 9, "num_supported": 9, "num_unsupported": 0, "table": "results\\tables\\central_claim_scorecard.csv"}

## Claim Margin Scorecard
- Claim 20: **SUPPORTED** - Conservative claim-margin scorecard gives interval lower bounds for learned JEPA failure and repair effects. Evidence: {"figure": "results\\figures\\fig21_claim_margin_scorecard.png", "learned_jepa_calibrated_repair_lower": 1.3326902673506291, "learned_jepa_robust_hallucination_margin": true, "learned_jepa_value_repair_lower": 1.7305588574562623, "num_families": 6, "num_robust_calibrated_or_mode_repair": 5, "num_robust_hallucination_margin": 3, "num_robust_real_drop": 4, "num_robust_score_gain": 6, "num_robust_value_or_mode_repair": 6, "table": "results\\tables\\claim_margin_scorecard.csv", "visual_jepa_robust_hallucination_margin": true}

## Artifact Integrity
- Claim 21: **SUPPORTED** - Generated artifact-integrity report checks file presence, schemas, central effect sizes, exact-law agreement, intervals, deployment gates, selected-tail diagnostics, rank preservation, inference scaling, over-selection, the central claim bundle, conservative claim margins, and JEPA validity metadata. Evidence: {"figure": "results\\figures\\fig14_artifact_integrity.png", "num_checks": 120, "num_fail": 0, "overall_status": "PASS", "table": "results\\tables\\artifact_integrity_checks.csv"}

## Not Wam Clone
- Claim 22: **SUPPORTED** - Repository centers latent encoders, learned JEPA-style prediction, rank distortion, repair, and explicit not-WAM-clone checks. Evidence: {"artifact_integrity_exists": true, "central_claim_scorecard_exists": true, "claim_margin_scorecard_exists": true, "deployment_gate_scorecard_exists": true, "differentiation_doc_exists": true, "exact_law_scorecard_exists": true, "forbidden_hits": [], "inference_scaling_scorecard_exists": true, "interval_scorecard_exists": true, "jepa_checklist_exists": true, "latent_score_not_real_utility_only": true, "latent_scorer_comparison_artifact_exists": true, "learned_encoder_and_predictor_exist": true, "learned_jepa_artifact_exists": true, "observability_ablation_exists": true, "overselection_scorecard_exists": true, "paper_scorecard_exists": true, "rank_preservation_scorecard_exists": true, "repair_artifact_exists": true, "tail_false_positive_scorecard_exists": true, "tail_rank_artifact_exists": true, "target_future_embedding_exists": true, "visual_jepa_artifact_exists": true}

## Optional Benchmark Claims
- Boundary: **UNSUPPORTED** - Gymnasium, Fetch, Meta-World, or robotics benchmark validation. Evidence: No guarded benchmark artifact is implemented in v1/v2 core.

## Unsupported Future Robotics Claims
- Boundary: **UNSUPPORTED** - Real-robot validation or solved robot planning. Evidence: README, limitations, final audit, and claim guards keep this as a non-claim.

## Forbidden Overclaim Checks
- Boundary: **SUPPORTED** - Forbidden overclaim phrases are absent from audited narrative surfaces. Evidence: {"forbidden_hits": []}
