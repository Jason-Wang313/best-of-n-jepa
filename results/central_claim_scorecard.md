# Central Claim Scorecard

This generated scorecard compresses the paper's central sentence into auditable components.

## Claim Sentence

> JEPA-style latent planners can chase representation shadows: as the candidate budget N grows, the top-scored latent future can become worse or no better in real utility, while risk-sensitive selected-tail calibration and value-shaped scoring can repair the selected tail in the controlled toy settings audited here.

## Summary

- Central claim supported: `True`
- Components supported: `9` / `9`
- Components partial: `0`
- Components unsupported: `0`
- Learned raw score gain: `2.8207`
- Learned raw real change: `-0.8268`
- Learned value-shaped repair at high N: `1.8263`

## Components

| Component | Status | Evidence |
|---|---:|---|
| learned_jepa_validity | SUPPORTED | {"latent_space_prediction_and_scoring": true, "learned_action_conditioned_predictor": true, "learned_latent_encoder": true, "predictive_target_embedding": true, "raw_reconstruction_main_objective": false} |
| learned_jepa_tail_hallucination | SUPPORTED | {"N_max": 64, "N_min": 1, "exact_vs_mc_real_mae": 0.0028828111703194, "high_n_regret": 1.826368264327892, "raw_real_change": -0.82680547178998, "raw_score_gain": 2.8207357711029672, "tail_rank_correlation": -0.1529704285784106} |
| learned_jepa_selected_tail_repair | SUPPORTED | {"calibrated_minus_raw_high_n": 1.4633516932297728, "safe_tail_calibrated_minus_raw_high_n": 1.8205317045436007, "tail_calibrated_minus_raw_high_n": 1.507598399854418, "value_minus_raw_high_n": 1.8263475898615233} |
| visual_jepa_replication | SUPPORTED | {"calibrated_minus_raw_high_n": 1.3878450788544323, "high_n_regret": 1.73462745732577, "raw_real_change": -0.7377067472583555, "raw_score_gain": 2.12549295564338, "safe_tail_calibrated_minus_raw_high_n": 1.7173848566835943, "tail_rank_correlation": -0.0935080788668232, "value_minus_raw_high_n": 1.7345970268742263} |
| cross_family_failure_breadth | SUPPORTED | {"num_families": 5, "num_large_high_n_regret": 5, "num_score_up_utility_down": 3, "num_weak_or_negative_tail_rank": 5} |
| selected_tail_rank_distortion | SUPPORTED | {"num_raw_bottom_quartile_enriched": 4, "num_raw_rank_preservation_violations": 6, "num_value_or_mode_tail_repairs": 6} |
| inference_pressure_and_overselection | SUPPORTED | {"num_raw_any_negative_real_marginal": 6, "num_raw_real_peak_before_high_n": 6, "num_raw_score_improves_all_steps": 6, "num_raw_score_keeps_improving_after_peak": 6} |
| repair_and_deployment_gates | SUPPORTED | {"mean_value_minus_raw_high_n_real": 1.2089471199667736, "num_calibrated_gate_improvements": 5, "num_raw_block_or_collect": 5, "num_safe_gate_improvements": 5, "num_value_gate_improvements": 5} |
| exact_law_and_interval_checks | SUPPORTED | {"max_exact_vs_mc_real_mae": 0.0121658967191526, "max_exact_vs_mc_score_mae": 0.0231669561580086, "num_interval_large_regret": 5, "num_interval_value_repair": 6} |

Boundary: this is a scorecard over CPU toy artifacts. It does not upgrade the evidence to robotics or benchmark validation.
