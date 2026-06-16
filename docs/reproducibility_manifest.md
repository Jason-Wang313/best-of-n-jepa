# Reproducibility Manifest

This repository is designed for CPU-first regeneration. The canonical run is serial and deterministic for the configured seeds.

## Required Commands

| Command | Purpose | Latest recorded status |
|---|---|---|
| `bash scripts/run_smoke.sh` | Small profile covering tests, all core experiment families, scorecards, and claim audit. | PASS in `docs/final_audit.md` |
| `python scripts/run_all_profile.py` | Canonical artifact regeneration under `results/`. | Full canonical generation PASS in `docs/final_audit.md`; final acceptance meta-gate verified standalone |
| `bash scripts/run_all.sh` | Convenience wrapper for pytest plus the canonical profile. | Covered by direct pytest and profile checks in `docs/final_audit.md` |
| `python experiments/acceptance_criteria_scorecard.py` | Regenerate the paper-strengthening acceptance gate. | PASS in `docs/final_audit.md` |
| `python scripts/claim_audit.py --fail-on-error` | Regenerate `results/claims_status.md` and `results/claims_status.json`. | PASS in `docs/final_audit.md` |
| `python -m pytest -q` | Unit tests for theorem identities, diagnostics, and reproducibility. | PASS in `docs/final_audit.md` |
| `python scripts/build_paper.py --target iclr-submission` | Compile the anonymous ICLR manuscript, build the anonymous supplement zip, run submission-readiness checks, and export the two submission artifacts to Downloads. | PASS in local submission-readiness check |
| `python scripts/build_paper.py --check-only` | Run the ICLR PDF and supplement checks without exporting to Downloads. | PASS in local submission-readiness check |
| `python experiments/v4_cached_evidence.py` | Regenerate v4 cached evidence, protocol-freeze gates, benchmark bridge, rubric map, and 60-round attack ledger. | PASS in v4 finalization |
| `python scripts/build_v4_paper.py` | Compile the repository-final v4 PDF, copy it to `paper/final/` and the Desktop, and write the final manifest. | PASS in v4 finalization |
| `python scripts/run_v4_claim_audit.py` | Verify v4 page count, PDF markers, source-map row, stale Desktop copies, hashes, protocol/rubric/benchmark gates, and claim hygiene. | PASS in v4 finalization |

## Artifact Contract

Every core experiment writes:

- a JSON summary in `results/`;
- seed-level or role-level CSV tables in `results/tables/`;
- aggregate CSV tables with confidence intervals where relevant;
- regenerated figures in `results/figures/`.

Smoke artifacts use the same layout under `results/smoke/`.

## Canonical Experiment Families

| Family | Script | Main summary | Main aggregate table |
|---|---|---|---|
| Controlled latent bottleneck distortion | `experiments/latent_distortion.py` | `results/latent_distortion_summary.json` | `results/tables/latent_distortion_aggregate.csv` |
| Learned JEPA-style latent planning | `experiments/learned_jepa.py` | `results/learned_jepa_summary.json` | `results/tables/learned_jepa_aggregate.csv` |
| Visual JEPA-style latent planning | `experiments/visual_jepa.py` | `results/visual_jepa_summary.json` | `results/tables/visual_jepa_aggregate.csv` |
| Nonlinear visual JEPA-style latent planning | `experiments/visual_nonlinear_jepa.py` | `results/visual_nonlinear_jepa_summary.json` | `results/tables/visual_nonlinear_jepa_aggregate.csv` |
| Guarded Gymnasium classic control | `experiments/gymnasium_latent_benchmark.py` | `results/gymnasium_latent_benchmark_summary.json` | `results/tables/gymnasium_latent_benchmark_aggregate.csv` |
| Multimodal latent futures | `experiments/multimodal_latent.py` | `results/multimodal_latent_summary.json` | `results/tables/multimodal_latent_aggregate.csv` |
| Hidden-mode observability ablation | `experiments/observability_ablation.py` | `results/observability_ablation_summary.json` | `results/tables/observability_ablation_aggregate.csv` |
| Representation-space planning comparison | `experiments/representation_comparison.py` | `results/representation_comparison_summary.json` | `results/tables/representation_comparison_aggregate.csv` |
| Repair and deployment summary | `experiments/repair_deployment_summary.py` | `results/repair_deployment_summary.json` | `results/tables/repair_deployment_summary.csv` |

## Generated Scorecards

| Scorecard | Script | Figure |
|---|---|---|
| Cross-family effect sizes | `experiments/paper_scorecard.py` | `results/figures/fig10_paper_scorecard.png` |
| Exact-law agreement | `experiments/exact_law_scorecard.py` | `results/figures/fig11_exact_law_scorecard.png` |
| Confidence-interval robustness | `experiments/interval_scorecard.py` | `results/figures/fig12_interval_scorecard.png` |
| Deployment gates | `experiments/deployment_gate_scorecard.py` | `results/figures/fig13_deployment_gate_scorecard.png` |
| Selected-tail false positives | `experiments/tail_false_positive_scorecard.py` | `results/figures/fig16_tail_false_positive_scorecard.png` |
| Rank preservation | `experiments/rank_preservation_scorecard.py` | `results/figures/fig17_rank_preservation_scorecard.png` |
| Inference scaling marginal value | `experiments/inference_scaling_scorecard.py` | `results/figures/fig18_inference_scaling_scorecard.png` |
| Over-selection after real peak | `experiments/overselection_scorecard.py` | `results/figures/fig19_overselection_scorecard.png` |
| Central claim evidence bundle | `experiments/central_claim_scorecard.py` | `results/figures/fig20_central_claim_scorecard.png` |
| Conservative claim margins | `experiments/claim_margin_scorecard.py` | `results/figures/fig21_claim_margin_scorecard.png` |
| Fix effectiveness | `experiments/fix_effectiveness_scorecard.py` | `results/figures/fig22_fix_effectiveness_scorecard.png` |
| Oracle gap closure | `experiments/oracle_gap_closure_scorecard.py` | `results/figures/fig23_oracle_gap_closure_scorecard.png` |
| Repair ablations and pilot budgets | `experiments/repair_ablation_scorecard.py` | `results/figures/fig24_repair_ablation_scorecard.png` |
| Nonlinear visual JEPA gate | `experiments/nonlinear_visual_scorecard.py` | `results/figures/fig31_nonlinear_visual_scorecard.png` |
| Gymnasium classic-control gate | `experiments/gymnasium_benchmark_scorecard.py` | `results/figures/fig30_gymnasium_benchmark_scorecard.png` |
| Safe no-value realism | `experiments/safe_realism_scorecard.py` | `results/figures/fig32_safe_realism_scorecard.png` |
| Pilot-budget robustness | `experiments/pilot_robustness_scorecard.py` | `results/figures/fig33_pilot_robustness_scorecard.png` |
| Paper-strengthening acceptance criteria | `experiments/acceptance_criteria_scorecard.py` | `results/figures/fig34_acceptance_criteria_scorecard.png` |
| Artifact integrity | `experiments/artifact_integrity.py` | `results/figures/fig14_artifact_integrity.png` |
| V4 cached evidence matrix | `experiments/v4_cached_evidence.py` | `results/figures/fig35_v4_jepa_evidence_matrix.png` |
| V4 benchmark protocol bridge | `experiments/v4_cached_evidence.py` | `results/figures/fig41_v4_benchmark_protocol_bridge.png` |
| V4 protocol-freeze matrix | `experiments/v4_cached_evidence.py` | `results/figures/fig42_v4_protocol_freeze_matrix.png` |
| V4 reviewer attack coverage | `experiments/v4_cached_evidence.py` | `results/figures/fig43_v4_reviewer_attack_coverage.png` |
| V4 ICLR-style rubric map | `experiments/v4_cached_evidence.py` | `results/figures/fig44_v4_iclr_style_rubric_map.png` |

## Determinism Notes

- Scripts accept explicit `--seeds` arguments.
- The smoke profile uses fewer states, candidates, and Monte Carlo trials.
- The full profile uses the canonical CPU-scale defaults in `scripts/run_all.sh`.
- Exact finite-pool expectations are deterministic from the generated score/utility pools.
- Monte Carlo columns are seeded checks of the exact law and are reported with errors/intervals rather than used for monotonic selected-score claims.
- Paper build intermediates are written under `build/paper/`, and the anonymous supplement is written under `build/supplement/`; both directories are ignored. The exported submission artifacts are exactly `jepa-representation-shadows-iclr-submission.pdf` and `jepa-representation-shadows-anonymous-supplement.zip` in the user's Downloads directory.

## Environment Boundary

The full paper profile uses the optional `benchmark` extra, `gymnasium[classic-control]>=1.2`, for guarded classic-control validation. This is not a robotics dependency. Fetch, Meta-World, and real-robot adapters remain absent and unsupported.
