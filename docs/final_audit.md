# Final Audit

Project: "Representation Shadows in JEPA-Style Latent Planning: When More Latent Imagination Hurts"

Date: 2026-06-09

## 2026-06-19 Final Verification Update

The repository-final v4 package was rechecked from a clean `main` checkout for the Desktop-paper hardening ledger. The final PDF remains `paper/final/latent-best-of-n-jepa-v4.pdf`, the visible Desktop artifact remains `C:\Users\wangz\OneDrive\Desktop\latent-best-of-n-jepa-v4.pdf`, and the matching GitHub remote is `Jason-Wang313/latent-best-of-n-jepa`.

Fresh verification gates:

- `python -m compileall src experiments scripts tests -q`: PASS.
- `python -m pytest -q`: PASS, 30 tests.
- `python scripts/build_v4_paper.py`: PASS, repository and Desktop PDFs rebuilt at 28 pages.
- `python scripts/run_v4_claim_audit.py`: PASS, source-map row, manifest, PDF hash, page count, stale Desktop versions, v4 claims, protocol gates, and overclaim guards checked.
- Final LaTeX log blocker scan: PASS; no undefined citations, undefined references, rerun warnings, overfull boxes, or fatal LaTeX errors.
- Boxed-link rebuild from frozen artifacts: PASS; repository and Desktop PDFs match.
- PDF annotation link audit: PASS; 36 annotations with 33 green citation boxes and 3 red internal-reference boxes, all using 1pt visible borders.
- PDF visual QA: selected high-risk pages 1, 2, 5, 10, 11, 15, 17, and 28 rendered at moderate DPI and inspected after the final rebuild.

Current final package expectation: the manifest records the source folder, GitHub remote, final repository PDF, Desktop PDF, page count, SHA-256, and verification date. Current final PDF SHA-256: `a381fa93a4803fb02431a0377572f9a5d69aca9a21280b63758414a873dd33e6`. The source-map ledger row is appended only after the matching GitHub commit is pushed and verified on `origin/main`.

## 2026-06-16 V4 Finalization Update

The repository-final v4 paper is `paper/final/latent-best-of-n-jepa-v4.pdf` and the matching Desktop artifact is `C:\Users\wangz\OneDrive\Desktop\latent-best-of-n-jepa-v4.pdf`.

V4 adds a cached finalization layer on top of the canonical artifacts:

- `experiments/v4_cached_evidence.py`;
- `scripts/build_v4_paper.py`;
- `scripts/run_v4_claim_audit.py`;
- `results/v4_cached_evidence_summary.json`;
- `results/tables/v4_benchmark_protocol_bridge.csv`;
- `results/tables/v4_protocol_freeze_gates.csv`;
- `results/tables/v4_iclr_style_rubric_map.csv`;
- `results/tables/v4_reviewer_attack_ledger.csv`;
- Figures 35-38 and 40-44 as v4-named evidence, benchmark, protocol, attack, source-firewall, and rubric figures.

Final v4 gates:

- `python -m compileall src experiments scripts tests -q`: PASS.
- `python -m pytest -q`: PASS, 30 tests.
- `python experiments/acceptance_criteria_scorecard.py`: PASS.
- `python experiments/artifact_integrity.py`: PASS.
- `python scripts/claim_audit.py --fail-on-error`: PASS.
- `python scripts/build_v4_paper.py`: PASS, 28 pages.
- `python scripts/run_v4_claim_audit.py`: PASS, 28/28 checks.

Final v4 PDF SHA-256 after the 2026-06-19 layout/provenance rebuild: `a381fa93a4803fb02431a0377572f9a5d69aca9a21280b63758414a873dd33e6`.

The Desktop source map now points to `latent-best-of-n-jepa-v4.pdf`. The v4 final audit verifies the source-map row, stale v2/v3 Desktop copies are absent, the repo and Desktop PDFs have matching hashes, all 60 reviewer attacks pass, all 12 protocol-freeze gates pass, all 7 ICLR-style rubric axes pass, both Gymnasium benchmark gates pass, and unsupported robotics/Fetch/Meta-World/broad-benchmark/universal-repair claims remain non-claims.

## 2026-06-09 Strengthening Update

The artifact set has been extended beyond the earlier v1/v2 audit with:

- `experiments/visual_nonlinear_jepa.py` and `experiments/nonlinear_visual_scorecard.py`;
- `experiments/gymnasium_latent_benchmark.py` and `experiments/gymnasium_benchmark_scorecard.py`;
- `experiments/safe_realism_scorecard.py`;
- `experiments/pilot_robustness_scorecard.py`;
- no-value safe scorer variants in learned and visual JEPA artifacts;
- visual pilot-budget tables;
- optional `benchmark = ["gymnasium[classic-control]>=1.2"]`.

The new benchmark claim is narrow: Gymnasium classic-control only. Fetch, Meta-World, robotics, real-robot validation, universal repair, and universal JEPA training remain explicit non-claims.

## Command Results

| Command | Result | Runtime | Notes |
|---|---:|---:|---|
| `python -m compileall src experiments scripts tests -q` | PASS | 19.3 s final checked run | Python sources compile after the nonlinear visual, Gymnasium benchmark, safe-realism, pilot-robustness, and audit changes. |
| `python -m pytest -q` | PASS | 96.9 s final checked run | Plain pytest passes directly from the repo root: 30 tests passed. |
| `bash scripts/run_smoke.sh` | PASS | 521.8 s final checked smoke run | Smoke artifacts written under `results/smoke/`; the profile includes reduced nonlinear visual JEPA, optional Gymnasium probing, new scorecards, artifact integrity, and pytest. |
| `python scripts/run_all_profile.py` | PASS | 2248.3 s latest full canonical generation profile | Canonical artifacts regenerated under `results/`; Gymnasium classic-control and nonlinear visual artifacts were included; artifact integrity and strict claim audit passed. The later acceptance meta-gate wiring was verified by standalone acceptance, integrity, and claim-audit runs rather than another full profile rerun. |
| `python experiments/acceptance_criteria_scorecard.py` | PASS | 29.3 s final checked standalone run | Paper-strengthening acceptance criteria report 15 checks, 15 passes, and 0 failures. |
| `python experiments/artifact_integrity.py` | PASS | 34.1 s final checked standalone run | Artifact integrity reports 173 checks, 173 passes, and 0 failures, including the optional acceptance scorecard artifacts. |
| `python scripts/claim_audit.py --fail-on-error` | PASS | 10.9 s final checked standalone run | Strict claim audit reports 28 supported promotable claims, 0 partial, 0 unsupported, and forbidden overclaim hits `[]`. |
| `python scripts/build_paper.py` | PASS | 114.5 s final checked run | LaTeX compiled with resolved citations/references, embedded the selected paper figures, wrote build intermediates under `build/paper/`, and exported the anonymous submission PDF to `C:\Users\wangz\Downloads`. |

The `bash scripts/run_all.sh` wrapper is pytest plus `scripts/run_all_profile.py`. For the final canonical verification, the two underlying steps were run directly and passed; a later duplicate wrapper run was intentionally stopped after pytest to avoid repeating the already-passed 37.5-minute profile.

Additional finalization guard: after adding the risk-sensitive safe scorer, selected-tail false-positive diagnostics, rank-preservation diagnostics, inference-scaling diagnostics, over-selection diagnostics, artifact-integrity checks, paper-facing docs, and the scorecard figures, strict claim audit passed with all expected scorecard artifacts present and `forbidden_hits=[]`.

Post-strengthening verification: after adding nonlinear visual JEPA, guarded Gymnasium classic-control, no-value safe scorers, visual pilot-budget rows, and the safe-realism/pilot-robustness/nonlinear/benchmark scorecards, the canonical profile and standalone gates passed. The strict claim audit now reports `visual_nonlinear_jepa_artifact_exists=True`, `gymnasium_classic_control_scorecard_exists=True`, `safe_realism_scorecard_exists=True`, `pilot_robustness_scorecard_exists=True`, 28 supported promotable claims, 0 partial promotable claims, 0 unsupported promotable claims, and `forbidden_hits=[]`.

Post-acceptance-gate verification: `experiments/acceptance_criteria_scorecard.py` now directly audits the paper-strengthening acceptance criteria against canonical artifacts. It reports 15 criteria, 15 passes, 0 failures, and is included in the final artifact-integrity and claim-audit ledgers.

Post-safe-repair verification: the repository now includes `experiments/fix_effectiveness_scorecard.py`, `experiments/oracle_gap_closure_scorecard.py`, `experiments/repair_ablation_scorecard.py`, Figures 22-24, and strict claim-audit gates for the full safe scorer. The canonical full safe scorer closes `99.68%` of the learned JEPA high-N oracle gap and `99.01%` of the visual JEPA high-N oracle gap; conservative lower-bound closures are `94.45%` and `92.64%`. The no-value safe scorer also improves raw high-N utility in learned and visual artifacts without using eval utilities or the value-shaped feature channel.

## Artifact Inventory

Key JSON artifacts:

- `results/claims_status.json`
- `results/latent_distortion_summary.json`
- `results/learned_jepa_summary.json`
- `results/visual_jepa_summary.json`
- `results/visual_nonlinear_jepa_summary.json`
- `results/gymnasium_latent_benchmark_summary.json`
- `results/multimodal_latent_summary.json`
- `results/observability_ablation_summary.json`
- `results/representation_comparison_summary.json`
- `results/repair_deployment_summary.json`
- `results/paper_scorecard_summary.json`
- `results/exact_law_scorecard_summary.json`
- `results/interval_scorecard_summary.json`
- `results/deployment_gate_scorecard_summary.json`
- `results/tail_false_positive_scorecard_summary.json`
- `results/rank_preservation_scorecard_summary.json`
- `results/inference_scaling_scorecard_summary.json`
- `results/overselection_scorecard_summary.json`
- `results/central_claim_scorecard_summary.json`
- `results/claim_margin_scorecard_summary.json`
- `results/fix_effectiveness_scorecard_summary.json`
- `results/oracle_gap_closure_scorecard_summary.json`
- `results/repair_ablation_scorecard_summary.json`
- `results/nonlinear_visual_scorecard_summary.json`
- `results/gymnasium_benchmark_scorecard_summary.json`
- `results/safe_realism_scorecard_summary.json`
- `results/pilot_robustness_scorecard_summary.json`
- `results/acceptance_criteria_scorecard_summary.json`
- `results/artifact_integrity_summary.json`

Key CSV artifacts:

- `results/tables/latent_distortion_curves.csv`
- `results/tables/latent_distortion_aggregate.csv`
- `results/tables/learned_jepa_curves.csv`
- `results/tables/learned_jepa_aggregate.csv`
- `results/tables/learned_jepa_training.csv`
- `results/tables/learned_jepa_calibration_budget.csv`
- `results/tables/learned_jepa_calibration_budget_aggregate.csv`
- `results/tables/visual_jepa_curves.csv`
- `results/tables/visual_jepa_aggregate.csv`
- `results/tables/visual_jepa_training.csv`
- `results/tables/visual_jepa_calibration_budget.csv`
- `results/tables/visual_jepa_calibration_budget_aggregate.csv`
- `results/tables/visual_nonlinear_jepa_curves.csv`
- `results/tables/visual_nonlinear_jepa_aggregate.csv`
- `results/tables/visual_nonlinear_jepa_training.csv`
- `results/tables/gymnasium_latent_benchmark_curves.csv`
- `results/tables/gymnasium_latent_benchmark_aggregate.csv`
- `results/tables/multimodal_latent_curves.csv`
- `results/tables/multimodal_latent_aggregate.csv`
- `results/tables/observability_ablation_curves.csv`
- `results/tables/observability_ablation_aggregate.csv`
- `results/tables/representation_comparison_curves.csv`
- `results/tables/representation_comparison_aggregate.csv`
- `results/tables/repair_deployment_summary.csv`
- `results/tables/paper_scorecard.csv`
- `results/tables/exact_law_scorecard.csv`
- `results/tables/interval_scorecard.csv`
- `results/tables/deployment_gate_scorecard.csv`
- `results/tables/deployment_gate_scorecard_roles.csv`
- `results/tables/tail_false_positive_scorecard.csv`
- `results/tables/rank_preservation_scorecard.csv`
- `results/tables/inference_scaling_scorecard.csv`
- `results/tables/overselection_scorecard.csv`
- `results/tables/central_claim_scorecard.csv`
- `results/tables/claim_margin_scorecard.csv`
- `results/tables/fix_effectiveness_scorecard.csv`
- `results/tables/oracle_gap_closure_scorecard.csv`
- `results/tables/repair_ablation_scorecard.csv`
- `results/tables/nonlinear_visual_scorecard.csv`
- `results/tables/gymnasium_benchmark_scorecard.csv`
- `results/tables/safe_realism_scorecard.csv`
- `results/tables/pilot_robustness_scorecard.csv`
- `results/tables/acceptance_criteria_scorecard.csv`
- `results/tables/artifact_integrity_checks.csv`

Key Markdown reports:

- `results/paper_scorecard.md`
- `results/exact_law_scorecard.md`
- `results/interval_scorecard.md`
- `results/deployment_gate_scorecard.md`
- `results/tail_false_positive_scorecard.md`
- `results/rank_preservation_scorecard.md`
- `results/inference_scaling_scorecard.md`
- `results/overselection_scorecard.md`
- `results/central_claim_scorecard.md`
- `results/claim_margin_scorecard.md`
- `results/fix_effectiveness_scorecard.md`
- `results/oracle_gap_closure_scorecard.md`
- `results/repair_ablation_scorecard.md`
- `results/nonlinear_visual_scorecard.md`
- `results/gymnasium_benchmark_scorecard.md`
- `results/safe_realism_scorecard.md`
- `results/pilot_robustness_scorecard.md`
- `results/acceptance_criteria_scorecard.md`
- `results/artifact_integrity_report.md`

Paper-critical figures:

- `results/figures/fig1_learned_jepa_tail_hallucination.png`
- `results/figures/fig2_learned_jepa_repair_comparison.png`
- `results/figures/fig3_learned_jepa_tail_diagnostics.png`
- `results/figures/fig4_learned_jepa_exact_law_validation.png`
- `results/figures/fig5_repair_deployment_summary.png`
- `results/figures/fig6_learned_jepa_pilot_budget.png`
- `results/figures/fig7_visual_jepa_tail_hallucination.png`
- `results/figures/fig8_visual_jepa_repair_comparison.png`
- `results/figures/fig9_visual_jepa_tail_diagnostics.png`
- `results/figures/fig10_paper_scorecard.png`
- `results/figures/fig11_exact_law_scorecard.png`
- `results/figures/fig12_interval_scorecard.png`
- `results/figures/fig13_deployment_gate_scorecard.png`
- `results/figures/fig14_artifact_integrity.png`
- `results/figures/fig15_observability_ablation.png`
- `results/figures/fig16_tail_false_positive_scorecard.png`
- `results/figures/fig17_rank_preservation_scorecard.png`
- `results/figures/fig18_inference_scaling_scorecard.png`
- `results/figures/fig19_overselection_scorecard.png`
- `results/figures/fig20_central_claim_scorecard.png`
- `results/figures/fig21_claim_margin_scorecard.png`
- `results/figures/fig22_fix_effectiveness_scorecard.png`
- `results/figures/fig23_oracle_gap_closure_scorecard.png`
- `results/figures/fig24_repair_ablation_scorecard.png`
- `results/figures/fig25_visual_jepa_pilot_budget.png`
- `results/figures/fig26_visual_nonlinear_jepa_tail_hallucination.png`
- `results/figures/fig27_visual_nonlinear_jepa_repair_comparison.png`
- `results/figures/fig28_visual_nonlinear_jepa_tail_diagnostics.png`
- `results/figures/fig29_gymnasium_latent_benchmark.png`
- `results/figures/fig30_gymnasium_benchmark_scorecard.png`
- `results/figures/fig31_nonlinear_visual_scorecard.png`
- `results/figures/fig32_safe_realism_scorecard.png`
- `results/figures/fig33_pilot_robustness_scorecard.png`
- `results/figures/fig34_acceptance_criteria_scorecard.png`

Paper-support documents:

- `docs/claim_traceability_matrix.md`
- `docs/reproducibility_manifest.md`
- `paper/main.tex`
- `paper/references.bib`
- `paper/figure_captions.md`
- `scripts/build_paper.py`

Additional figures:

- `results/figures/latent_distortion_curves.png`
- `results/figures/learned_jepa_curves.png`
- `results/figures/visual_jepa_curves.png`
- `results/figures/multimodal_latent_curves.png`
- `results/figures/representation_comparison_curves.png`

## Strongest Hallucination Artifact

Artifact:

- `results/tables/learned_jepa_aggregate.csv`
- Figure: `results/figures/fig1_learned_jepa_tail_hallucination.png`
- Scorer: `learned_jepa_latent`
- Seeds: 1, 2, 3

This is the strongest artifact because it uses the learned JEPA-style path: learned encoder, action-conditioned latent predictor, target future embedding, and latent-distance planning score.

| N | Exact selected latent score | Exact selected real utility | Real utility CI over seeds | Latent-real tail gap | Tail rank correlation |
|---:|---:|---:|---:|---:|---:|
| 1 | -4.8537 | 0.1472 | [0.1454, 0.1490] | -0.7002 | -0.1530 |
| 2 | -3.7322 | -0.0765 | [-0.0856, -0.0675] | -0.7002 | -0.1530 |
| 4 | -2.9241 | -0.3515 | [-0.3720, -0.3310] | -0.7002 | -0.1530 |
| 8 | -2.4635 | -0.5231 | [-0.5566, -0.4895] | -0.7002 | -0.1530 |
| 16 | -2.2476 | -0.5992 | [-0.6466, -0.5518] | -0.7002 | -0.1530 |
| 32 | -2.1214 | -0.6459 | [-0.7105, -0.5812] | -0.7002 | -0.1530 |
| 64 | -2.0330 | -0.6796 | [-0.7615, -0.5977] | -0.7002 | -0.1530 |

Key audit numbers:

- Selected latent score gain from N=1 to N=64: 2.8207.
- Selected real utility change from N=1 to N=64: -0.8268.
- High-N regret at N=64: 1.8264.
- Exact-law prediction error mean absolute value: 0.0029.
- Deployment gate for raw learned latent scorer: `block_high_n`.

Interpretation: the raw learned latent score gets better as the candidate budget grows, but selected real utility gets worse. This supports the central toy-level claim that high-N latent selection can amplify latent-real rank distortion.

## Strongest Repair Artifact

Artifact:

- `results/repair_deployment_summary.json`
- `results/tables/repair_deployment_summary.csv`
- Figure: `results/figures/fig2_learned_jepa_repair_comparison.png`

Learned JEPA repair row at N=64:

| Scorer | Exact selected real utility | Real utility CI over seeds | Oracle gap | Tail rank correlation | Deployment gate |
|---|---:|---:|---:|---:|---|
| `learned_jepa_latent` | -0.6796 | [-0.7615, -0.5977] | 1.8264 | -0.1530 | `block_high_n` |
| `calibrated_learned_latent` | 0.7952 | [0.7574, 0.8330] | 0.3515 | -0.0540 | `collect_pilot_labels` |
| `tail_calibrated_learned_latent` | 0.8234 | [0.7350, 0.9118] | 0.3234 | -0.0613 | `collect_pilot_labels` |
| `safe_tail_calibrated_learned_latent` | 1.1409 | [1.1290, 1.1523] | 0.0058 | 0.8958 tail quantile | `allow_high_n` |
| `value_shaped_latent` | 1.1467 | [1.1328, 1.1606] | 0.0000 | 0.9950 | `allow_high_n` |
| `oracle_real_utility` | 1.1467 | [1.1329, 1.1606] | 0.0000 | 1.0000 | oracle baseline |

Repair margins at N=64:

- Calibrated minus raw learned latent: +1.4748 real utility.
- Tail-aware calibrated minus raw learned latent: +1.5030 real utility.
- Safe tail-calibrated minus raw learned latent: +1.8205 real utility.
- Safe tail-calibrated minus tail-aware calibrated: +0.3129 real utility.
- Learned JEPA safe oracle-gap closure: 0.9968.
- Learned JEPA conservative safe gap-closure lower bound: 0.9445.
- Tail-aware calibrated minus ordinary calibrated at canonical pilot budget: +0.0282 real utility.
- Value-shaped minus raw learned latent: +1.8263 real utility.
- Raw learned gate to value-shaped gate: `block_high_n` -> `allow_high_n`.

Interpretation: ordinary and tail-aware pilot calibration repair much of the raw learned high-N failure but remain far from the oracle. The full safe scorer nearly closes the toy oracle gap by combining pilot labels, tail-aware weighting, uncertainty, false-positive penalties, and a value-shaped feature channel. It should be presented as controlled selected-tail repair, not as a general solution.

Pilot-label budget artifact:

- `results/tables/learned_jepa_calibration_budget_aggregate.csv`
- Figure: `results/figures/fig6_learned_jepa_pilot_budget.png`

At N=64, the canonical learned budget grid is `{1,2,4,6,8,12}` pilot states. Ordinary calibration reaches `0.8731`, `0.8514`, `0.8414`, `0.7952`, `0.8086`, and `0.7837`; tail-aware calibration reaches `0.7946`, `0.7990`, `0.8124`, `0.8234`, `0.8185`, and `0.8280`. The useful claim is narrow: both calibration variants repair the raw high-N failure, and tail-aware weighting improves the 6-, 8-, and 12-state selected-tail results; it is not uniformly better at every tiny pilot budget.

## Visual JEPA Artifact

Artifacts:

- `results/tables/visual_jepa_aggregate.csv`
- `results/tables/visual_jepa_training.csv`
- `results/visual_jepa_summary.json`
- Figure: `results/figures/fig7_visual_jepa_tail_hallucination.png`
- Repair figure: `results/figures/fig8_visual_jepa_repair_comparison.png`

The visual experiment uses flattened `12 x 12 x 3` toy observations with agent, goal, and decoy channels. It learns an online encoder and action-conditioned predictor against a fixed target future embedding, without raw reconstruction.

At N=64:

| Scorer | Score gain N=1 to 64 | Real change N=1 to 64 | Exact selected real utility | Real utility CI over seeds | High-N regret | Tail rank correlation |
|---|---:|---:|---:|---:|---:|---:|
| `visual_jepa_latent` | 2.1255 | -0.7377 | -0.5804 | [-0.6644, -0.4964] | 1.7346 | -0.0935 |
| `calibrated_visual_jepa` | 0.8634 | 0.6539 | 0.8112 | [0.7472, 0.8752] | 0.3430 | -0.0078 |
| `tail_calibrated_visual_jepa` | 0.8916 | 0.6458 | 0.8031 | [0.7849, 0.8212] | 0.3511 | 0.0755 |
| `value_shaped_latent` | 1.1006 | 0.9969 | 1.1542 | [1.1450, 1.1633] | 0.0000 | 0.9955 |

Visual repair margins:

- Ordinary calibrated visual minus raw visual at N=64: +1.3916.
- Tail-calibrated visual minus raw visual at N=64: +1.3835.
- Safe tail-calibrated visual minus raw visual at N=64: +1.7174.
- Visual JEPA safe oracle-gap closure: 0.9901.
- Value-shaped minus raw visual at N=64: +1.7346.
- Raw visual gate to value-shaped gate: `block_high_n` -> `allow_high_n`.

Interpretation: this strengthens the learned-representation story because the failure appears in low-dimensional flattened visual observations and is repaired by both no-value and value-channel safe variants. Nonlinear visual evidence and external classic-control evidence are handled by separate guarded scorecards; none of this is robot evidence.

## Nonlinear Visual JEPA Artifact

Artifacts:

- `results/visual_nonlinear_jepa_summary.json`
- `results/tables/visual_nonlinear_jepa_aggregate.csv`
- `results/tables/visual_nonlinear_jepa_training.csv`
- `results/nonlinear_visual_scorecard_summary.json`
- Figure: `results/figures/fig31_nonlinear_visual_scorecard.png`

The nonlinear visual experiment uses the same toy visual observations but replaces the flattened-linear evidence with a one-hidden-layer learned NumPy MLP encoder, an action-conditioned predictor, and a fixed target embedding. It has no raw reconstruction objective.

Nonlinear visual guard summary:

- Seeds: 3.
- Validation loss decreased for all 3 seeds; max validation-loss ratio: 0.2471.
- Raw latent score gain from N=1 to N=64: 2.0382.
- Raw real-utility change from N=1 to N=64: -0.7471.
- Raw high-N regret: 1.7441.
- Raw tail-rank correlation: -0.1132.
- No-value safe repair over raw at N=64: +1.4199.
- Full safe repair over raw at N=64: +1.7323.
- Full safe oracle-gap closure: 0.9932.
- Nonlinear visual scorecard guard: PASS.

Interpretation: this closes the narrow "only a flattened linear visual representation" weakness for the current toy setting. It remains a small NumPy mechanism artifact, not a high-capacity visual world model or robotics benchmark.

## Safe-Scorer Realism

Artifacts:

- `results/safe_realism_scorecard_summary.json`
- `results/tables/safe_realism_scorecard.csv`
- Figure: `results/figures/fig32_safe_realism_scorecard.png`

The no-value safe scorer variants use pilot labels, tail weighting, uncertainty, and false-positive penalties, but do not use eval real utilities and do not use the value-shaped feature channel.

No-value safe realism summary at N=64:

| Family | Raw high-N real | No-value safe high-N real | No-value repair | Conservative lower repair |
|---|---:|---:|---:|---:|
| learned JEPA | -0.6796 | 0.8103 | +1.4900 | +1.3608 |
| visual JEPA | -0.5804 | 0.8032 | +1.3836 | +1.2337 |

Scorecard guard: PASS. The no-value safe scorer improves raw high-N utility in both learned and visual artifacts and removes the bottom-quartile selected-tail mass in both scorecard rows. The full value-channel safe scorer remains stronger, but the no-value result keeps the repair evidence from depending entirely on a value-shaped feature.

## Pilot Robustness

Artifacts:

- `results/pilot_robustness_scorecard_summary.json`
- `results/tables/pilot_robustness_scorecard.csv`
- `results/tables/learned_jepa_calibration_budget_aggregate.csv`
- `results/tables/visual_jepa_calibration_budget_aggregate.csv`
- Figure: `results/figures/fig33_pilot_robustness_scorecard.png`

Pilot robustness summary:

- Learned canonical pilot budgets present: `{1,2,4,6,8,12}`.
- Visual pilot budgets present: `{1,2,4,6,8,12}`.
- Rows cover ordinary calibration, tail calibration, no-value safe scoring, and value-channel safe scoring.
- Full safe value-channel scorer is positive over ordinary calibration in all 12 learned/visual budget rows.
- No-value safe scorer is positive over ordinary calibration in 6 of 12 rows and improves raw high-N utility in the canonical learned and visual artifacts.
- Pilot robustness guard: PASS.

Interpretation: the pilot-budget evidence is robust enough to support coverage and sensitivity claims. It should not be phrased as no-value safe scoring beating ordinary calibration at every budget.

## Gymnasium Classic-Control Benchmark

Artifacts:

- `results/gymnasium_latent_benchmark_summary.json`
- `results/tables/gymnasium_latent_benchmark_curves.csv`
- `results/tables/gymnasium_latent_benchmark_aggregate.csv`
- `results/gymnasium_benchmark_scorecard_summary.json`
- Figure: `results/figures/fig30_gymnasium_benchmark_scorecard.png`

The guarded benchmark uses `MountainCarContinuous-v0` and `Pendulum-v1` when `gymnasium[classic-control]` is installed. Candidate pools are deterministic sampled action sequences; real utility is actual environment rollout return for the candidate sequence; raw lossy proxy scorers intentionally omit key state/control information.

Benchmark guard summary:

| Environment | Raw high-N regret | Raw real change | No-value safe repair | Value-channel safe repair | Exact-law gate | Guard |
|---|---:|---:|---:|---:|---:|---:|
| MountainCarContinuous-v0 | 2.2636 | -0.6103 | +2.2622 | +2.2628 | PASS | PASS |
| Pendulum-v1 | 42.9529 | -10.6161 | +24.5371 | +11.0606 | PASS | PASS |

Interpretation: this supports a narrow external classic-control validation claim: lossy-proxy high-N risk and selected-tail repair appear under actual Gymnasium rollout returns in two classic-control environments. It does not support Fetch, Meta-World, robotics, real-robot, or broad benchmark generalization claims.

## Acceptance Criteria Scorecard

Artifacts:

- `results/acceptance_criteria_scorecard_summary.json`
- `results/tables/acceptance_criteria_scorecard.csv`
- `results/acceptance_criteria_scorecard.md`
- Figure: `results/figures/fig34_acceptance_criteria_scorecard.png`

This generated scorecard audits the strengthening-plan acceptance criteria directly against canonical artifacts.

Acceptance summary:

- Criteria audited: 15.
- Criteria passed: 15.
- Criteria failed: 0.
- Guard status: PASS.

The criteria cover strict claim-audit cleanliness, artifact-integrity cleanliness, learned and visual safe gap-closure thresholds, selected-tail bottom-quartile reduction, no-value safe repair, nonlinear visual JEPA validity, Gymnasium classic-control benchmark validity, pilot-budget coverage, JEPA checklist metadata, optional Gymnasium dependency guarding, and explicit non-robotics claim boundaries.

Interpretation: this is the highest-level generated gate for the current paper-strengthening plan. It is not new scientific evidence by itself; it verifies that the evidence bundle satisfies the plan's own acceptance thresholds.

## Cross-Family Scorecard

Artifacts:

- `results/paper_scorecard.md`
- `results/paper_scorecard_summary.json`
- `results/tables/paper_scorecard.csv`
- Figure: `results/figures/fig10_paper_scorecard.png`

The scorecard is generated from canonical CSV artifacts and is not a new experiment. It gives a compact view of effect sizes across controlled shortcut, learned JEPA, visual JEPA, multimodal, and representation-comparison families.

Scorecard summary:

- Families audited: 5.
- Score-up/utility-down families: 3.
- Large high-N regret families: 5.
- Weak or negative tail-rank families: 5.
- Calibrated repair families: 5.
- Value-shaped repair families: 5.

Interpretation: the strict score-up/utility-down claim is supported by the controlled shortcut, learned JEPA, and visual JEPA families. The broader high-N regret and selected-tail repair claim is supported across all five audited families.

## Hidden-Mode Observability Ablation

Artifacts:

- `results/observability_ablation_summary.json`
- `results/tables/observability_ablation_curves.csv`
- `results/tables/observability_ablation_aggregate.csv`
- Figure: `results/figures/fig15_observability_ablation.png`

Controlled ablation summary:

- Hidden-blind latent score gain from N=1 to N=64: 1.469776.
- Hidden-blind real-utility change from N=1 to N=64: -0.660995.
- Hidden-blind high-N regret: 1.660557.
- Mode-aware high-N regret: 0.000021.
- Mode-aware minus hidden-blind high-N real utility: 1.660537.
- Latent-tail real-gap improvement: 1.368398.

Interpretation: when the controlled latent score cannot use task-relevant hidden mode information, high-N selection amplifies latent false positives. As the score is allowed to use mode-relevant information, selected-tail real utility improves and high-N regret nearly vanishes. This is a controlled latent-planning ablation, not learned JEPA evidence.

## Exact-Law Validation Scorecard

Artifacts:

- `results/exact_law_scorecard.md`
- `results/exact_law_scorecard_summary.json`
- `results/tables/exact_law_scorecard.csv`
- Figure: `results/figures/fig11_exact_law_scorecard.png`

The exact-law scorecard is generated from aggregate CSV artifacts and checks Monte Carlo estimates against the exact finite-pool top-score law.

Exact-law summary:

- Families audited: 6.
- Aggregate rows audited: 392.
- Max exact-vs-MC real-utility MAE: 0.012166.
- Max exact-vs-MC selected-score MAE: 0.023167.
- Families below real-MAE threshold 0.03: 6.
- Families below selected-score-MAE threshold 0.03: 6.

Interpretation: the exact finite-pool law is numerically consistent with Monte Carlo checks across all audited curve families, including the observability ablation. Monotonic selected-score claims should still cite exact finite-pool curves, not Monte Carlo estimates.

## Interval Robustness Scorecard

Artifacts:

- `results/interval_scorecard.md`
- `results/interval_scorecard_summary.json`
- `results/tables/interval_scorecard.csv`
- Figure: `results/figures/fig12_interval_scorecard.png`

The interval scorecard is generated from aggregate confidence intervals and uses conservative interval arithmetic.

Interval summary:

- Families audited: 6.
- Interval-supported score-up/utility-down families: 4.
- Interval-supported large-regret families: 5.
- Interval-supported weak-tail-rank families: 5.
- Interval-supported calibrated-repair families: 6.
- Interval-supported value-repair families: 6.

Interpretation: controlled shortcut, learned JEPA, visual JEPA, and nonlinear visual JEPA retain positive score-gain lower bounds and negative real-change upper bounds. All six audited interval families retain positive safe-calibrated and value-shaped repair lower bounds.

## Deployment Gate Scorecard

Artifacts:

- `results/deployment_gate_scorecard.md`
- `results/deployment_gate_scorecard_summary.json`
- `results/tables/deployment_gate_scorecard.csv`
- `results/tables/deployment_gate_scorecard_roles.csv`
- Figure: `results/figures/fig13_deployment_gate_scorecard.png`

The deployment gate scorecard is generated from per-seed curve CSV artifacts. It summarizes raw, calibrated, and value-shaped high-N gates.

Deployment summary:

- Families audited: 5.
- Raw families blocked or sent to pilot labels: 5.
- Value-shaped families allowed or stopped early: 5.
- Safe-calibrated gate improvements: 5.
- Value-shaped gate improvements: 5.
- Mean safe-calibrated high-N real-utility improvement: 1.2011.
- Mean value-shaped high-N real-utility improvement: 1.2089.

Interpretation: the deployment policy does not silently allow risky high-N raw latent planning in these toy artifacts. The gate improves after repair, especially for value-shaped scoring. This is a diagnostic gate for controlled experiments, not deployment certification.

## Selected-Tail False-Positive Scorecard

Artifacts:

- `results/tail_false_positive_scorecard.md`
- `results/tail_false_positive_scorecard_summary.json`
- `results/tables/tail_false_positive_scorecard.csv`
- Figure: `results/figures/fig16_tail_false_positive_scorecard.png`

The selected-tail false-positive scorecard directly audits whether upper latent-score tails contain candidates with poor real utility.

Summary:

- Families audited: 6.
- Raw families with bottom-quartile enrichment above 1.0: 4.
- Raw families with mean tail real-utility quantile below 0.50: 4.
- Calibrated or mode-aware families reducing bottom-quartile tail rate: 4.
- Value-shaped or mode-aware families reducing bottom-quartile tail rate: 4.

Strongest raw selected-tail false-positive rows:

| Family | Raw bottom-quartile tail rate | Raw enrichment | Raw tail real-utility quantile | Repair reduction |
|---|---:|---:|---:|---:|
| controlled shortcut | 0.4675 | 1.8701 | 0.2494 | 0.4675 |
| learned JEPA | 0.5563 | 2.2251 | 0.2202 | 0.5563 |
| visual JEPA | 0.5312 | 2.1250 | 0.2281 | 0.5312 |
| observability ablation | 0.4524 | 1.8095 | 0.2557 | 0.4524 |

Interpretation: this is the most literal selected-tail evidence for latent false positives. In the strongest failure families, the high-score latent tail is enriched for bottom-quartile real utility; calibrated, value-shaped, or mode-aware repairs remove that bottom-quartile tail mass in the toy artifacts. Multimodal and representation-comparison families still support regret/repair claims, but they are not the strongest bottom-quartile false-positive examples by this particular metric.

## Rank-Preservation Scorecard

Artifacts:

- `results/rank_preservation_scorecard.md`
- `results/rank_preservation_scorecard_summary.json`
- `results/tables/rank_preservation_scorecard.csv`
- Figure: `results/figures/fig17_rank_preservation_scorecard.png`

The rank-preservation scorecard audits the high-N selected tail against the repository's toy proxy for the rank-preservation requirement.

Summary:

- Families audited: 6.
- Raw high-N rank-preservation violations: 6.
- Raw selected tails with low real-utility quality: 4.
- Calibrated or mode-aware tail repairs: 5.
- Value-shaped or mode-aware tail repairs: 6.
- Value-shaped or mode-aware selected tails passing the toy safety proxy: 6.

Strongest raw rank-preservation failures:

| Family | Raw tail rank | Raw tail gap | Raw tail quantile | Raw high-N regret |
|---|---:|---:|---:|---:|
| controlled shortcut | -0.0694 | -0.6129 | 0.2494 | 1.6606 |
| learned JEPA | -0.1530 | -0.7002 | 0.2202 | 1.8264 |
| visual JEPA | -0.0935 | -0.6884 | 0.2281 | 1.7346 |
| observability ablation | 0.1099 | -0.5995 | 0.2557 | 1.6606 |

Interpretation: this scorecard ties the empirical story directly to the theory's rank-preservation requirement. The raw high-N latent planners do not satisfy the toy selected-tail rank/quality proxy. Value-shaped or mode-aware scoring improves all six families, while calibrated or mode-aware scoring improves five of six; representation-comparison calibration remains a weaker repair by this stricter proxy.

## Inference-Scaling Scorecard

Artifacts:

- `results/inference_scaling_scorecard.md`
- `results/inference_scaling_scorecard_summary.json`
- `results/tables/inference_scaling_scorecard.csv`
- Figure: `results/figures/fig18_inference_scaling_scorecard.png`

The inference-scaling scorecard audits candidate-count marginal value and stop rules from the existing aggregate curves.

Summary:

- Families audited: 6.
- Raw families with positive latent-score gain: 6.
- Raw families where selected score improves at every doubling step: 6.
- Raw score-up/utility-down families: 4.
- Raw families with at least one negative real-utility marginal step: 6.
- Raw families whose stop rule triggers before high `N`: 6.
- Calibrated or mode-aware high-N repairs: 5.
- Value-shaped or mode-aware high-N repairs: 6.

Strongest inference-scaling failures:

| Family | Score gain | Real change | Negative marginal steps | Stop rule N | Raw regret |
|---|---:|---:|---:|---:|---:|
| controlled shortcut | 2.7388 | -0.6610 | 6 | 2.00 | 1.6606 |
| learned JEPA | 2.8207 | -0.8268 | 6 | 2.00 | 1.8264 |
| visual JEPA | 2.1255 | -0.7377 | 6 | 2.00 | 1.7346 |
| observability ablation | 1.4698 | -0.6610 | 6 | 2.00 | 1.6606 |

Interpretation: selected latent score is monotone under larger candidate pools, but real utility can lose marginal value quickly. This is the strongest compact audit for the title phrase "when more latent imagination hurts" because it shows score monotonicity, negative real marginal steps, and early stop-rule triggers in the same generated artifact.

## Over-Selection Scorecard

Artifacts:

- `results/overselection_scorecard.md`
- `results/overselection_scorecard_summary.json`
- `results/tables/overselection_scorecard.csv`
- Figure: `results/figures/fig19_overselection_scorecard.png`

The over-selection scorecard locates the candidate count where real utility peaks, then measures high-N real-utility loss and latent-score gain after that peak.

Summary:

- Families audited: 6.
- Raw families whose real-utility peak occurs before high `N`: 5.
- Raw families with over-selection loss above 0.03: 5.
- Raw families with severe over-selection loss above 0.50: 4.
- Raw families where score keeps improving after the real peak: 5.
- Raw families whose stop rule triggers before high `N`: 6.
- Value-shaped or mode-aware high-N repairs: 6.

Strongest over-selection failures:

| Family | Peak N | Peak real | High-N real | Loss | Score gain after peak |
|---|---:|---:|---:|---:|---:|
| controlled shortcut | 1 | 0.1472 | -0.5138 | 0.6610 | 2.7388 |
| learned JEPA | 1 | 0.1472 | -0.6796 | 0.8268 | 2.8207 |
| visual JEPA | 1 | 0.1573 | -0.5804 | 0.7377 | 2.1255 |
| observability ablation | 1 | 0.1472 | -0.5138 | 0.6610 | 1.4698 |

Interpretation: this scorecard makes the stopping target concrete. In the strongest families, the real task would stop at `N=1`, while latent score keeps improving all the way to `N=64`; high-N selection is therefore over-selecting the latent tail rather than improving real utility.

## Artifact Integrity

Artifacts:

- `results/artifact_integrity_report.md`
- `results/artifact_integrity_summary.json`
- `results/tables/artifact_integrity_checks.csv`
- Figure: `results/figures/fig14_artifact_integrity.png`

Integrity summary:

- Overall status: PASS.
- Checks passed: 173.
- Checks failed: 0.
- The audit covers required files, curve schemas, aggregate schemas, central effect-size thresholds, exact-law agreement, interval robustness, deployment gates, selected-tail false-positive checks, rank-preservation checks, inference-scaling checks, over-selection checks, central-claim bundle checks, conservative claim-margin checks, safe-repair gates, no-value safe realism, pilot-budget robustness, nonlinear visual JEPA validity, optional acceptance criteria, optional Gymnasium classic-control artifacts, observability-ablation thresholds, JEPA validity metadata, visual JEPA metadata, and paper-support documents.
- Boundary: this is an internal consistency check, not external robotics validation.

## Learned JEPA Validity Checklist

Source:

- `results/learned_jepa_summary.json`
- `experiments/learned_jepa.py`
- `results/tables/learned_jepa_calibration_budget_aggregate.csv`
- `results/visual_jepa_summary.json`

Checklist:

| Requirement | Status |
|---|---:|
| Learned encoder exists | yes |
| Target future embedding exists | yes |
| Action-conditioned latent predictor exists | yes |
| Joint-embedding predictive loss exists | yes |
| Latent score used for planning | yes |
| Raw reconstruction is not the main objective | yes |

The learned component is still small and toy-level, but it satisfies the repository's JEPA-style validity checklist.

## Not-WAM-Clone Checklist

Reused math:

- The exact finite tie-aware top-score selection law is support machinery for fixed score-utility candidate pools.

New scientific object:

- Learned latent representation `phi(o)`, target future embedding, action-conditioned latent predictor, latent distance/energy/compatibility score, and separately measured real utility.

New failure mode:

- Latent-real rank distortion and latent tail hallucination under high-N selection pressure.

New experiments:

- Controlled latent bottleneck distortion.
- Learned JEPA-style latent prediction with a shortcut/bottleneck data-generating process.
- Multimodal latent futures with collapsed or optimistic hidden-mode scoring.
- Hidden-mode observability ablation showing that selected-tail risk falls when task-relevant latent information is restored.
- Repair and deployment-gate summaries comparing raw latent, calibrated latent, value-shaped latent, random, explicit-state baseline, and oracle.

Forbidden clone patterns absent:

- No experiment is framed as WAM dynamics-mismatch amplification.
- No WAM-specific rollout/scorer names are used for the main baseline; the baseline is an explicit-state predictive scorer.
- The not-WAM-clone section in `results/claims_status.md` passes all checks.

## Claim Audit Status

Canonical claim audit result:

- Theorem claims: SUPPORTED.
- Controlled latent-planning toy claims: SUPPORTED.
- Learned JEPA-style toy claims: SUPPORTED.
- Visual JEPA-style toy claims: SUPPORTED.
- Multimodal latent-future claims: SUPPORTED.
- Controlled observability-ablation claims: SUPPORTED.
- Repair/calibration claims: SUPPORTED.
- Paper scorecard claims: SUPPORTED.
- Exact-law validation claims: SUPPORTED.
- Interval robustness claims: SUPPORTED.
- Deployment-gate claims: SUPPORTED.
- Selected-tail false-positive scorecard claims: SUPPORTED.
- Rank-preservation scorecard claims: SUPPORTED.
- Inference-scaling scorecard claims: SUPPORTED.
- Over-selection scorecard claims: SUPPORTED.
- Central-claim scorecard claims: SUPPORTED.
- Conservative claim-margin scorecard claims: SUPPORTED.
- Acceptance-criteria scorecard claims: SUPPORTED.
- Artifact-integrity claims: SUPPORTED.
- Not-WAM-clone checks: SUPPORTED.
- Gymnasium classic-control benchmark claim: guarded by `gymnasium_benchmark_scorecard`.
- Fetch, Meta-World, robotics, and real-robot claims: UNSUPPORTED boundary, kept as non-claims.
- Forbidden overclaim checks: SUPPORTED.

Primary status file:

- `results/claims_status.md`
- `results/claims_status.json`

## Paper-Readiness Judgment

Judgment: paper-worthy v1/v2 as a controlled mechanism repository, not yet a broad robotics validation paper.

What is strong:

- The thesis is now artifact-backed in the learned JEPA-style toy.
- Exact-law curves, Monte Carlo estimates, confidence intervals, exact-law error, tail diagnostics, regret, and deployment gates are all generated.
- Repair evidence is concrete and separated from oracle selection.
- Risk-sensitive safe scoring now has generated fix-effectiveness, oracle-gap closure, and ablation scorecards.
- The learned JEPA repair now includes ordinary calibration, tail-aware calibration, and pilot-label budget diagnostics.
- A second learned visual-observation JEPA-style toy reproduces the score-up, utility-down failure and repair pattern.
- A nonlinear learned visual JEPA-style toy with a one-hidden-layer encoder reproduces the score-up, utility-down failure and repair pattern.
- A guarded Gymnasium classic-control benchmark supports the narrow external-validation claim for MountainCarContinuous-v0 and Pendulum-v1.
- No-value safe scorers improve raw high-N utility in learned and visual artifacts without using eval utilities or a value-shaped feature channel.
- Learned and visual pilot-budget artifacts now cover ordinary, tail-aware, no-value safe, and value-channel safe scoring across the canonical `{1,2,4,6,8,12}` budget grid.
- A controlled hidden-mode observability ablation now links selected-tail failure to missing task-relevant representation information.
- A cross-family scorecard now summarizes effect sizes from the canonical artifacts.
- An exact-law validation scorecard now summarizes exact-vs-Monte-Carlo agreement across all core families.
- An interval robustness scorecard now checks conservative confidence-interval support for failure and repair directions.
- A deployment gate scorecard now summarizes high-N gate decisions and repair-induced gate changes.
- A selected-tail false-positive scorecard now measures bottom-quartile enrichment inside upper latent-score tails across the strongest failure families.
- A rank-preservation scorecard now audits high-N selected-tail rank/quality violations and repair deltas across six families.
- An inference-scaling scorecard now audits marginal real-utility value, score monotonicity, and stop-rule triggers as `N` grows.
- An over-selection scorecard now identifies real-utility peak `N`, high-N loss after that peak, and latent-score gain after the real peak.
- A central-claim scorecard now compresses the main paper sentence into nine auditable components, all supported in the canonical toy artifacts.
- A conservative claim-margin scorecard now reports lower-bound margins for score gains and repairs, and upper-bound margins for real-utility changes.
- A paper-strengthening acceptance-criteria scorecard now directly checks the plan gates against canonical artifacts.
- An artifact-integrity report now verifies the generated result bundle, schemas, thresholds, and JEPA validity metadata.
- The audit discipline is much stronger than a demo-first repo.

What still needs work before a serious submission:

- Benchmark validation is limited to guarded Gymnasium classic-control; it is not robotics, Meta-World, Fetch, or broad benchmark validation.
- The learned models are intentionally small and constructed.
- The visual observation models are still toy image models, not high-capacity visual world models.
- Calibration uses small pilot labels in a toy distribution, so the repair claim should remain scoped; tail-aware weighting is positive at the canonical budget but not uniformly better at every pilot budget.
- The strongest safe scorer uses pilot labels and a controlled value-shaped feature channel, so it should be framed as a mechanism result rather than a deployable repair; the no-value safe scorer is supportive but weaker.
- More ablations are needed to separate shortcut learning, bottlenecking, mode collapse, and finite-pool sampling effects.

## Top Remaining Weaknesses

1. Learned JEPA evidence is still a toy mechanism study.
2. The strongest failure distributions are still constructed, with Gymnasium classic-control acting as narrow external validation rather than broad benchmark discovery.
3. The visual encoders are small flattened-image toy encoders, including the nonlinear MLP; they are not convolutional or transformer encoders.
4. Gymnasium classic-control is implemented as a guarded optional benchmark; Fetch, Meta-World, and robotics adapters are not implemented.
5. The full safe scorer is still a toy pilot-label repair and uses a controlled value-shaped feature channel; the no-value variant helps but does not close the oracle gap.
6. Only three canonical seeds are used for the learned JEPA full artifacts.
7. Value-shaped scoring is strong but close to an oracle-style representation ablation.
8. Deployment gate thresholds are diagnostic and need external validation.
9. The multimodal setup is synthetic and should not be read as physical validation.
10. The canonical `run_all.sh` is now fully audited but long for quick iteration; smoke also rose after adding observability and generated scorecard audits.

## Exact Next Steps

1. Profile smoke/full stage times and cache repeated deterministic candidate pools without changing canonical artifacts.
2. Extend nonlinear visual evidence beyond the current one-hidden-layer toy if runtime remains acceptable.
3. Increase learned JEPA, visual JEPA, nonlinear visual, and Gymnasium seed counts or add a `--paper` profile for larger confidence intervals.
4. Stress-test the no-value safe scorer further and add rank-aware calibration variants.
5. Keep the Gymnasium adapter guarded and expand only if it does not destabilize core scripts.
6. Convert paper figures into manuscript-ready panels with captions tied to artifact paths.
7. Expand ablations for latent dimension, pilot-label budget, and N up to 128.
8. Keep robotics, Fetch, Meta-World, and broad benchmark claims unsupported until actual guarded artifacts exist.
