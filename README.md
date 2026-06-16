# Representation Shadows in JEPA-Style Latent Planning

When more latent imagination hurts.

This repository studies representation-space planning. A learned or controlled encoder maps observations to latent states, an action-conditioned latent predictor proposes future embeddings, and a latent score selects the best candidate from a test-time pool. The central question is when increasing `N` improves true task utility, and when it only improves latent compatibility.

## Thesis

For any fixed latent candidate generator and scorer, top-score selected real utility is exactly determined by the finite joint distribution of latent score `S` and real utility `R`. More candidates help only when the upper latent-score tail preserves real-utility ranking. If the latent tail contains false positives, high-N selection chases representation shadows.

The main supported v4 claim is:

> JEPA-style latent planners can chase representation shadows: as the candidate budget `N` grows, the top-scored latent future can become worse or no better in real utility, while risk-sensitive selected-tail calibration and value-shaped scoring can repair the selected tail in the controlled toy settings audited here.

## Difference From WAM

This project reuses the finite tie-aware top-score law only as a mathematical selection law. It does not study explicit imagined-vs-real rollout dynamics mismatch as the main object.

- WAM object: explicit imagined rollouts and imagined-vs-real dynamics mismatch.
- This project object: learned latent encoder `phi(o)`, target future embedding, action-conditioned latent predictor, latent score/energy/compatibility, and separately measured real utility.
- WAM failure mode: model-error amplification.
- This project failure mode: representation-space rank distortion and latent tail hallucination under top-score selection.

See `docs/differentiation_from_wam.md` and the `Not WAM Clone` section of `results/claims_status.md`.

## Quickstart

```bash
bash scripts/run_smoke.sh
```

For canonical artifacts:

```bash
bash scripts/run_all.sh
```

For claim audit only:

```bash
bash scripts/run_claim_audit.sh
```

For tests:

```bash
pytest
```

For the repository-final v4 Desktop PDF and audit:

```bash
python experiments/v4_cached_evidence.py
python scripts/build_v4_paper.py
python scripts/run_v4_claim_audit.py
```

For the anonymous ICLR-style submission package:

```bash
python scripts/build_paper.py --target iclr-submission
```

This writes `build/paper/jepa-representation-shadows-iclr-submission.pdf`, `build/supplement/jepa-representation-shadows-anonymous-supplement.zip`, and exports those two artifacts to Downloads. Use `--check-only` to run the submission-readiness checks without exporting.

## Key Results

The strongest learned JEPA-style artifact is `results/tables/learned_jepa_aggregate.csv`.

- Raw learned latent scorer: selected latent score improves from `-4.853692` at `N=1` to `-2.032957` at `N=64`, while selected real utility drops from `0.147187` to `-0.679619`.
- Tail rank correlation for the raw learned latent scorer is `-0.152970`; high-N regret is `1.826368`.
- Ordinary calibrated learned latent scoring improves high-N real utility to `0.795214`.
- Tail-aware calibrated learned latent scoring improves the selected tail over raw planning. A no-value safe scorer uses pilot labels, bootstrap uncertainty, and false-positive penalties without the value-shaped feature channel; the full safe scorer additionally uses the controlled value-shaped channel and nearly closes the learned toy oracle gap.
- Value-shaped latent scoring improves high-N real utility to `1.146729`, essentially matching oracle `1.146750` in this toy.
- The visual JEPA-style artifact uses 3-channel toy images. Its raw visual latent scorer improves selected score while reducing selected real utility; no-value and value-channel safe scorers repair the selected tail. A separate nonlinear visual JEPA artifact uses a one-hidden-layer NumPy encoder and is gated by `nonlinear_visual_scorecard`.
- The guarded Gymnasium benchmark uses `MountainCarContinuous-v0` and `Pendulum-v1` with actual environment rollout returns. The supported external claim is narrow: classic-control lossy-proxy high-N risk plus selected-tail repair, not robotics validation.
- The hidden-mode observability ablation is a controlled latent-planning toy: hidden-blind scoring improves latent score by `1.469776` while real utility drops by `-0.660995`; mode-aware scoring improves high-N real utility by `1.660537` and reduces high-N regret by `1.660537`.
- The cross-family scorecard audits five core families. Three show literal score-up/utility-down; all five show large high-N regret, weak or negative tail-rank correlation, and safe/value-shaped repair.
- The selected-tail false-positive scorecard audits six families. Four raw high-score tails are bottom-quartile enriched; the controlled shortcut, learned JEPA, visual JEPA, and observability-ablation raw tails have bottom-quartile rates `0.4675`, `0.5563`, `0.5312`, and `0.4524`, and their calibrated/value-shaped or mode-aware repairs reduce that rate to zero in the toy artifacts.
- The rank-preservation scorecard audits the high-N selected tail directly. All six raw latent planners violate the toy rank/quality proxy; four have low-quality selected tails, five calibrated or mode-aware scorers improve the selected tail, and all six value-shaped or mode-aware scorers pass the toy tail-safety proxy.
- The inference-scaling scorecard audits marginal value of additional candidates. All six raw latent scorers have positive score gain and positive selected-score marginal steps at every doubling, yet all six have at least one negative real-utility marginal step and all six stop rules trigger before `N=64`.
- The over-selection scorecard locates the real-utility peak before high `N`. Five of six raw families peak before `N=64`; five have over-selection loss above `0.03`, four have severe loss above `0.50`, and latent score keeps improving after the real peak in five families.
- The central-claim scorecard compresses the paper sentence into auditable components. The safe-repair scorecards separately require learned JEPA oracle-gap closure of at least `90%`, visual JEPA oracle-gap closure of at least `80%`, selected-tail bottom-quartile reduction in the strongest core failures, and positive conservative learned/visual repair lower bounds.
- The conservative claim-margin scorecard uses interval arithmetic on aggregate seed intervals. Learned JEPA has score-gain lower bound `2.1619`, real-change upper bound `-0.7431`, safe repair lower bound `1.7268`, and value-shaped repair lower bound `1.7306`.
- The exact-law scorecard audits 392 aggregate rows across six families. Worst exact-vs-Monte-Carlo real-utility MAE is `0.012166`; worst selected-score MAE is `0.023167`.
- The interval scorecard shows four score-up/utility-down families survive conservative confidence-interval checks, while five families have interval-supported large regret and weak tail rank, and all six interval-audited families have supported safe-calibrated and value-shaped repair.
- The deployment-gate scorecard flags all five raw high-N latent planners as `block_high_n` or `collect_pilot_labels`; safe and value-shaped scoring improve all five to `allow_high_n` in the toy artifacts.
- The acceptance-criteria scorecard audits 15 paper-strengthening gates directly and passes all 15. The artifact-integrity report now checks 173 file, schema, effect-size, exact-law, interval, deployment, repair, nonlinear visual, classic-control, acceptance, and paper-support criteria.
- The v4 finalization layer adds 60 harsh-reviewer attacks, 12 protocol-freeze gates, 7 ICLR-style rubric axes, 2 guarded Gymnasium benchmark gates, a final Desktop/repo hash audit, and the Desktop source-map row for `latent-best-of-n-jepa-v4.pdf`.

These are CPU toy and Gymnasium classic-control findings. They do not establish physical deployment, broad robotics generalization, Fetch/Meta-World validation, or a general JEPA training recipe.

## Key Figures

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
- `results/figures/fig35_v4_jepa_evidence_matrix.png`
- `results/figures/fig36_v4_jepa_repair_matrix.png`
- `results/figures/fig37_v4_jepa_false_positive_matrix.png`
- `results/figures/fig38_v4_jepa_pilot_budget.png`
- `results/figures/fig40_v4_jepa_source_firewall.png`
- `results/figures/fig41_v4_benchmark_protocol_bridge.png`
- `results/figures/fig42_v4_protocol_freeze_matrix.png`
- `results/figures/fig43_v4_reviewer_attack_coverage.png`
- `results/figures/fig44_v4_iclr_style_rubric_map.png`

## Core Experiments

- `latent_bottleneck_distortion`: controlled latent-planning toy with good, lossy, shortcut, calibrated shortcut, and value-shaped encoders/scorers.
- `learned_jepa_style_latent_planning`: learned encoder and action-conditioned predictor trained with joint-embedding predictive loss against future target embeddings.
- `visual_jepa_style_latent_planning`: learned encoder and action-conditioned predictor trained on flattened visual toy observations with a fixed future target embedding.
- `visual_nonlinear_jepa_style_latent_planning`: nonlinear one-hidden-layer visual JEPA-style encoder with the same toy visual observation family and no raw reconstruction objective.
- `gymnasium_latent_benchmark`: optional guarded classic-control benchmark over `MountainCarContinuous-v0` and `Pendulum-v1`; requires the `benchmark` extra and claims only external classic-control evidence.
- `multimodal_latent_futures`: hidden physical modes where collapsed optimistic latent futures create high-score false positives.
- `hidden_mode_observability_ablation`: controlled representation ablation showing high-N regret falls when the latent score can use task-relevant mode information.
- `representation_space_planning_comparison`: random, oracle, state-space planner baseline, latent distance/energy, calibrated, and value-shaped scoring.
- `repair_deployment_summary`: raw-vs-repaired high-N utility and deployment-gate transitions, including the full safe scorer where available.
- `paper_scorecard`: compact cross-family effect-size table generated from the canonical CSV artifacts.
- `exact_law_scorecard`: compact exact finite-pool law versus Monte Carlo validation table.
- `interval_scorecard`: compact confidence-interval robustness table for failure and repair directions.
- `deployment_gate_scorecard`: compact high-N gate, regret, stop-rule, and repair-gate table.
- `tail_false_positive_scorecard`: compact selected-tail false-positive audit for high-score tails and repair effects.
- `rank_preservation_scorecard`: compact audit of high-N selected-tail rank/quality violations and repair deltas.
- `inference_scaling_scorecard`: compact marginal-value and stop-rule audit for adding more latent candidates.
- `overselection_scorecard`: compact audit of real-utility peak `N`, high-N over-selection loss, and score gain after the real peak.
- `central_claim_scorecard`: compact audit of the paper's central one-sentence claim across learned JEPA validity, tail hallucination, repair, selected-tail distortion, exact-law checks, and deployment gates.
- `claim_margin_scorecard`: compact conservative-margin audit using interval lower bounds for score gains and repairs, and upper bounds for real-utility drops and exact-law error.
- `fix_effectiveness_scorecard`: compact raw/ordinary/tail/safe/value/oracle high-N repair table.
- `oracle_gap_closure_scorecard`: compact oracle-gap closure, conservative safe lower-bound, and false-positive reduction table.
- `repair_ablation_scorecard`: compact ordinary/tail/uncertainty/false-positive/full-safe ablation and learned pilot-budget table.
- `nonlinear_visual_scorecard`: claim gate for nonlinear visual JEPA validity, raw failure, exact-law agreement, and repair.
- `gymnasium_benchmark_scorecard`: claim gate for the guarded Gymnasium classic-control benchmark.
- `safe_realism_scorecard`: no-value versus value-channel safe-scorer realism ablation.
- `pilot_robustness_scorecard`: learned and visual pilot-budget robustness table.
- `acceptance_criteria_scorecard`: direct paper-strengthening acceptance gate over canonical artifacts.
- `artifact_integrity`: compact consistency audit for generated artifacts, table schemas, central thresholds, and paper-support files.
- `v4_cached_evidence`: final cached synthesis for the v4 manuscript, including protocol-freeze gates, benchmark bridge, rubric map, and 60 attack checks.

## Artifact Layout

- JSON summaries: `results/*.json`
- CSV tables: `results/tables/*.csv`
- Figures: `results/figures/*.png`
- Cross-family scorecard: `results/paper_scorecard.md`
- Exact-law scorecard: `results/exact_law_scorecard.md`
- Interval scorecard: `results/interval_scorecard.md`
- Deployment gate scorecard: `results/deployment_gate_scorecard.md`
- Tail false-positive scorecard: `results/tail_false_positive_scorecard.md`
- Rank-preservation scorecard: `results/rank_preservation_scorecard.md`
- Inference-scaling scorecard: `results/inference_scaling_scorecard.md`
- Over-selection scorecard: `results/overselection_scorecard.md`
- Central claim scorecard: `results/central_claim_scorecard.md`
- Claim margin scorecard: `results/claim_margin_scorecard.md`
- Fix effectiveness scorecard: `results/fix_effectiveness_scorecard.md`
- Oracle gap closure scorecard: `results/oracle_gap_closure_scorecard.md`
- Repair ablation scorecard: `results/repair_ablation_scorecard.md`
- Nonlinear visual scorecard: `results/nonlinear_visual_scorecard.md`
- Gymnasium benchmark scorecard: `results/gymnasium_benchmark_scorecard.md`
- Safe realism scorecard: `results/safe_realism_scorecard.md`
- Pilot robustness scorecard: `results/pilot_robustness_scorecard.md`
- Acceptance criteria scorecard: `results/acceptance_criteria_scorecard.md`
- Artifact integrity report: `results/artifact_integrity_report.md`
- Claim audit: `results/claims_status.json` and `results/claims_status.md`
- V4 cached evidence: `results/v4_cached_evidence_summary.json` and `results/v4_cached_evidence_summary.md`
- V4 claim audit: `results/v4_claim_audit_summary.json`
- Final audit: `docs/final_audit.md`
- Claim traceability matrix: `docs/claim_traceability_matrix.md`
- Reproducibility manifest: `docs/reproducibility_manifest.md`
- Reviewer-risk audit: `docs/reviewer_attacks.md`
- Draft figure captions: `paper/figure_captions.md`

## Claim Boundaries

The repository is paper-first and artifact-backed. It supports theorem, controlled toy, learned JEPA-style toy, nonlinear visual toy, multimodal latent-future, safe no-value realism, pilot-robustness, repair/calibration, and guarded Gymnasium classic-control claims.

The project does not claim physical robot evidence, broad robot planning success, Fetch or Meta-World validation, a universal fix, or a universal representation-training recipe. Value-shaped scoring remains a best-case representation baseline, and safe scoring is claimed only for the audited toy and classic-control settings.
