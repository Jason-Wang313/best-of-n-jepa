# Claim Traceability Matrix

This matrix ties the paper-facing claims to concrete artifacts. It is intentionally narrower than the prose: if a claim is not linked here or in `results/claims_status.md`, treat it as unsupported.

## Core Claim

| Paper claim | Status | Primary artifacts | Required checks | Boundary |
|---|---|---|---|---|
| JEPA-style latent planners can chase representation shadows as candidate budget grows. | SUPPORTED for CPU toy and guarded classic-control settings | `results/paper_scorecard.md`; `results/gymnasium_benchmark_scorecard.md`; `results/figures/fig10_paper_scorecard.png`; `results/figures/fig30_gymnasium_benchmark_scorecard.png` | Core toy families have score-up/utility-down or large regret; both Gymnasium classic-control envs must pass the benchmark guard. | Does not imply physical robot behavior or broad benchmark generalization. |
| The learned JEPA-style toy has learned encoder, target future embedding, action-conditioned predictor, joint-embedding predictive loss, and latent-space planning score. | SUPPORTED | `results/learned_jepa_summary.json`; `results/tables/learned_jepa_training.csv`; `results/figures/fig1_learned_jepa_tail_hallucination.png` | JEPA checklist fields are true except raw reconstruction, which must remain false as the main objective. | Small NumPy model, not a full-scale JEPA system. |
| A visual-observation JEPA-style toy reproduces the selected-tail failure. | SUPPORTED | `results/visual_jepa_summary.json`; `results/tables/visual_jepa_aggregate.csv`; `results/figures/fig7_visual_jepa_tail_hallucination.png` | Raw visual score gain is positive, real utility change is negative, tail rank is weak or negative. | Flattened synthetic images, not natural video. |
| A nonlinear visual JEPA-style toy reproduces the selected-tail failure. | SUPPORTED when scorecard gate passes | `results/visual_nonlinear_jepa_summary.json`; `results/nonlinear_visual_scorecard.md`; `results/figures/fig31_nonlinear_visual_scorecard.png` | Nonlinear encoder metadata, loss decrease, raw score-up/utility-down, exact-law diagnostics, and safe repair must pass. | One-hidden-layer toy encoder, not modern vision-model realism. |
| A guarded external classic-control benchmark reproduces lossy-proxy high-N risk and repair. | SUPPORTED when scorecard gate passes | `results/gymnasium_latent_benchmark_summary.json`; `results/gymnasium_benchmark_scorecard.md`; `results/figures/fig29_gymnasium_latent_benchmark.png`; `results/figures/fig30_gymnasium_benchmark_scorecard.png` | `MountainCarContinuous-v0` and `Pendulum-v1` must pass exact-law, risk, and repair gates under actual rollout returns. | Classic-control only; not Fetch, Meta-World, robotics, or real-robot validation. |
| Tail failure is tied to task-relevant representation observability in a controlled ablation. | SUPPORTED | `results/observability_ablation_summary.json`; `results/tables/observability_ablation_aggregate.csv`; `results/figures/fig15_observability_ablation.png` | Hidden-blind latent scoring has score-up/utility-down and high regret; mode-aware scoring improves high-N utility by `1.660537` and reduces regret by `1.660537`. | Controlled ablation, not learned JEPA evidence. |
| High-score latent tails can be explicitly audited for real-utility false positives. | SUPPORTED for the strongest toy families | `results/tail_false_positive_scorecard.md`; `results/tables/tail_false_positive_scorecard.csv`; `results/figures/fig16_tail_false_positive_scorecard.png` | Four of six raw high-score tails are bottom-quartile enriched and below median real-utility quantile; repairs reduce bottom-quartile tail rates in those families. | A selected-tail diagnostic, not a guarantee about all latent planners. |
| High-N latent planning should satisfy a selected-tail rank-preservation requirement. | SUPPORTED as a diagnostic audit for toy artifacts | `results/rank_preservation_scorecard.md`; `results/tables/rank_preservation_scorecard.csv`; `results/figures/fig17_rank_preservation_scorecard.png` | Six of six raw latent planners violate the toy rank/quality proxy; value-shaped or mode-aware repairs improve all six and pass the toy tail-safety proxy. | A proxy audit, not a certification criterion. |
| More latent candidates can have negative marginal real value even while latent score keeps improving. | SUPPORTED for CPU toy artifacts | `results/inference_scaling_scorecard.md`; `results/tables/inference_scaling_scorecard.csv`; `results/figures/fig18_inference_scaling_scorecard.png` | Six of six raw scorers improve selected score at every doubling; six of six have a negative real marginal step; four of six are score-up/utility-down from `N=1` to high `N`. | Finite-pool toy inference-scaling audit, not a general runtime law. |
| Real utility can peak before high `N` while latent score continues improving. | SUPPORTED for CPU toy artifacts | `results/overselection_scorecard.md`; `results/tables/overselection_scorecard.csv`; `results/figures/fig19_overselection_scorecard.png` | Five of six raw families peak before high `N`; five have over-selection loss above `0.03`; four have severe loss above `0.50`; five keep gaining latent score after the real peak. | Finite-pool over-selection diagnostic, not a universal stopping guarantee. |
| The one-sentence central paper claim is supported by a compact generated evidence bundle. | SUPPORTED for CPU toy artifacts | `results/central_claim_scorecard.md`; `results/tables/central_claim_scorecard.csv`; `results/figures/fig20_central_claim_scorecard.png` | Nine of nine components are supported, including learned JEPA validity, learned score-up/utility-down, selected-tail distortion, repair, exact-law checks, and deployment gates. | A toy evidence bundle, not benchmark or robot validation. |
| Learned JEPA and visual JEPA failures survive conservative margin checks. | SUPPORTED for CPU toy artifacts | `results/claim_margin_scorecard.md`; `results/tables/claim_margin_scorecard.csv`; `results/figures/fig21_claim_margin_scorecard.png` | Learned JEPA and visual JEPA both have positive score-gain lower bounds, negative real-change upper bounds, large regret lower bounds, weak tail-rank upper bounds, and positive repair lower bounds. | Intervals are from small toy seed counts. |
| Risk-sensitive selected-tail repair nearly closes the learned and visual high-N oracle gaps in the controlled toy artifacts. | SUPPORTED when scorecard gates pass | `results/fix_effectiveness_scorecard.md`; `results/oracle_gap_closure_scorecard.md`; `results/repair_ablation_scorecard.md`; Figures 22-24 | Learned safe gap closure must be at least `90%`, visual safe gap closure at least `80%`, strongest core false-positive tails must be reduced by at least `50%`, and learned/visual safe conservative lower bounds must be positive. | Uses pilot labels and controlled value-shaped feature channels; not a general deployment guarantee. |
| No-value safe scoring repairs learned and visual raw high-N utility without the value-shaped channel. | SUPPORTED when scorecard gate passes | `results/safe_realism_scorecard.md`; `results/tables/safe_realism_scorecard.csv`; `results/figures/fig32_safe_realism_scorecard.png` | No-value safe scorers must improve raw learned and visual high-N real utility, have positive conservative lower bounds, and report no eval-utility or value-channel dependency. | Still uses pilot real-utility labels; not unsupervised repair. |
| Pilot-label robustness is audited for learned and visual repairs. | SUPPORTED when scorecard gate passes | `results/pilot_robustness_scorecard.md`; `results/tables/pilot_robustness_scorecard.csv`; `results/figures/fig33_pilot_robustness_scorecard.png` | Learned budgets must include `{1,2,4,6,8,12}` and visual budget rows must cover ordinary, tail, no-value safe, and full safe scorers. | Small-budget toy sensitivity audit, not a sample-complexity theorem. |
| Value-shaped and calibrated latent scoring can repair selected-tail utility in these toy settings. | SUPPORTED | `results/tables/repair_deployment_summary.csv`; `results/deployment_gate_scorecard.md`; `results/figures/fig13_deployment_gate_scorecard.png` | Value-shaped repair improves all five families; calibrated gate improvement appears in four of five families. | Repair is empirical and conditional; it is not a general guarantee. |
| Exact finite-pool top-score law predicts selected real utility for fixed score/utility pools. | SUPPORTED | `results/exact_law_scorecard.md`; `results/tables/exact_law_scorecard.csv`; `results/figures/fig11_exact_law_scorecard.png`; `tests/test_theorem.py` | Worst aggregate exact-vs-Monte-Carlo real MAE is `0.006609`; selected-score MAE is `0.008388`. | The law audits a fixed generator/scorer distribution; it does not train representations. |
| High-N deployment gates should inspect selected-tail ranking, not only mean score or average correlation. | SUPPORTED as a diagnostic policy | `results/deployment_gate_scorecard.md`; `results/tables/deployment_gate_scorecard_roles.csv`; `src/latent_jepa_shadow_audit/diagnostics.py` | All raw families are blocked or sent to pilot labels; safe and value-shaped scoring improve all five gates. | Toy gate, not deployment certification. |
| The result bundle is internally consistent enough to audit without trusting prose. | SUPPORTED | `results/artifact_integrity_report.md`; `results/tables/artifact_integrity_checks.csv`; `results/figures/fig14_artifact_integrity.png` | Integrity checks pass across file presence, schemas, effect sizes, exact-law agreement, intervals, gates, JEPA validity metadata, safe realism, pilot robustness, nonlinear visual, benchmark gates, and paper-support docs. | Internal consistency is not broad external validation. |

## Strongest Failure Evidence

| Artifact | N=1 real | N=64 real | N=1 score | N=64 score | Tail rank | High-N regret |
|---|---:|---:|---:|---:|---:|---:|
| `results/tables/learned_jepa_aggregate.csv`, raw learned latent scorer | `0.147187` | `-0.679619` | `-4.853692` | `-2.032957` | `-0.152970` | `1.826368` |
| `results/tables/visual_jepa_aggregate.csv`, raw visual latent scorer | see CSV | see CSV | see CSV | see CSV | `-0.093508` | `1.734627` |
| `results/tables/latent_distortion_aggregate.csv`, shortcut latent scorer | see CSV | see CSV | see CSV | see CSV | `-0.0694` | `1.660557` |

## Strongest Repair Evidence

| Artifact | Raw high-N real | Calibrated high-N real change | Value high-N real change | Gate change |
|---|---:|---:|---:|---|
| `results/tables/learned_jepa_aggregate.csv` | `-0.679619` | see safe scorecard for full safe repair; tail-calibrated over raw remains reported in CSV | `+1.826348` over raw | raw `block_high_n`; safe/value gate changes are generated |
| `results/tables/visual_jepa_aggregate.csv` | see CSV | `+1.391578` ordinary calibrated over raw | `+1.734597` over raw | raw `block_high_n`; value `allow_high_n` |
| `results/deployment_gate_scorecard.md` | family-level | calibrated gates improve in 4/5 families | value gates improve in 5/5 families | all raw gates are conservative |

## Not-WAM-Clone Trace

| Check | Evidence |
|---|---|
| Reused math is only the finite top-score selection law. | `docs/theory.md`; `src/latent_jepa_shadow_audit/theorem.py` |
| Scientific object is latent representation-space planning. | `src/latent_jepa_shadow_audit/encoders.py`; `src/latent_jepa_shadow_audit/latent_models.py`; `src/latent_jepa_shadow_audit/scorers.py` |
| Main failure is latent-real rank distortion in the selected tail. | tail-rank and latent-real tail-gap columns in `results/tables/*_aggregate.csv` |
| Learned JEPA-style artifacts exist. | `results/learned_jepa_summary.json`; `results/visual_jepa_summary.json` |
| Nonlinear visual and classic-control artifacts exist. | `results/visual_nonlinear_jepa_summary.json`; `results/gymnasium_latent_benchmark_summary.json` |
| Selected high-score false positives are measured directly. | `results/tail_false_positive_scorecard.md`; selected-tail bottom-quartile and below-median rates in aggregate CSVs |
| Rank-preservation requirement is audited directly. | `results/rank_preservation_scorecard.md`; high-N violation and repair counts in `results/rank_preservation_scorecard_summary.json` |
| Marginal value of more candidates is audited directly. | `results/inference_scaling_scorecard.md`; stop-rule and marginal-value counts in `results/inference_scaling_scorecard_summary.json` |
| Over-selection after the real-utility peak is audited directly. | `results/overselection_scorecard.md`; peak-N, over-selection loss, and post-peak score-gain counts in `results/overselection_scorecard_summary.json` |
| The paper's one-sentence claim is audited directly. | `results/central_claim_scorecard.md`; nine component statuses in `results/central_claim_scorecard_summary.json` |
| Conservative claim margins are audited directly. | `results/claim_margin_scorecard.md`; lower-bound/upper-bound margins in `results/claim_margin_scorecard_summary.json` |
| Repair artifacts compare latent scorers, calibrated scorers, value-shaped scorers, random, oracle, and state-space baseline. | `results/tables/representation_comparison_aggregate.csv`; `results/tables/repair_deployment_summary.csv` |
| Overclaim guard is active. | `results/claims_status.md`, forbidden-overclaim section |

## Claims Kept Out

- Real-robot validation.
- Broad robotics benchmark validation.
- Fetch or Meta-World validation.
- A universal representation-training method.
- A guarantee that more candidates help.
- A guarantee that calibration repairs every latent planner.
