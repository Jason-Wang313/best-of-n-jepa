# Figure Captions

These captions are draft paper captions tied to regenerated artifacts. They should be revised only when the corresponding figure artifacts change.

## Figure 1

`results/figures/fig1_learned_jepa_tail_hallucination.png`

Increasing the candidate budget in the learned JEPA-style toy improves the selected latent compatibility score while reducing selected real utility. The raw learned latent scorer has weak negative selected-tail rank correlation, so increasing `N` concentrates selection on latent false positives.

## Figure 2

`results/figures/fig2_learned_jepa_repair_comparison.png`

Repair comparison for the learned JEPA-style toy. Raw latent distance selection degrades at high `N`, while calibrated and value-shaped latent scorers recover selected real utility. The oracle curve is included as a diagnostic upper bound, not as a deployable method.

## Figure 3

`results/figures/fig3_learned_jepa_tail_diagnostics.png`

Selected-tail diagnostics for the learned JEPA-style toy. Tail rank correlation and latent-real tail gap expose the failure that average predictive loss or mean score alone would miss.

## Figure 4

`results/figures/fig4_learned_jepa_exact_law_validation.png`

Exact finite-pool top-score predictions versus seeded Monte Carlo estimates. Agreement validates the implementation of the selection law for the generated score/utility pools.

## Figure 5

`results/figures/fig5_repair_deployment_summary.png`

Deployment-gate summary across core toy families. Raw latent scorers trigger conservative high-N gates, while value-shaped and calibrated variants reduce selected-tail risk in the toy artifacts.

## Figure 6

`results/figures/fig6_learned_jepa_pilot_budget.png`

Pilot-label budget analysis for learned JEPA calibration. The figure separates ordinary calibration from tail-aware calibration and shows the selected-tail improvement available under the current toy distribution.

## Figure 7

`results/figures/fig7_visual_jepa_tail_hallucination.png`

Visual-observation JEPA-style toy. A learned encoder and action-conditioned predictor operate on flattened synthetic image observations, and raw latent selection again improves score while harming selected real utility.

## Figure 8

`results/figures/fig8_visual_jepa_repair_comparison.png`

Repair comparison for the visual JEPA-style toy. Calibrated and value-shaped latent scorers improve high-N selected real utility relative to the raw visual latent score.

## Figure 9

`results/figures/fig9_visual_jepa_tail_diagnostics.png`

Tail diagnostics for the visual JEPA-style toy. The selected high-score tail has weak or negative real-utility ranking, matching the latent tail hallucination mechanism.

## Figure 10

`results/figures/fig10_paper_scorecard.png`

Cross-family paper scorecard. The figure summarizes raw score gain, real-utility change, high-N regret, tail rank correlation, and repair margins across five CPU toy families.

## Figure 11

`results/figures/fig11_exact_law_scorecard.png`

Exact-law validation scorecard. The worst aggregate finite-pool prediction errors remain small across the audited families, supporting the theorem implementation rather than a new empirical claim.

## Figure 12

`results/figures/fig12_interval_scorecard.png`

Confidence-interval robustness scorecard. Conservative interval checks preserve the main failure and repair directions for the strongest learned and controlled artifacts.

## Figure 13

`results/figures/fig13_deployment_gate_scorecard.png`

Deployment-gate scorecard. Raw high-N latent planners are blocked or sent to pilot-label collection in all five families, while value-shaped scoring changes every family to an allow or stop-early decision in the toy policy.

## Figure 14

`results/figures/fig14_artifact_integrity.png`

Artifact-integrity scorecard. The figure summarizes generated checks for file presence, table schemas, core effect-size thresholds, exact-law agreement, confidence-interval robustness, deployment gates, JEPA validity metadata, and paper-support documents.

## Figure 15

`results/figures/fig15_observability_ablation.png`

Hidden-mode observability ablation. The controlled latent score interpolates from hidden-blind shortcut compatibility to mode-aware compatibility, showing that high-N regret and latent-tail real-utility gap improve when the score can use task-relevant mode information.

## Figure 16

`results/figures/fig16_tail_false_positive_scorecard.png`

Selected-tail false-positive scorecard. The figure audits whether raw high-score latent tails are enriched for candidates with bottom-quartile real utility, and whether calibrated, value-shaped, or mode-aware repairs reduce that selected-tail false-positive rate in the toy artifacts.

## Figure 17

`results/figures/fig17_rank_preservation_scorecard.png`

Rank-preservation scorecard. The figure audits the high-N selected tail using real-utility quantile, tail rank correlation, and high-N regret. Raw latent planners violate the toy selected-tail rank/quality proxy, while value-shaped or mode-aware repairs move the selected tails toward low-regret, high-real-utility regions.

## Figure 18

`results/figures/fig18_inference_scaling_scorecard.png`

Inference-scaling scorecard. The figure audits marginal value from increasing candidate count. Raw latent score keeps improving across doublings, but real utility has negative marginal steps and stop rules trigger before high `N`, showing why selected-score monotonicity is not enough for latent planning.

## Figure 19

`results/figures/fig19_overselection_scorecard.png`

Over-selection scorecard. The figure compares the candidate count where real utility peaks with high `N`, then measures how much latent score continues improving after the real peak. It highlights the practical stopping problem created by high-N latent selection pressure.

## Figure 20

`results/figures/fig20_central_claim_scorecard.png`

Central-claim scorecard. The figure compresses the paper's main sentence into auditable components, including learned JEPA validity, learned high-N tail hallucination, selected-tail repair, cross-family distortion, exact-law checks, and deployment gates.

## Figure 21

`results/figures/fig21_claim_margin_scorecard.png`

Conservative claim-margin scorecard. The figure reports interval lower bounds for raw latent score gains and repair effects, plus upper bounds for real-utility change. Learned JEPA and visual JEPA retain the score-up/utility-down and repair pattern under this conservative toy interval arithmetic.

## Figure 22

`results/figures/fig22_fix_effectiveness_scorecard.png`

Fix effectiveness scorecard. The figure compares ordinary calibration, tail-aware calibration, and the full safe scorer against raw high-N latent planning, then reports how much of the oracle gap the safe scorer closes in each controlled toy family.

## Figure 23

`results/figures/fig23_oracle_gap_closure_scorecard.png`

Oracle-gap closure scorecard. The figure audits the learned and visual safe-scorer acceptance gates, conservative lower-bound repair, and selected-tail bottom-quartile false-positive reduction. The oracle curve is a diagnostic upper bound.

## Figure 24

`results/figures/fig24_repair_ablation_scorecard.png`

Repair ablation scorecard. The figure separates ordinary calibration, tail weighting, uncertainty lower-confidence scoring, false-positive penalties, and the full safe scorer, and includes learned JEPA pilot-budget robustness where cheap.

## Figure 25

`results/figures/fig25_visual_jepa_pilot_budget.png`

Visual JEPA pilot-label budget analysis. The figure compares ordinary calibration, tail-aware calibration, no-value safe scoring, and the value-channel safe scorer across pilot-state budgets.

## Figure 26

`results/figures/fig26_visual_nonlinear_jepa_tail_hallucination.png`

Nonlinear visual JEPA tail hallucination. A one-hidden-layer learned encoder and action-conditioned predictor reproduce the score-up/utility-down high-N failure on toy visual observations.

## Figure 27

`results/figures/fig27_visual_nonlinear_jepa_repair_comparison.png`

Repair comparison for the nonlinear visual JEPA artifact. No-value and value-channel safe scorers are shown separately, with the oracle curve retained only as a diagnostic upper bound.

## Figure 28

`results/figures/fig28_visual_nonlinear_jepa_tail_diagnostics.png`

Tail diagnostics for the nonlinear visual JEPA artifact. The selected high-score tail is audited with rank and real-utility uplift metrics.

## Figure 29

`results/figures/fig29_gymnasium_latent_benchmark.png`

Guarded Gymnasium classic-control benchmark. The figure reports actual rollout-return curves for lossy proxy scoring, pilot-label repairs, value-shaped proxy scoring, and oracle scoring in `MountainCarContinuous-v0` and `Pendulum-v1`.

## Figure 30

`results/figures/fig30_gymnasium_benchmark_scorecard.png`

Gymnasium benchmark claim gate. Both classic-control environments must pass exact-law diagnostics, high-N risk checks, and selected-tail repair checks before the narrow external benchmark claim is promoted.

## Figure 31

`results/figures/fig31_nonlinear_visual_scorecard.png`

Nonlinear visual JEPA scorecard. The figure gates nonlinear encoder validity, training loss decrease, raw score-up/utility-down failure, and safe repair.

## Figure 32

`results/figures/fig32_safe_realism_scorecard.png`

Safe-scorer realism ablation. The figure compares no-value safe scoring against value-channel safe scoring for learned and visual JEPA artifacts, explicitly checking that the no-value scorer does not use eval utilities or value-shaped features.

## Figure 33

`results/figures/fig33_pilot_robustness_scorecard.png`

Pilot robustness scorecard. Learned and visual JEPA repairs are plotted over pilot-label budgets for ordinary, tail-aware, no-value safe, and value-channel safe scorers.

## Figure 34

`results/figures/fig34_acceptance_criteria_scorecard.png`

Paper-strengthening acceptance scorecard. The figure audits the plan gates directly: strict claim audit cleanliness, artifact integrity, safe-repair thresholds, no-value safe realism, nonlinear visual JEPA validity, guarded Gymnasium classic-control evidence, pilot-budget coverage, JEPA metadata, and non-robotics claim boundaries.
