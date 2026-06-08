# Final Audit

Project: "When More Latent Imagination Hurts: Best-of-N Inference Laws for JEPA-Style World-Model Planning"

Date: 2026-06-08

## Command Results

| Command | Result | Runtime | Notes |
|---|---:|---:|---|
| `bash scripts/run_smoke.sh` | PASS | 148.26 s final checked smoke run | Smoke artifacts written under `results/smoke/`; smoke artifact-integrity passed 106 checks with selected-tail false-positive, rank-preservation, inference-scaling, and over-selection scorecards included. Smoke claim audit is report-only and may mark small-profile effects as `PARTIAL`; canonical claim audit remains strict. |
| `bash scripts/run_all.sh` | PASS | 804.98 s final checked canonical run | Canonical artifacts regenerated under `results/`; artifact-integrity passed 106 checks and all scorecards were regenerated. |
| `bash scripts/run_claim_audit.sh` | PASS | 26.03 s final checked standalone run | All promotable canonical claims supported; `tail_false_positive_scorecard_exists=True`; `rank_preservation_scorecard_exists=True`; `inference_scaling_scorecard_exists=True`; `overselection_scorecard_exists=True`; `forbidden_hits=[]`; benchmark and robotics boundaries remain unsupported non-claims. |
| `pytest` | PASS | 50.16 s final checked run | Plain `pytest` passes directly from the repo root: 22 tests passed. |

Additional finalization guard: after adding selected-tail false-positive diagnostics, rank-preservation diagnostics, inference-scaling diagnostics, over-selection diagnostics, artifact-integrity checks, paper-facing docs, and the scorecard figures, `bash scripts/run_claim_audit.sh` passed with `tail_false_positive_scorecard_exists=True`, `rank_preservation_scorecard_exists=True`, `inference_scaling_scorecard_exists=True`, `overselection_scorecard_exists=True`, `artifact_integrity_exists=True`, and `forbidden_hits=[]`.

Post-central-claim-bundle verification: after adding `experiments/central_claim_scorecard.py`, Figure 20, and the central-claim audit checks, `python experiments/central_claim_scorecard.py`, `python experiments/artifact_integrity.py`, `bash scripts/run_claim_audit.sh`, and `pytest` passed. The strict claim audit now reports `central_claim_scorecard_exists=True`, 21 supported promotable claims, and `forbidden_hits=[]`; artifact integrity reports 113 checks and 0 failures.

Post-claim-margin verification: the repository now includes `experiments/claim_margin_scorecard.py`, Figure 21, and a conservative interval-margin audit for the central claim. The generated canonical margin scorecard reports learned JEPA score-gain lower bound `2.1619`, real-change upper bound `-0.7431`, tail-calibrated repair lower bound `1.3327`, and value-shaped repair lower bound `1.7306`.

## Artifact Inventory

Key JSON artifacts:

- `results/claims_status.json`
- `results/latent_distortion_summary.json`
- `results/learned_jepa_summary.json`
- `results/visual_jepa_summary.json`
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

Paper-support documents:

- `docs/claim_traceability_matrix.md`
- `docs/reproducibility_manifest.md`
- `paper/figure_captions.md`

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

Interpretation: the raw learned latent score gets better under Best-of-N, but selected real utility gets worse. This supports the central toy-level claim that high-N latent selection can amplify latent-real rank distortion.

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
| `value_shaped_latent` | 1.1467 | [1.1328, 1.1606] | 0.0000 | 0.9950 | `allow_high_n` |
| `oracle_real_utility` | 1.1467 | [1.1329, 1.1606] | 0.0000 | 1.0000 | oracle baseline |

Repair margins at N=64:

- Calibrated minus raw learned latent: +1.4748 real utility.
- Tail-aware calibrated minus raw learned latent: +1.5030 real utility.
- Tail-aware calibrated minus ordinary calibrated at canonical pilot budget: +0.0282 real utility.
- Value-shaped minus raw learned latent: +1.8263 real utility.
- Raw learned gate to value-shaped gate: `block_high_n` -> `allow_high_n`.

Interpretation: the repair evidence is strongest for value-shaped scoring and useful but incomplete for pilot calibration. Ordinary pilot calibration improves selected-tail utility substantially. Tail-aware pilot calibration adds a modest canonical-budget gain, but it remains conservatively gated and should be presented as a targeted diagnostic repair rather than a general solution.

Pilot-label budget artifact:

- `results/tables/learned_jepa_calibration_budget_aggregate.csv`
- Figure: `results/figures/fig6_learned_jepa_pilot_budget.png`

At N=64, ordinary calibration reaches `0.8514`, `0.8414`, and `0.7952` selected real utility for 2, 4, and 6 pilot states. Tail-aware calibration reaches `0.7990`, `0.8124`, and `0.8234`. The useful claim is narrow: both calibration variants repair the raw high-N failure, and tail-aware weighting improves the canonical 6-state selected-tail result by `0.0282`; it is not uniformly better at every tiny pilot budget.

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
- Value-shaped minus raw visual at N=64: +1.7346.
- Raw visual gate to value-shaped gate: `block_high_n` -> `allow_high_n`.

Interpretation: this strengthens the learned-representation story because the failure now appears in both low-dimensional JEPA-style observations and flattened visual toy observations. It remains a toy visual artifact, not benchmark or robot evidence.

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

The exact-law scorecard is generated from aggregate CSV artifacts and checks Monte Carlo estimates against the exact finite-pool Best-of-N law.

Exact-law summary:

- Families audited: 6.
- Aggregate rows audited: 245.
- Max exact-vs-MC real-utility MAE: 0.006609.
- Max exact-vs-MC selected-score MAE: 0.008388.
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

- Families audited: 5.
- Interval-supported score-up/utility-down families: 3.
- Interval-supported large-regret families: 5.
- Interval-supported weak-tail-rank families: 5.
- Interval-supported calibrated-repair families: 4.
- Interval-supported value-repair families: 5.

Interpretation: controlled shortcut, learned JEPA, and visual JEPA retain positive score-gain lower bounds and negative real-change upper bounds. All five families retain positive value-shaped repair lower bounds; representation-comparison calibration is positive by point estimate but not by conservative interval lower bound.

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
- Calibrated gate improvements: 4.
- Value-shaped gate improvements: 5.
- Mean value-shaped high-N real-utility improvement: 1.2193.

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
- Checks passed: 113.
- Checks failed: 0.
- The audit covers required files, curve schemas, aggregate schemas, central effect-size thresholds, exact-law agreement, interval robustness, deployment gates, selected-tail false-positive checks, rank-preservation checks, inference-scaling checks, over-selection checks, central-claim bundle checks, conservative claim-margin checks, observability-ablation thresholds, JEPA validity metadata, visual JEPA metadata, and paper-support documents.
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

- The exact finite tie-aware Best-of-N selection law is reused as a general mathematical law for fixed score-utility candidate pools.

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
- Artifact-integrity claims: SUPPORTED.
- Not-WAM-clone checks: SUPPORTED.
- Optional benchmark claims: UNSUPPORTED boundary, kept as future work.
- Future robotics claims: UNSUPPORTED boundary, kept as non-claims.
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
- The learned JEPA repair now includes ordinary calibration, tail-aware calibration, and pilot-label budget diagnostics.
- A second learned visual-observation JEPA-style toy reproduces the score-up, utility-down failure and repair pattern.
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
- An artifact-integrity report now verifies the generated result bundle, schemas, thresholds, and JEPA validity metadata.
- The audit discipline is much stronger than a demo-first repo.

What still needs work before a serious submission:

- Benchmark validation is not implemented.
- The learned model is intentionally small and constructed.
- The visual observation model is still a flattened toy image model, not a high-capacity visual world model.
- Calibration uses small pilot labels in a toy distribution, so the repair claim should remain scoped; tail-aware weighting is positive at the canonical budget but not uniformly better at every pilot budget.
- More ablations are needed to separate shortcut learning, bottlenecking, mode collapse, and finite-pool sampling effects.

## Top Remaining Weaknesses

1. Learned JEPA evidence is still a toy mechanism study.
2. The failure distribution is constructed rather than discovered in a standard benchmark.
3. The visual encoder is linear over flattened images rather than a convolutional or transformer encoder.
4. No Gymnasium, Fetch, Meta-World, or robotics adapter is implemented.
5. Tail-aware calibration is still a simple weighted linear pilot correction, not a full uncertainty-aware tail calibrator.
6. Only three canonical seeds are used for the learned JEPA full artifacts.
7. Value-shaped scoring is strong but close to an oracle-style representation ablation.
8. Deployment gate thresholds are diagnostic and need external validation.
9. The multimodal setup is synthetic and should not be read as physical validation.
10. The canonical `run_all.sh` is now fully audited but long for quick iteration; smoke also rose after adding observability and generated scorecard audits.

## Exact Next Steps

1. Profile smoke/full stage times and cache repeated deterministic candidate pools without changing canonical artifacts.
2. Add a nonlinear visual encoder variant if runtime remains acceptable.
3. Increase learned JEPA and visual JEPA seed counts or add a `--paper` profile for larger confidence intervals.
4. Replace the current weighted linear tail-aware calibrator with a rank-aware or uncertainty-aware selected-tail calibrator.
5. Add a cheap Gymnasium adapter only if it can run without destabilizing core scripts.
6. Convert paper figures into manuscript-ready panels with captions tied to artifact paths.
7. Expand ablations for latent dimension, pilot-label budget, and N up to 128.
8. Keep robotics and benchmark claims unsupported until actual guarded artifacts exist.
