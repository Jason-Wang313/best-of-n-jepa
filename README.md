# When More Latent Imagination Hurts

Best-of-N inference laws for JEPA-style world-model planning.

This repository studies representation-space planning. A learned or controlled encoder maps observations to latent states, an action-conditioned latent predictor proposes future embeddings, and a latent score selects the best candidate from a test-time pool. The central question is when increasing `N` improves true task utility, and when it only improves latent compatibility.

## Thesis

For any fixed latent candidate generator and scorer, Best-of-N selected real utility is exactly determined by the finite joint distribution of latent score `S` and real utility `R`. More candidates help only when the upper latent-score tail preserves real-utility ranking. If the latent tail contains false positives, high-N selection amplifies them.

The main supported v1/v2 claim is:

> Best-of-N latent planning can amplify representation-space rank errors: as `N` grows, the best-looking JEPA latent future can become worse or no better in real utility, but value-shaped or calibrated latent scoring can repair the selected tail.

## Difference From WAM

This project reuses the finite tie-aware Best-of-N law only as a mathematical selection law. It does not study explicit imagined-vs-real rollout dynamics mismatch as the main object.

- WAM object: explicit imagined rollouts and imagined-vs-real dynamics mismatch.
- This project object: learned latent encoder `phi(o)`, target future embedding, action-conditioned latent predictor, latent score/energy/compatibility, and separately measured real utility.
- WAM failure mode: model-error amplification.
- This project failure mode: representation-space rank distortion and latent tail hallucination under Best-of-N selection.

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

## Key Results

The strongest learned JEPA-style artifact is `results/tables/learned_jepa_aggregate.csv`.

- Raw learned latent scorer: selected latent score improves from `-4.853692` at `N=1` to `-2.032957` at `N=64`, while selected real utility drops from `0.147187` to `-0.679619`.
- Tail rank correlation for the raw learned latent scorer is `-0.152970`; high-N regret is `1.826368`.
- Ordinary calibrated learned latent scoring improves high-N real utility to `0.795214`.
- Tail-aware calibrated learned latent scoring improves high-N real utility to `0.823373` in the current canonical artifact; this is a modest selected-tail gain over ordinary calibration, not a complete fix.
- Value-shaped latent scoring improves high-N real utility to `1.146729`, essentially matching oracle `1.146750` in this toy.
- The visual JEPA-style artifact uses flattened 3-channel toy images. Its raw visual latent scorer improves selected score while reducing selected real utility; calibrated visual scoring repairs the selected tail in the toy.
- The hidden-mode observability ablation is a controlled latent-planning toy: hidden-blind scoring improves latent score by `1.469776` while real utility drops by `-0.660995`; mode-aware scoring improves high-N real utility by `1.660537` and reduces high-N regret by `1.660537`.
- The cross-family scorecard audits five core families. Three show literal score-up/utility-down; all five show large high-N regret, weak or negative tail-rank correlation, and calibrated/value-shaped repair.
- The selected-tail false-positive scorecard audits six families. Four raw high-score tails are bottom-quartile enriched; the controlled shortcut, learned JEPA, visual JEPA, and observability-ablation raw tails have bottom-quartile rates `0.4675`, `0.5563`, `0.5312`, and `0.4524`, and their calibrated/value-shaped or mode-aware repairs reduce that rate to zero in the toy artifacts.
- The rank-preservation scorecard audits the high-N selected tail directly. All six raw latent planners violate the toy rank/quality proxy; four have low-quality selected tails, five calibrated or mode-aware scorers improve the selected tail, and all six value-shaped or mode-aware scorers pass the toy tail-safety proxy.
- The inference-scaling scorecard audits marginal value of additional candidates. All six raw latent scorers have positive score gain and positive selected-score marginal steps at every doubling, yet all six have at least one negative real-utility marginal step and all six stop rules trigger before `N=64`.
- The over-selection scorecard locates the real-utility peak before high `N`. Five of six raw families peak before `N=64`; five have over-selection loss above `0.03`, four have severe loss above `0.50`, and latent score keeps improving after the real peak in five families.
- The central-claim scorecard compresses the paper sentence into nine auditable components. All nine are supported in the canonical toy artifacts; the learned JEPA raw scorer has score gain `2.820736`, real-utility change `-0.826805`, high-N regret `1.826368`, calibrated repair `1.474833`, and value-shaped repair `1.826348`.
- The conservative claim-margin scorecard uses interval arithmetic on aggregate seed intervals. Learned JEPA has score-gain lower bound `2.1619`, real-change upper bound `-0.7431`, calibrated repair lower bound `1.3327`, and value-shaped repair lower bound `1.7306`.
- The exact-law scorecard audits 245 aggregate rows across six families. Worst exact-vs-Monte-Carlo real-utility MAE is `0.006609`; worst selected-score MAE is `0.008388`.
- The interval scorecard shows the three main failure families survive conservative confidence-interval checks, while all five families have interval-supported large regret, weak tail rank, and value-shaped repair.
- The deployment-gate scorecard flags all five raw high-N latent planners as `block_high_n` or `collect_pilot_labels`; value-shaped scoring improves all five to `allow_high_n` in the toy artifacts.
- The artifact-integrity report checks 113 required files, table schemas, effect-size thresholds, exact-law agreement, interval robustness, deployment gates, JEPA validity metadata, the central claim bundle, and paper support documents.

These are CPU toy findings. They do not establish physical deployment, broad robotics generalization, or a general JEPA training recipe.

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

## Core Experiments

- `latent_bottleneck_distortion`: controlled latent-planning toy with good, lossy, shortcut, calibrated shortcut, and value-shaped encoders/scorers.
- `learned_jepa_style_latent_planning`: learned encoder and action-conditioned predictor trained with joint-embedding predictive loss against future target embeddings.
- `visual_jepa_style_latent_planning`: learned encoder and action-conditioned predictor trained on flattened visual toy observations with a fixed future target embedding.
- `multimodal_latent_futures`: hidden physical modes where collapsed optimistic latent futures create high-score false positives.
- `hidden_mode_observability_ablation`: controlled representation ablation showing high-N regret falls when the latent score can use task-relevant mode information.
- `representation_space_planning_comparison`: random, oracle, state-space planner baseline, latent distance/energy, calibrated, and value-shaped scoring.
- `repair_deployment_summary`: raw-vs-repaired high-N utility and deployment-gate transitions, including the tail-aware learned calibrator where available.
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
- `artifact_integrity`: compact consistency audit for generated artifacts, table schemas, central thresholds, and paper-support files.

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
- Artifact integrity report: `results/artifact_integrity_report.md`
- Claim audit: `results/claims_status.json` and `results/claims_status.md`
- Final audit: `docs/final_audit.md`
- Claim traceability matrix: `docs/claim_traceability_matrix.md`
- Reproducibility manifest: `docs/reproducibility_manifest.md`
- Reviewer-risk audit: `docs/reviewer_attacks.md`
- Draft figure captions: `paper/figure_captions.md`

## Claim Boundaries

The repository is paper-first and artifact-backed. It supports theorem, controlled toy, learned JEPA-style toy, multimodal latent-future, and repair/calibration claims. Optional benchmark and robotics claims are explicitly left as future non-claims in the claim audit.

The project does not claim physical robot evidence, broad robot planning success, or a universal representation-training recipe.
