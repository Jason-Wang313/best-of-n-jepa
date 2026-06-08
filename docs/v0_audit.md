# v0 Audit

Date: 2026-06-07

## 1. Command Results

All required v0 commands passed from `C:/Users/wangz/latent-best-of-n-jepa`.

| Command | Status | Runtime | Notes |
| --- | --- | ---: | --- |
| `bash scripts/run_smoke.sh` | PASS | 311.95 s | Ran tests and smoke artifacts; claim audit reported 11 supported claims. |
| `bash scripts/run_all.sh` | PASS | 221.09 s | Regenerated canonical artifacts under `results/`; claim audit reported 11 supported claims. |
| `bash scripts/run_claim_audit.sh` | PASS | 11.73 s | `results/claims_status.md` has 11 supported, 0 partial, 0 unsupported claims. |
| `pytest` | PASS | 26.87 s | 12 tests collected, 12 passed. |

No command failed, so no failure-only fixes were needed during this v0 audit.

## 2. Generated Artifacts

Canonical artifacts under `results/`:

```text
results/claims_status.json
results/claims_status.md
results/figures/latent_distortion_curves.png
results/figures/learned_jepa_curves.png
results/figures/multimodal_latent_curves.png
results/figures/representation_comparison_curves.png
results/latent_distortion_summary.json
results/learned_jepa_summary.json
results/multimodal_latent_summary.json
results/representation_comparison_summary.json
results/tables/latent_distortion_aggregate.csv
results/tables/latent_distortion_curves.csv
results/tables/learned_jepa_aggregate.csv
results/tables/learned_jepa_curves.csv
results/tables/learned_jepa_training.csv
results/tables/multimodal_latent_aggregate.csv
results/tables/multimodal_latent_curves.csv
results/tables/representation_comparison_aggregate.csv
results/tables/representation_comparison_curves.csv
```

Smoke artifacts are also present under `results/smoke/` with the same artifact families.

## 3. Claim Table

| ID | Status | Claim |
| ---: | --- | --- |
| 1 | SUPPORTED | Exact finite tie-aware Best-of-N law is implemented and documented for latent scores. |
| 2 | SUPPORTED | Controlled latent-planning toy shows latent score can improve while real utility saturates or worsens. |
| 3 | SUPPORTED | Value-shaped or calibrated latent scoring repairs high-N selection in at least one artifact. |
| 4 | SUPPORTED | At least one experiment satisfies the JEPA-style validity checklist. |
| 5 | SUPPORTED | Core experiments report exact finite-pool curves and Monte Carlo estimates. |
| 6 | SUPPORTED | Multimodal latent futures artifact detects high-N risk from collapsed or optimistic latent modes. |
| 7 | SUPPORTED | Paper-strength latent bottleneck distortion margins are large and directionally correct. |
| 8 | SUPPORTED | Paper-strength multimodal latent-future risk is visible in tail rank, high-N drop, and oracle-mode gap. |
| 9 | SUPPORTED | Paper-strength learned JEPA-style experiment shows learned latent false positives and strong repair. |
| 10 | SUPPORTED | Paper-strength representation-space comparison separates random, oracle, baseline, latent, and repaired scorers. |
| 11 | SUPPORTED | Not WAM clone: repo centers latent encoders, learned JEPA-style prediction, rank distortion, and JEPA-specific checks. |

There are 0 PARTIAL and 0 UNSUPPORTED claims in the current canonical claim audit.

## 4. Strongest Latent Tail Hallucination Artifact

Strongest artifact: `results/tables/learned_jepa_aggregate.csv`, scorer `learned_jepa_latent`.

This is the cleanest v0 evidence for the distinctive phenomenon: exact selected latent score improves as `N` increases, while exact selected real utility worsens. The scorer is learned JEPA-style, but its shortcut task embedding creates latent-real rank distortion in the high-score tail.

| N | Exact selected latent score | Exact selected real utility | Real utility CI | Tail rank corr. | High-N regret |
| ---: | ---: | ---: | --- | ---: | ---: |
| 1 | -4.853692 | 0.147187 | [0.145418, 0.148955] | -0.152970 | 1.826368 |
| 2 | -3.732232 | -0.076547 | [-0.085570, -0.067523] | -0.152970 | 1.826368 |
| 4 | -2.924065 | -0.351494 | [-0.371985, -0.331003] | -0.152970 | 1.826368 |
| 8 | -2.463527 | -0.523051 | [-0.556647, -0.489454] | -0.152970 | 1.826368 |
| 16 | -2.247644 | -0.599224 | [-0.646646, -0.551802] | -0.152970 | 1.826368 |
| 32 | -2.121402 | -0.645866 | [-0.710513, -0.581219] | -0.152970 | 1.826368 |
| 64 | -2.032957 | -0.679619 | [-0.761510, -0.597727] | -0.152970 | 1.826368 |

Summary: latent score improves by 2.820736 from `N=1` to `N=64`, while real utility changes by -0.826805. This supports the paper thesis for a CPU toy learned JEPA-style model, not for real robots.

## 5. Strongest Repair Artifact

Strongest repair artifact: `results/tables/learned_jepa_aggregate.csv`, high-N comparison at `N=64`.

| Scorer | Exact selected real utility at N=64 | Real utility CI | Oracle gap at N=64 | Tail rank corr. |
| --- | ---: | --- | ---: | ---: |
| `learned_jepa_latent` | -0.679619 | [-0.761510, -0.597727] | 1.826368 | -0.152970 |
| `calibrated_learned_latent` | 0.795214 | [0.757387, 0.833041] | 0.351536 | -0.053993 |
| `value_shaped_latent` | 1.146729 | [1.132832, 1.160626] | 0.000021 | 0.994976 |
| `oracle_real_utility` | 1.146750 | [1.132859, 1.160641] | 0.000000 | 1.000000 |

The calibrated scorer improves high-N real utility by 1.474833 over the raw learned latent scorer. The value-shaped latent scorer improves it by 1.826348 and is essentially oracle-level in this toy environment. This is repair evidence for the toy setup, not a universal training recipe.

## 6. JEPA Validity Checklist

Source: `results/learned_jepa_summary.json`.

| Requirement | v0 status | Evidence |
| --- | --- | --- |
| Learned encoder exists? | YES | `learned_latent_encoder: true`; implemented by `LinearJEPAModel.phi`. |
| Action-conditioned latent predictor exists? | YES | `learned_action_conditioned_predictor: true`; predictor consumes `phi(o_t)` and action features. |
| Target future embedding exists? | YES | `predictive_target_embedding: true`; `phi_target(o_{t+H})` is the training target. |
| Joint-embedding predictive loss exists? | YES | `objective: joint_embedding_prediction`; training minimizes future target embedding prediction error. |
| Raw reconstruction is not the main objective? | YES | `raw_reconstruction_main_objective: false`; `no_raw_reconstruction_objective: true`. |

Only `learned_jepa_style_latent_planning` should be called JEPA-style. The hand-designed encoder experiments should remain labeled controlled latent-planning toys.

## 7. Not-WAM-Clone Checklist

Source: `docs/differentiation_from_wam.md` and `results/claims_status.md`.

| Check | v0 status |
| --- | --- |
| What theorem is reused? | The general finite tie-aware Best-of-N selection law over fixed `(S, R)` candidate pools. |
| What scientific object is new? | Learned or controlled latent representations, action-conditioned latent predictors, latent energy/compatibility scores, and latent-real rank distortion in the selected upper tail. |
| Learned JEPA-style artifact exists? | YES. `learned_jepa_summary.json` reports learned encoder, action-conditioned predictor, future target embedding, latent scoring, and no raw reconstruction objective. |
| Explicit not-WAM-clone audit exists? | YES. `results/claims_status.md` has a `Not WAM Clone` section with all checks true and no forbidden hits. |
| What experiment is unnatural in the old WAM framing? | The learned JEPA-style shortcut task embedding experiment: the failure is not imagined-vs-real rollout dynamics mismatch, but latent representation/goal-embedding rank distortion where latent compatibility improves under Best-of-N while true utility worsens. |

Verdict: v0 is structurally not just WAM with renamed variables. It has at least one learned JEPA-style experiment and several controlled latent-planning toy experiments. The project is still scientifically early because all evidence is CPU toy evidence.

## 8. Top 10 Weaknesses

1. The learned JEPA-style model is a small NumPy linear model, not a modern neural JEPA.
2. The strongest learned failure uses an intentionally shortcut task embedding; this is clean for mechanism isolation but somewhat constructed.
3. The environments are low-dimensional CPU toys, not robotics benchmarks.
4. Hand-designed value-shaped scoring is near-oracle in the toy, so repair evidence is strong but not deployment-realistic.
5. Calibration uses small pilot real-utility labels, but the current audit does not deeply stress pilot-size sensitivity.
6. Confidence intervals are over a small number of deterministic seeds, not large-scale independent task distributions.
7. The theory layer audits fixed scorer/generator stacks; it does not explain how to learn good representations.
8. Plots exist, but paper narrative, figure captions, and result tables are still rough.
9. The claim audit uses threshold gates chosen for the current toy tasks; these thresholds need justification before paper submission.
10. Optional robotics adapters are absent, so any robotics-language claims must remain motivation or future work.

## 9. Next Patch Plan Ordered By Paper Impact

1. Refine the paper skeleton around the single distinctive phenomenon: high-N latent compatibility improves while real utility worsens due to latent-real rank distortion.
2. Add a compact results table in the paper docs that reproduces the strongest learned JEPA failure and repair rows from `learned_jepa_aggregate.csv`.
3. Add pilot-size and calibration-ablation curves to test whether repair is robust or fragile.
4. Add a nonlinear learned encoder/predictor variant while keeping CPU-first runtime.
5. Add a visual-observation toy variant only after the current low-dimensional mechanism story is written clearly.
6. Add sensitivity checks over tail fraction, candidate generator temperature, hidden-mode probability, and action horizon.
7. Strengthen the theorem docs with a formal corollary linking upper-tail rank alignment to high-N outcomes.
8. Improve figure quality and captions for `learned_jepa_curves.png` and `latent_distortion_curves.png`.
9. Add an audit that prevents paper text from promoting controlled latent-planning toy results as JEPA-style.
10. Only after the above, consider optional Gymnasium or robotics-adapter experiments.
