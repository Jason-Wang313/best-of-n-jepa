# Reproducibility Manifest

This repository is designed for CPU-first regeneration. The canonical run is serial and deterministic for the configured seeds.

## Required Commands

| Command | Purpose | Latest recorded status |
|---|---|---|
| `bash scripts/run_smoke.sh` | Small profile covering tests, all core experiment families, scorecards, and claim audit. | PASS in `docs/final_audit.md` |
| `bash scripts/run_all.sh` | Canonical artifact regeneration under `results/`. | PASS in `docs/final_audit.md` |
| `bash scripts/run_claim_audit.sh` | Regenerate `results/claims_status.md` and `results/claims_status.json`. | PASS in `docs/final_audit.md` |
| `pytest` | Unit tests for theorem identities, diagnostics, and reproducibility. | PASS in `docs/final_audit.md` |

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
| Artifact integrity | `experiments/artifact_integrity.py` | `results/figures/fig14_artifact_integrity.png` |

## Determinism Notes

- Scripts accept explicit `--seeds` arguments.
- The smoke profile uses fewer states, candidates, and Monte Carlo trials.
- The full profile uses the canonical CPU-scale defaults in `scripts/run_all.sh`.
- Exact finite-pool expectations are deterministic from the generated score/utility pools.
- Monte Carlo columns are seeded checks of the exact law and are reported with errors/intervals rather than used for monotonic selected-score claims.

## Environment Boundary

No optional robotics or Gymnasium dependency is required for the core results. If optional adapters are added later, they should be guarded so these commands remain passing on a minimal CPU Python environment.
