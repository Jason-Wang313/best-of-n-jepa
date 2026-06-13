# Current State Before v1

Date: 2026-06-07

## 1. What Already Works

- The repository has a verified v0: `bash scripts/run_smoke.sh`, `bash scripts/run_all.sh`, `bash scripts/run_claim_audit.sh`, and `pytest` passed before this v1 work began.
- The exact finite tie-aware top-score law is implemented for real-valued and binary utilities.
- Core artifacts exist for controlled latent bottleneck distortion, learned JEPA-style latent planning, multimodal latent futures, and representation-space scorer comparison.
- Existing CSVs report exact selected real utility, exact selected latent score, Monte Carlo estimates, rank/tail-rank diagnostics, oracle gaps, high-N regret, marginal value, stop rules, and deployment gates.
- The project already has an explicit WAM differentiation document and a claim audit with a not-WAM-clone section.

## 2. Strongest Current Hallucination Artifact

The strongest v0 artifact is `results/tables/learned_jepa_aggregate.csv`, scorer `learned_jepa_latent`.

- Exact selected latent score improves from `-4.853692` at `N=1` to `-2.032957` at `N=64`.
- Exact selected real utility worsens from `0.147187` at `N=1` to `-0.679619` at `N=64`.
- Tail rank correlation is `-0.152970`.
- High-N regret is `1.826368`.

This is the cleanest artifact for the core paper claim: high-N latent selection can amplify representation-space rank distortion.

## 3. Strongest Current Repair Artifact

The strongest v0 repair artifact is also `results/tables/learned_jepa_aggregate.csv` at `N=64`.

- Raw learned latent scorer selected real utility: `-0.679619`.
- Calibrated learned latent scorer selected real utility: `0.795214`.
- Value-shaped latent scorer selected real utility: `1.146729`.
- Oracle selected real utility: `1.146750`.

The value-shaped scorer nearly closes the oracle gap in this controlled toy. The calibrated scorer substantially repairs the tail but remains below oracle.

## 4. Weakest Current Paper Claims

- The learned JEPA-style model is a small linear NumPy model rather than a modern representation learner.
- The strongest learned failure uses an intentionally shortcut task embedding; the mechanism is clear, but the failure is constructed.
- Calibration repair is shown, but pilot-size sensitivity and robustness are underdeveloped.
- The experiments are CPU toy systems, not robotics benchmarks.
- The paper skeleton is not yet strong enough to carry the artifact-backed story on its own.

## 5. Is The Learned JEPA-Style Component Real Enough?

It is real enough for a toy JEPA-style claim:

- learned encoder exists;
- target future embedding exists;
- action-conditioned predictor exists;
- joint-embedding predictive loss exists;
- latent scoring is used for planning;
- raw reconstruction is not the main objective.

It is not enough for broad JEPA or robotics claims. The honest label is **learned JEPA-style toy**.

## 6. Does The Project Still Risk Looking Like WAM Renamed?

The risk is reduced but not zero.

Reasons it is distinct:

- the central object is latent representation scoring, not imagined-vs-real rollout dynamics mismatch;
- the learned artifact uses encoder, target embedding, and action-conditioned latent predictor;
- the failure is latent-real rank distortion in the high latent-score tail;
- docs explicitly say the finite law is reused but the scientific object is new.

Remaining risk:

- the theorem is still the same finite selection law;
- low-dimensional control toys may look similar unless the paper keeps the representation-space story front and center.

## 7. Top 10 Improvements Ranked By Paper Impact

1. Strengthen `docs/theory.md` into a formal latent-planning theorem note with upper-tail corollaries.
2. Add paper-critical figures for learned JEPA hallucination, repair, tail diagnostics, and exact-law validation.
3. Add calibrated controlled-latent scoring to Family A so repair is not only hand-designed value shaping.
4. Add a repair/deployment summary artifact showing raw high-N gates vs repaired gates.
5. Split claim audit into theorem, controlled toy, learned JEPA-style toy, multimodal, repair, optional benchmark, and unsupported future-claim sections.
6. Add `docs/reviewer_attacks.md` with honest responses to likely reviewer criticism.
7. Add `docs/final_audit.md` with command evidence, strongest artifacts, figure inventory, and paper-readiness judgment.
8. Update the paper skeleton with abstract, theory, related work, checklist, and artifact-backed experiment claims.
9. Update README so a human can immediately see thesis, WAM distinction, key results, figures, and claim boundaries.
10. Keep optional robotics/benchmark work as future or guarded, not as core claims.
