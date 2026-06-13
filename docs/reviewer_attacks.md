# Reviewer Attacks And Honest Responses

## 1. “This is not really JEPA.”

The learned experiments are JEPA-style, not full modern JEPAs. They have learned encoders, target future embeddings, action-conditioned predictors, and joint-embedding predictive losses without raw reconstruction objectives. The artifact set now includes low-dimensional, flattened-visual, and one-hidden-layer nonlinear visual variants. They remain CPU-scale instantiations used to isolate selection behavior.

## 2. “This is only a toy.”

Correct. The repository makes toy, controlled, and narrow Gymnasium classic-control claims. The value is mechanism isolation: high-N selection stresses the latent-score tail and can amplify rank distortion. Real robotics validation is not claimed.

## 3. “The theorem is reused from earlier selection-law work.”

The finite selection law is reused as general math. The new scientific object is latent representation-space planning: encoder, target embedding, latent predictor, latent energy/compatibility, and latent-real rank distortion.

## 4. “The failure is constructed.”

The strongest learned failure uses a shortcut task embedding by design. That is intentional for a controlled counterexample: it shows that a learned predictive latent model can score candidates in a way that looks better as the candidate budget grows while real utility worsens.

## 5. “Why should latent score preserve real utility?”

For planning, scoring is a ranking problem. A latent score that predicts future embeddings but fails to preserve task utility ranking in the selected tail can produce bad high-N decisions.

## 6. “How is this different from model-error amplification?”

The failure is not primarily an explicit rollout dynamics mismatch. It is rank distortion between latent compatibility and real utility under selection pressure. The predictor may be good at its embedding objective while the latent score still selects real-utility false positives.

## 7. “Where is robotics?”

Not here. The external benchmark is limited to Gymnasium classic control (`MountainCarContinuous-v0` and `Pendulum-v1`). Robotics, Fetch, Meta-World, and real-robot validation remain future work and explicit non-claims.

## 8. “Does calibration solve everything?”

No. Calibration helps only if pilot labels repair selected-tail ranking. The theory and docs state that average calibration is insufficient if the high-score tail remains distorted.

## 9. “Does this depend on hand-designed encoders?”

Some controlled ablations use hand-designed encoders. The low-dimensional and visual learned JEPA-style experiments are separate and satisfy the repository’s JEPA validity checklist.

## 10. “Why not just train better representations?”

That is one possible response, but the theorem audits a fixed stack. The point is to diagnose whether a given representation/scorer is safe under high-N selection.

## 11. “Is this just reward model misalignment?”

It is related, but the setting is latent world-model planning. The score can be embedding distance, energy, compatibility, or latent value, and the issue is selected-tail rank preservation between latent score and real utility.

## 12. “Is this just distribution shift?”

Selection creates its own distribution shift: high `N` concentrates decisions in the upper score tail. A representation that looks acceptable on average can fail under this induced tail distribution.

## 13. “Does high N always hurt?”

No. With oracle, good, or value-shaped scores, increasing `N` helps or saturates. High `N` hurts when the selected latent-score tail is noisy or anti-aligned with real utility.

## 14. “What is new scientifically?”

The project reframes candidate-budget scaling for JEPA-style latent planners as a tail rank-preservation problem. It provides exact law, diagnostics, toy learned evidence, and repair gates around latent-real rank distortion.

## 15. “What would make this publishable?”

A sharper paper narrative and harder external benchmarks would still help. The current repo now includes nonlinear visual evidence, pilot-budget robustness, no-value safe-scorer realism, and a guarded classic-control benchmark, but it is still not a completed robotics validation paper.

## 16. “The visual experiment is just flattened images.”

Yes. The visual artifact is meant to move beyond explicit state vectors while staying CPU-first and deterministic. A nonlinear one-hidden-layer visual encoder is now included, but it still does not claim modern vision-model realism.
