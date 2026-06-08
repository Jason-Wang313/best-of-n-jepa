# Method Draft

## Fixed Latent Planning Stack

Each experiment fixes an observation distribution, candidate action generator, encoder `phi`, target future embedding map `phi_target`, action-conditioned predictor `P`, latent score `S`, and true utility `R`. Best-of-N selects the maximum latent score among sampled candidates.

For the visual toy, `o_t` is a flattened three-channel image observation. The online encoder is learned from these visual inputs, and the target encoder is a fixed linear future-image embedding used only for joint-embedding prediction and latent scoring.

## Exact Selection Law

For each finite candidate pool, the exact selected real utility curve is computed from the empirical joint distribution of `(S, R)`. Monte Carlo estimates are reported as a sanity check, not as the source of truth.

## Diagnostics

The audit reports selected latent score, selected real utility, latent-real tail gap, top-score-tail real utility, rank correlation, tail rank correlation, high-N regret, oracle gap, marginal value per candidate, exact-vs-MC error, and deployment gates.

## Repair

Repair methods are value-shaped latent scoring, ordinary pilot-calibrated scoring, and tail-aware pilot calibration. The tail-aware calibrator uses the same small real-utility pilot labels as the ordinary calibrator, but weights candidates in the upper raw latent-score tail more heavily. Repairs are considered successful only when they improve selected-tail real utility and reduce high-N regret.
