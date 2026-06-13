# Method Draft

## Fixed Latent Planning Stack

Each experiment fixes an observation distribution, candidate action generator, encoder `phi`, target future embedding map `phi_target`, action-conditioned predictor `P`, latent score `S`, and true utility `R`. The planner samples a candidate budget `N` and selects the maximum latent score among those candidates.

For the visual toy, `o_t` is a flattened three-channel image observation. The online encoder is learned from these visual inputs, and the target encoder is a fixed linear future-image embedding used only for joint-embedding prediction and latent scoring. The nonlinear visual variant uses a one-hidden-layer tanh encoder with the same no-reconstruction joint-embedding objective.

For the guarded Gymnasium benchmark, `R` is the actual environment rollout return for a fixed candidate action sequence. The raw score is a lossy analytic task proxy, and the benchmark claim is limited to classic-control environments.

## Exact Selection Law

For each finite candidate pool, the exact selected real utility curve is computed from the empirical joint distribution of `(S, R)`. Monte Carlo estimates are reported as a sanity check, not as the source of truth.

## Diagnostics

The audit reports selected latent score, selected real utility, latent-real tail gap, upper-score-tail real utility, rank correlation, tail rank correlation, high-N regret, oracle gap, marginal value per candidate, exact-vs-MC error, and deployment gates.

## Repair

Repair methods are value-shaped latent scoring, ordinary pilot-calibrated scoring, tail-aware pilot calibration, and a risk-sensitive safe scorer. The tail-aware calibrator uses the same small real-utility pilot labels as the ordinary calibrator, but weights candidates in the upper raw latent-score tail more heavily.

The safe scorer fits a bootstrap ensemble from pilot labels and applies:

```text
S_safe = mu_calibrated(z, a)
         - beta * sigma_calibrated(z, a)
         - gamma * false_positive_risk(z, a).
```

The false-positive risk term is fitted from high-raw-score pilot candidates whose real utility is low relative to the pilot pool. The uncertainty term is an ensemble standard deviation. The no-value safe scorer uses only latent/tail/action-geometry features plus pilot labels. In controlled settings, a second safe scorer may include a value-shaped channel; that channel is treated as a best-case representation signal, not a deployable oracle.

## Repair Mechanism

Average JEPA prediction loss is insufficient because candidate-budget selection does not select an average candidate; it concentrates probability mass in the upper score tail. A globally reasonable latent score can therefore fail if the selected tail is populated by shortcut-compatible but low-utility futures.

High `N` needs selected-tail calibration. Ordinary calibration fits real utility over the pilot pool, while tail-aware calibration and the safe scorer focus capacity on candidates that raw latent planning would actually select.

The uncertainty penalty prevents high `N` from exploiting epistemic holes in the pilot calibrator. If two candidates have similar calibrated means, the lower-confidence score prefers the one whose pilot-supported utility estimate is less fragile.

The false-positive penalty targets latent-tail hallucination directly: it downranks candidates that resemble pilot examples with high raw latent score and low real utility. Repairs are considered successful only when they improve selected-tail real utility, reduce high-N regret, and pass deployment-gate diagnostics.
