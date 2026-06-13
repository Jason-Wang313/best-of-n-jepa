# Theory Draft

The theory fixes a latent planning stack: encoder `phi`, target future embedding `phi_target`, action-conditioned predictor `P`, latent score `S`, and true utility `R`. The planner samples candidate futures or action sequences and selects the maximum latent score. Energy-based planning is included by the convention `S=-E`.

The finite tie-aware selection law gives exact selected real utility from the empirical joint pool of `(S, R)` pairs. The same law covers binary success and real-valued utility. Ties are handled by score-tie group mean utility.

The main latent-specific corollary is about upper-tail pressure: as `N` grows, selection concentrates in the upper score tail. Therefore latent planning under high `N` requires tail rank preservation, not just low representation prediction loss or high average correlation.

If task-relevant hidden variables are absent from the scorer and no feedback labels or value-shaped signals reveal them, no latent score can guarantee real-utility ranking in all candidate pools. Two candidates can be indistinguishable to the latent scorer while differing in true utility under hidden dynamics. The repair condition is therefore not "calibration always works"; it is that the repaired lower-confidence selected-tail ranking must be better aligned with real utility than the raw latent ranking.

The paper separates representation repair, scorer calibration repair, uncertainty-aware selection repair, and execution gating. The near-oracle repair results are possible only in the controlled settings where pilot labels or value-shaped feature channels expose the task information missing from the raw latent scorer.
