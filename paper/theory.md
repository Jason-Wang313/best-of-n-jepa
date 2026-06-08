# Theory Draft

The theory fixes a latent planning stack: encoder `phi`, target future embedding `phi_target`, action-conditioned predictor `P`, latent score `S`, and true utility `R`. Best-of-N samples candidate futures or action sequences and selects the maximum latent score. Energy-based planning is included by the convention `S=-E`.

The finite tie-aware selection law gives exact selected real utility from the empirical joint pool of `(S, R)` pairs. The same law covers binary success and real-valued utility. Ties are handled by score-tie group mean utility.

The main latent-specific corollary is about upper-tail pressure: as `N` grows, selection concentrates in the upper score tail. Therefore latent planning under high `N` requires tail rank preservation, not just low representation prediction loss or high average correlation.
