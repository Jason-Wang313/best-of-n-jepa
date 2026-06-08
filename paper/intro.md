# Introduction Draft

Latent world models promise cheaper planning by predicting future representations rather than reconstructing pixels or full physical states. JEPA-style objectives are especially attractive in this regime: an encoder maps observations to latent states, a predictor maps latent state and candidate actions to future embeddings, and a planner scores candidate futures by latent compatibility with a goal or task embedding.

But planning is not only prediction. It is selection. If a planner samples many candidates and executes the one with maximum latent score, then test-time compute changes the distribution of selected candidates. High `N` concentrates decisions in the upper latent-score tail. If that tail does not preserve real-utility ranking, more latent imagination can make the selected future look better in representation space while becoming worse in the real task.

This paper studies that selection problem for fixed latent planning stacks. We reuse the general finite tie-aware Best-of-N selection law, instantiate it for latent scores and real utilities, and define diagnostics for latent-real rank distortion. The core empirical phenomenon is latent tail hallucination: selected latent compatibility improves with `N`, but selected real utility saturates or drops.

Our evidence is intentionally CPU toy evidence. Controlled and learned JEPA-style toy experiments isolate the failure mode and show that value-shaped or pilot-calibrated scoring can repair the selected tail. We do not claim real-robot validation or a universal JEPA training recipe.
