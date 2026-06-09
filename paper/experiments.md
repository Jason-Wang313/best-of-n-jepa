# Experiments Draft

The core experiments are CPU-first toy systems with deterministic seeds.

## Controlled Latent Bottleneck

A low-dimensional physical toy has hidden mode variables affecting real outcomes. Good latents preserve task-relevant variables; lossy and shortcut latents distort ranking; value-shaped and calibrated latents repair the selected tail.

## Learned JEPA-Style Latent Planning

A learned encoder and action-conditioned predictor are trained with a joint-embedding predictive loss against target future embeddings. The raw learned latent scorer uses a shortcut task embedding to test latent-real rank distortion. It is JEPA-style by the repository checklist but remains a toy model.

## Visual JEPA-Style Latent Planning

A second learned JEPA-style toy uses flattened three-channel visual observations with agent, goal, and decoy channels. The online encoder and action-conditioned predictor are learned from image observations, while the target future embedding is a fixed linear visual target encoder. This artifact checks that the latent-tail hallucination result is not only an artifact of low-dimensional observation vectors.

## Nonlinear Visual JEPA-Style Latent Planning

A companion visual artifact replaces the flattened-linear encoder with a one-hidden-layer NumPy MLP encoder. It uses the same joint-embedding prediction objective and fixed target embedding, with no raw reconstruction objective. The nonlinear visual scorecard gates the claim on loss decrease, score-up/utility-down raw failure, exact-law diagnostics, and safe repair.

## Guarded Gymnasium Classic Control

The external benchmark artifact uses `MountainCarContinuous-v0` and `Pendulum-v1`. Candidate action sequences are sampled deterministically from each seed/state, real utility is the actual Gymnasium rollout return, and the raw scorer is a lossy task proxy. The benchmark scorecard promotes only a narrow classic-control claim when both environments pass exact-law, high-N risk, and repair gates.

## Multimodal Latent Futures

The same observation can imply hidden physical modes. Collapsed or optimistic latent futures create plausible high-score futures with poor real utility. Mode-preserving and value-shaped scoring reduce high-N regret.

## Hidden-Mode Observability Ablation

A controlled representation ablation interpolates between hidden-blind shortcut compatibility and mode-aware compatibility. It tests whether the selected-tail failure weakens when the latent score can use task-relevant mode information, without promoting the result as a learned JEPA experiment.

## Repair And Deployment

Repair artifacts compare raw latent scoring against ordinary pilot calibration, tail-aware pilot calibration, uncertainty-only lower-confidence scoring, false-positive-only scoring, a no-value safe scorer, the full value-channel safe scorer, and value-shaped scoring. Deployment gates output `allow_high_n`, `stop_early`, `collect_pilot_labels`, or `block_high_n`.

## Cross-Family Scorecard

The generated scorecard summarizes effect sizes across controlled shortcut, learned JEPA, visual JEPA, multimodal, and representation-comparison families. It reports raw score gain, raw real-utility change, high-N regret, tail-rank correlation, and safe/value-shaped repair margins from the canonical CSV artifacts. The observability ablation is reported separately because it is an interpolation mechanism study rather than a raw/calibrated/value-shaped scorer comparison.

## Exact-Law Validation Scorecard

The exact-law scorecard audits aggregate rows from every core experiment family. It reports exact-vs-Monte-Carlo selected real-utility and selected-score mean absolute errors, making clear that exact finite-pool curves are the source of selection-law claims while Monte Carlo estimates are only a validation check.

## Interval Robustness Scorecard

The interval scorecard applies conservative interval arithmetic to the aggregate confidence intervals. It reports lower bounds for raw score gains and repair margins, upper bounds for raw real-utility changes, and interval bounds for regret and tail-rank diagnostics.

## Deployment Gate Scorecard

The deployment gate scorecard summarizes per-seed high-N deployment decisions. It reports whether raw latent planners are blocked or sent to pilot labeling, whether safe/value-shaped repairs lower gate severity, and how gate decisions relate to high-N regret and stop-rule estimates.

## Selected-Tail False-Positive Scorecard

The selected-tail false-positive scorecard audits whether the high latent-score tail contains candidates with unusually poor real utility. It reports below-median and bottom-quartile real-utility rates inside the selected high-score tail, enrichment relative to the population, the mean real-utility quantile of tail candidates, and whether calibrated, value-shaped, or mode-aware repairs reduce the bottom-quartile tail rate.

## Rank-Preservation Scorecard

The rank-preservation scorecard audits the high-N selected tail against a toy proxy for the paper's rank-preservation requirement. It combines tail rank correlation, latent-real tail gap, selected-tail real-utility quantile, and high-N regret. The purpose is to expose cases where average score quality is not enough: a planner may have plausible selected candidates but still fail the selected-tail ordering requirement under high-N pressure.

## Inference-Scaling Scorecard

The inference-scaling scorecard audits the marginal value of increasing `N`. It reports whether selected latent score keeps improving, whether selected real utility changes in the opposite direction, how many candidate-count doublings have negative real-utility marginal value, and whether the stop rule triggers before high `N`. This scorecard is the most direct artifact for the title claim that more latent imagination can hurt.

## Over-Selection Scorecard

The over-selection scorecard locates the candidate count where selected real utility peaks, then measures how much high `N` loses after that peak and how much latent score keeps improving after the real peak. This turns the abstract tail-alignment condition into a concrete stopping question: after which `N` is the planner optimizing the latent tail more than the real task?

## Fix Effectiveness Scorecard

The fix effectiveness scorecard compares raw, ordinary calibration, tail-aware calibration, full safe scoring, value-shaped scoring, and the oracle curve at high `N`. It reports high-N real-utility improvements, oracle-gap closure, and deployment-gate changes.

## Oracle Gap Closure Scorecard

The oracle-gap scorecard reports:

- `gap_closed = (safe_real - raw_real) / (oracle_real - raw_real)`;
- conservative safe gap closure using interval lower bounds;
- selected-tail bottom-quartile false-positive reduction;
- conservative lower-bound utility and high-N regret.

The canonical acceptance gates are learned JEPA safe gap closure at least `90%`, visual JEPA safe gap closure at least `80%`, at least `50%` bottom-quartile reduction in the strongest core failure families, and positive learned/visual conservative lower bounds.

## Repair Ablation Scorecard

The repair-ablation scorecard isolates ordinary calibration, tail weighting, uncertainty, false-positive penalty, and the full safe scorer. It also reports learned JEPA pilot-label budgets from the available subset of `{1, 2, 4, 6, 8, 12}`.

## Safe Realism And Pilot Robustness Scorecards

The safe-realism scorecard requires the no-value safe scorer to improve raw high-N real utility in learned and visual artifacts without eval real utilities or value-shaped features. The pilot-robustness scorecard reports learned and visual budget curves for ordinary, tail-aware, no-value safe, and value-channel safe scorers.

## Current Artifact-Backed Findings

The canonical `run_all` artifacts support the central failure and repair story with large margins:

- controlled shortcut latent: selected latent score increases by about `2.74` from `N=1` to `N=64`, while selected real utility changes by about `-0.66`;
- learned JEPA-style latent: selected latent score increases by about `2.82`, selected real utility changes by about `-0.83`, high-N regret is about `1.83`, ordinary and tail-aware pilot calibration strongly improve the selected tail, and the full safe scorer closes about `99.67%` of the high-N oracle gap;
- visual JEPA-style latent: a learned visual encoder/predictor reproduces the score-up, utility-down failure under a decoy visual target, and no-value/full safe scorers repair the selected tail;
- nonlinear visual JEPA-style latent: a one-hidden-layer visual encoder reproduces the raw high-N failure and passes the nonlinear visual scorecard;
- Gymnasium classic control: `MountainCarContinuous-v0` and `Pendulum-v1` pass the guarded benchmark scorecard for lossy-proxy high-N risk and selected-tail repair under actual rollout returns;
- multimodal collapsed latent: mode-preserving scoring has about `0.49` high-N real-utility advantage over collapsed optimistic scoring;
- hidden-mode observability ablation: hidden-blind scoring increases selected score by about `1.47` while selected real utility drops by about `-0.66`; mode-aware scoring improves high-N real utility by about `1.66` and nearly eliminates high-N regret;
- scorer comparison: oracle beats random by about `0.90` at high `N`, while value-shaped scoring remains the best-case representation baseline and the full safe scorer nearly closes the controlled toy oracle gap.
- cross-family scorecard: three of five audited families show literal score-up/utility-down, and all five show large high-N regret, weak or negative tail-rank correlation, and repair margins.
- exact-law scorecard: across 378 aggregate rows, worst exact-vs-Monte-Carlo real-utility MAE is about `0.0066` and worst selected-score MAE is about `0.0084`.
- interval scorecard: the controlled shortcut, learned JEPA, and visual JEPA failures remain score-up/utility-down under conservative interval checks; all five families retain positive value-shaped repair lower bounds.
- deployment gate scorecard: all five raw high-N latent planners are blocked or sent to pilot labels, and both safe and value-shaped scoring improve all five gates to `allow_high_n` in the toy artifacts.
- selected-tail false-positive scorecard: four of six raw high-score tails are enriched for bottom-quartile real utility; the controlled shortcut, learned JEPA, visual JEPA, and observability-ablation raw tails have bottom-quartile rates of about `0.47`, `0.56`, `0.53`, and `0.45`, respectively, and their calibrated/value-shaped or mode-aware repairs reduce that rate to zero in the toy artifacts.
- rank-preservation scorecard: all six raw latent planners violate the high-N selected-tail rank/quality proxy; four have low-quality selected tails, five calibrated or mode-aware scorers repair the selected tail by at least one proxy metric, and all six value-shaped or mode-aware scorers pass the toy tail-safety proxy.
- inference-scaling scorecard: all six raw latent scorers improve selected score at every candidate-count doubling; all six have at least one negative real-utility marginal step, all six stop rules trigger before high `N`, and four are literal score-up/utility-down from `N=1` to `N=64`.
- over-selection scorecard: five of six raw families reach their real-utility peak before high `N`; five continue gaining latent score after that real peak, four lose more than `0.50` real utility by high `N`, and value-shaped or mode-aware scoring repairs high-N real utility in all six.
- fix, safe-realism, pilot-robustness, and oracle-gap scorecards: the full safe scorer is required to nearly close the learned/visual oracle gaps, the no-value safe scorer must improve raw learned/visual high-N utility, and canonical pilot-budget artifacts must exist before the strong repair claim is promoted.

These are CPU toy and Gymnasium classic-control artifacts, not robot deployment results.
