# Theory

## 1. Latent Planning Setup

The mathematical selection law is general, but this repository instantiates it for representation-space planning. A fixed latent planning stack contains:

- observation `o_t`;
- online encoder `phi(o_t) = z_t`;
- target encoder or target embedding map `phi_target(o_{t+H}) = z^target_{t+H}`;
- action-conditioned latent predictor `P(z_t, a_{1:H}) = z_hat_{t+H}`;
- optional hidden mode, latent variable, or noise source `h` / `epsilon` for multimodal futures;
- goal or task embedding `z_g` or task context `c`;
- latent score `S`;
- real utility `R` measured in the true environment after executing the selected action sequence or first MPC action.

Candidate-budget latent planning samples `N` candidate action sequences or latent futures and selects:

```text
argmax_i S_i.
```

If an energy `E` is used, the repository always converts it to a maximized score:

```text
S = -E.
```

Thus minimum-energy, minimum-distance, maximum-compatibility, and maximum-value selection are all represented as maximum-score selection.

## 2. Exact Finite Tie-Aware Top-Score Law

Fix a finite candidate pool of size `m` with latent scores `S_i` and real utilities `R_i`. Sample candidates i.i.d. with replacement and select the maximum-score candidate among `N` samples. If the maximum score is tied, break ties uniformly among the tied top-score samples.

Sort candidates by ascending score and group exact score ties. For tie group `g`, let:

- `mean_R_g` be the mean utility in the group;
- `r_min_g` and `r_max_g` be the 1-indexed score-rank interval of the group.

The expected selected real utility is:

```text
E[R_selected(N)] =
  sum_g mean_R_g * [(r_max_g / m)^N - ((r_min_g - 1) / m)^N].
```

This is the finite tie-aware top-score support law for the fixed latent planning stack. Binary success is the special case `R in {0, 1}`. Real-valued utility uses the same formula without modification.

### Edge Cases

- `N=1`: the selected utility is the finite-pool mean utility.
- Constant utility: if all `R_i = c`, then `E[R_selected(N)] = c` for all `N`.
- Oracle score: if `S` is monotone in `R`, selected utility is nondecreasing in `N`.
- Anti-aligned score: if high `S` corresponds to low `R`, selected latent score can improve with `N` while selected real utility decreases.
- Ties: all candidates in the winning score-tie group contribute through their group mean real utility.

## 3. Upper-Tail Selection Pressure

Candidate-budget selection changes which part of the score distribution matters. For any upper score tail containing fraction `q` of the finite pool, the probability that at least one of `N` samples lies in that tail is:

```text
1 - (1 - q)^N.
```

As `N` grows, selection increasingly concentrates on the upper latent-score tail. A scorer with acceptable average rank correlation can still fail at high `N` if the selected tail contains latent false positives. Therefore high-N latent planning must be evaluated by selected-tail real utility, not only by average predictive loss or global score/utility correlation.

## 4. Latent-Specific Diagnostics

**Latent-real rank alignment** is the rank correlation between latent score `S` and real utility `R`.

**Tail rank correlation** is the same rank correlation restricted to the upper latent-score tail.

**Latent tail uplift** is the mean real utility in the upper latent-score tail minus the population mean real utility.

**Latent-real tail gap** is the mismatch between high latent compatibility and high real utility in the selected tail. Operationally, this repository reports upper-score-tail real utility, population real utility, and their difference.

**Latent tail hallucination** occurs when the upper latent-score tail has high latent score but weak, zero, or negative real-utility uplift. The strongest failure case is when exact selected latent score improves with `N` while exact selected real utility worsens.

**High-N regret** is oracle selected utility minus selected utility for the latent scorer at the largest evaluated `N`.

**Oracle-minus-latent gap** is the per-`N` difference between oracle real-utility selection and latent-score selection.

**Rank-preservation requirement**: representation-space planning under high `N` is reliable only if the latent score preserves real-utility ordering in the upper score tail induced by selection.

**Conservative selected-tail lower bound** is the fitted real-utility mean for a candidate minus pilot-estimated epistemic uncertainty and similarity to pilot false positives. It is a repair diagnostic, not a new theorem.

## 5. Corollaries

**Aligned tail.** If the upper latent-score tail is monotonically rank-aligned with real utility, increasing `N` improves or saturates expected selected real utility.

**Noisy or anti-aligned tail.** If the upper latent-score tail is noisy or anti-aligned with real utility, increasing `N` can degrade selected real utility even while selected latent score improves.

**Rank-preservation impossibility without task information.** If the task-relevant variables that determine `R` are unobserved by the scorer and no feedback labels or task-aligned value features are available, no latent scorer can guarantee real-utility ranking across all candidate pools. Two candidates can share all visible latent features and still have different hidden-mode outcomes. A score using only the visible latent state must assign them the same ordering, so an adversarial or unlucky hidden variable can break real-utility rank preservation.

**Sufficient repair condition.** A repair helps high-N selection only when its lower-confidence selected-tail ranking is better aligned with real utility than the raw latent ranking. Pilot-label calibration, value-shaped features, uncertainty penalties, and false-positive penalties are useful only insofar as they change the ordering of candidates that high `N` is likely to select.

**Calibration and value shaping.** Calibrated or value-shaped latent scoring helps only if it repairs tail ranking. Improving average correlation or predictive loss is not sufficient for high-N planning if the selected upper tail remains distorted.

## 6. Repair Mechanisms

The repository distinguishes four repair types:

- **Representation repair** changes what information is available to the latent score, as in mode-aware or value-shaped features.
- **Scorer calibration repair** fits a real-utility predictor from pilot labels.
- **Uncertainty-aware selection repair** uses an ensemble lower-confidence score so high `N` is less able to exploit epistemic holes.
- **Execution gating** blocks, stops, or sends high-N execution to pilot labeling when selected-tail diagnostics remain unsafe.

The full safe scorer uses pilot labels to fit:

```text
S_safe = mu_calibrated(z, a)
         - beta * sigma_calibrated(z, a)
         - gamma * false_positive_risk(z, a).
```

The false-positive term is fitted only from high-raw-score pilot candidates with low real utility. The uncertainty term is a bootstrap ensemble standard deviation. In the controlled toy settings, an optional value-shaped feature can reveal task information that the raw latent score ignored; this is why the safe scorer can nearly close the oracle gap there. That does not imply a universal repair recipe.

## 7. Boundary

The theorem does not prove that JEPA learns good representations. It audits a fixed encoder, predictor, scorer, and candidate generator. Empirical claims in this repository are CPU toy, controlled latent-planning, or guarded Gymnasium classic-control claims. No real-robot validation, Fetch/Meta-World validation, or universal JEPA training recipe is claimed.
