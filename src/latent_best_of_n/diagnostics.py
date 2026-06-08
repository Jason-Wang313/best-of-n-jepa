"""Diagnostics for latent-real rank distortion under Best-of-N selection."""

from __future__ import annotations

from typing import Mapping

import numpy as np


def _as_float_pair(scores, utilities) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=float)
    r = np.asarray(utilities, dtype=float)
    if s.ndim != 1 or r.ndim != 1:
        raise ValueError("scores and utilities must be one-dimensional")
    if s.size == 0 or r.size == 0:
        raise ValueError("scores and utilities must be non-empty")
    if s.shape != r.shape:
        raise ValueError("scores and utilities must have the same length")
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(r)):
        raise ValueError("scores and utilities must be finite")
    return s, r


def average_ranks(values) -> np.ndarray:
    """Average ranks with tie handling, rank 1 assigned to the smallest value."""

    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=float)
    sorted_arr = arr[order]
    i = 0
    while i < arr.size:
        j = i + 1
        while j < arr.size and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def pearson_corr(x, y) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.size < 2:
        return float("nan")
    x_center = x_arr - float(np.mean(x_arr))
    y_center = y_arr - float(np.mean(y_arr))
    denom = float(np.linalg.norm(x_center) * np.linalg.norm(y_center))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(x_center, y_center) / denom)


def rank_correlation(scores, utilities) -> float:
    """Spearman rank correlation between latent score and real utility."""

    s, r = _as_float_pair(scores, utilities)
    return pearson_corr(average_ranks(s), average_ranks(r))


def top_tail_mask(scores, tail_fraction: float = 0.2, min_count: int = 3) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if not 0.0 < float(tail_fraction) <= 1.0:
        raise ValueError("tail_fraction must be in (0, 1]")
    k = max(int(np.ceil(s.size * float(tail_fraction))), int(min_count))
    k = min(k, s.size)
    order = np.argsort(s, kind="mergesort")
    mask = np.zeros(s.size, dtype=bool)
    mask[order[-k:]] = True
    return mask


def tail_rank_correlation(scores, utilities, tail_fraction: float = 0.2) -> float:
    s, r = _as_float_pair(scores, utilities)
    mask = top_tail_mask(s, tail_fraction=tail_fraction)
    return rank_correlation(s[mask], r[mask])


def latent_tail_uplift(scores, utilities, tail_fraction: float = 0.2) -> float:
    """Top latent-score tail mean real utility minus population mean utility."""

    s, r = _as_float_pair(scores, utilities)
    mask = top_tail_mask(s, tail_fraction=tail_fraction)
    return float(np.mean(r[mask]) - np.mean(r))


def latent_tail_score_uplift(scores, tail_fraction: float = 0.2) -> float:
    s = np.asarray(scores, dtype=float)
    mask = top_tail_mask(s, tail_fraction=tail_fraction)
    return float(np.mean(s[mask]) - np.mean(s))


def latent_tail_hallucination(scores, utilities, tail_fraction: float = 0.2) -> dict[str, float | bool]:
    """Detect upper latent-score tails whose real utility is not uplifted."""

    s, r = _as_float_pair(scores, utilities)
    mask = top_tail_mask(s, tail_fraction=tail_fraction)
    real_gap = float(np.mean(r[mask]) - np.mean(r))
    score_gap = float(np.mean(s[mask]) - np.mean(s))
    return {
        "hallucination": bool(score_gap > 0.0 and real_gap < 0.0),
        "latent_tail_score_gap": score_gap,
        "latent_tail_real_gap": real_gap,
        "top_score_tail_real_utility": float(np.mean(r[mask])),
        "population_real_utility": float(np.mean(r)),
    }


def tail_false_positive_diagnostics(scores, utilities, tail_fraction: float = 0.2) -> dict[str, float]:
    """False-positive rates for candidates in the upper latent-score tail.

    A latent false positive is a high latent-score candidate whose real utility
    is mediocre or bad relative to the candidate pool. The median and bottom
    quartile thresholds are pool-relative on purpose: the diagnostic asks
    whether Best-of-N selection is concentrating on the wrong real-utility
    ranks, not whether an absolute reward threshold has been crossed.
    """

    s, r = _as_float_pair(scores, utilities)
    mask = top_tail_mask(s, tail_fraction=tail_fraction)
    median_threshold = float(np.median(r))
    bottom_quartile_threshold = float(np.quantile(r, 0.25))
    below_median = r <= median_threshold
    bottom_quartile = r <= bottom_quartile_threshold
    population_below_median_rate = float(np.mean(below_median))
    population_bottom_quartile_rate = float(np.mean(bottom_quartile))
    tail_below_median_rate = float(np.mean(below_median[mask]))
    tail_bottom_quartile_rate = float(np.mean(bottom_quartile[mask]))
    utility_quantiles = (average_ranks(r) - 0.5) / float(r.size)
    return {
        "tail_below_median_rate": tail_below_median_rate,
        "population_below_median_rate": population_below_median_rate,
        "tail_below_median_enrichment": tail_below_median_rate / max(population_below_median_rate, 1e-12),
        "tail_bottom_quartile_rate": tail_bottom_quartile_rate,
        "population_bottom_quartile_rate": population_bottom_quartile_rate,
        "tail_bottom_quartile_enrichment": tail_bottom_quartile_rate / max(population_bottom_quartile_rate, 1e-12),
        "tail_real_utility_quantile_mean": float(np.mean(utility_quantiles[mask])),
    }


def marginal_values(curve: Mapping[int, float]) -> dict[int, float]:
    """Marginal gain from the previous listed N value."""

    out: dict[int, float] = {}
    previous_n = None
    previous_value = None
    for n in sorted(curve):
        val = float(curve[n])
        out[int(n)] = 0.0 if previous_value is None else val - previous_value
        previous_n = int(n)
        previous_value = val
    return out


def high_n_regret(oracle_curve: Mapping[int, float], learned_curve: Mapping[int, float]) -> float:
    """Oracle-minus-learned regret at the largest shared N."""

    keys = sorted(set(oracle_curve) & set(learned_curve))
    if not keys:
        raise ValueError("curves must share at least one N value")
    n = keys[-1]
    return float(oracle_curve[n] - learned_curve[n])


def stop_rule(curve: Mapping[int, float], min_gain: float = 0.01) -> int:
    """First N after which marginal value is below ``min_gain``."""

    marginals = marginal_values(curve)
    ordered = sorted(curve)
    for n in ordered[1:]:
        if marginals[n] < min_gain:
            return int(n)
    return int(ordered[-1])


def deployment_gate(
    scores,
    utilities,
    exact_real_curve: Mapping[int, float],
    oracle_curve: Mapping[int, float] | None = None,
    tail_fraction: float = 0.2,
) -> str:
    """Conservative deployment decision for high-N latent selection."""

    tail = latent_tail_hallucination(scores, utilities, tail_fraction=tail_fraction)
    tail_corr = tail_rank_correlation(scores, utilities, tail_fraction=tail_fraction)
    curve_vals = [exact_real_curve[n] for n in sorted(exact_real_curve)]
    high_n_drop = curve_vals[-1] < curve_vals[0] - 1e-9
    regret = high_n_regret(oracle_curve, exact_real_curve) if oracle_curve is not None else 0.0
    if bool(tail["hallucination"]) or high_n_drop:
        return "block_high_n"
    if not np.isfinite(tail_corr) or tail_corr < 0.15 or regret > 0.5:
        return "collect_pilot_labels"
    if stop_rule(exact_real_curve, min_gain=0.01) < max(exact_real_curve):
        return "stop_early"
    return "allow_high_n"
