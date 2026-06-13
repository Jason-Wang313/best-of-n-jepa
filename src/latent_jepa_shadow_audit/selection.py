"""top-score pool evaluation utilities."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from latent_jepa_shadow_audit.theorem import (
    selected_score_top_score_finite,
    simulate_top_score_selection,
    utility_top_score_finite,
)


N_VALUES = (1, 2, 4, 8, 16, 32, 64)


def mean_ci(values, confidence_z: float = 1.96) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, mean, mean
    sem = float(np.std(arr, ddof=1) / np.sqrt(arr.size))
    return mean, mean - confidence_z * sem, mean + confidence_z * sem


def evaluate_pool(
    scores: Iterable[float],
    utilities: Iterable[float],
    n_values: Iterable[int] = N_VALUES,
    mc_trials: int = 2000,
    seed: int = 0,
) -> dict[int, dict[str, float]]:
    """Exact and Monte Carlo selected-score/real-utility curves for one pool."""

    scores_arr = np.asarray(scores, dtype=float)
    utilities_arr = np.asarray(utilities, dtype=float)
    exact_real = utility_top_score_finite(scores_arr, utilities_arr, n_values)
    exact_score = selected_score_top_score_finite(scores_arr, n_values)
    out: dict[int, dict[str, float]] = {}
    for n in n_values:
        real_samples = simulate_top_score_selection(scores_arr, utilities_arr, int(n), mc_trials, seed + 1009 * int(n))
        score_samples = simulate_top_score_selection(scores_arr, scores_arr, int(n), mc_trials, seed + 2003 * int(n))
        real_mean, real_lo, real_hi = mean_ci(real_samples)
        score_mean, score_lo, score_hi = mean_ci(score_samples)
        out[int(n)] = {
            "exact_selected_real": float(exact_real[int(n)]),
            "exact_selected_score": float(exact_score[int(n)]),
            "mc_selected_real_mean": real_mean,
            "mc_selected_real_lo": real_lo,
            "mc_selected_real_hi": real_hi,
            "mc_selected_score_mean": score_mean,
            "mc_selected_score_lo": score_lo,
            "mc_selected_score_hi": score_hi,
        }
    return out


def aggregate_seed_rows(rows: list[dict]) -> list[dict]:
    """Aggregate per-seed curve rows with 95% CIs over seeds."""

    if not rows:
        return []
    keys = sorted({(r["experiment"], r["scorer"], int(r["N"])) for r in rows})
    out = []
    for experiment, scorer, n in keys:
        group = [r for r in rows if r["experiment"] == experiment and r["scorer"] == scorer and int(r["N"]) == n]
        row = {"experiment": experiment, "scorer": scorer, "N": n, "num_seeds": len({r["seed"] for r in group})}
        for metric in [
            "exact_selected_real",
            "exact_selected_score",
            "mc_selected_real_mean",
            "mc_selected_score_mean",
            "tail_rank_correlation",
            "rank_correlation",
            "latent_tail_real_gap",
            "latent_tail_score_gap",
            "top_score_tail_real_utility",
            "population_real_utility",
            "tail_below_median_rate",
            "population_below_median_rate",
            "tail_below_median_enrichment",
            "tail_bottom_quartile_rate",
            "population_bottom_quartile_rate",
            "tail_bottom_quartile_enrichment",
            "tail_real_utility_quantile",
            "oracle_minus_scorer_exact_real",
            "high_n_regret",
            "marginal_selected_real",
            "marginal_selected_score",
            "marginal_real_per_additional_candidate",
            "stop_rule_n",
            "exact_vs_mc_real_mae",
            "exact_vs_mc_score_mae",
        ]:
            vals = [float(r[metric]) for r in group if metric in r and np.isfinite(float(r[metric]))]
            if vals:
                mean, lo, hi = mean_ci(vals)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_lo"] = lo
                row[f"{metric}_hi"] = hi
        out.append(row)
    return out
