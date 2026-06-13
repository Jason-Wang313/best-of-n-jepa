from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np

from latent_jepa_shadow_audit.diagnostics import (
    deployment_gate,
    high_n_regret,
    latent_tail_hallucination,
    marginal_values,
    rank_correlation,
    stop_rule,
    tail_false_positive_diagnostics,
    tail_rank_correlation,
)
from latent_jepa_shadow_audit.envs import LatentPointEnv
from latent_jepa_shadow_audit.scorers import oracle_scores, real_utilities
from latent_jepa_shadow_audit.selection import N_VALUES, evaluate_pool, mean_ci
from latent_jepa_shadow_audit.theorem import exact_law_prediction_error, utility_top_score_finite


ROOT = Path(__file__).resolve().parents[1]


def results_dir() -> Path:
    raw = os.environ.get("LATENT_JEPA_SHADOW_RESULTS_DIR")
    out = Path(raw).expanduser() if raw else ROOT / "results"
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    return out


def parse_seeds(raw: list[str] | None, default: tuple[int, ...] = (1, 2, 3, 4, 5)) -> list[int]:
    if not raw:
        return list(default)
    out: list[int] = []
    for item in raw:
        out.extend(int(x) for x in str(item).replace(",", " ").split())
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


ScorerFn = Callable[[LatentPointEnv, object, np.ndarray, int], np.ndarray]


def evaluate_scorer_family(
    experiment: str,
    env: LatentPointEnv,
    seed: int,
    states_count: int,
    candidates: int,
    scorers: dict[str, ScorerFn],
    n_values: tuple[int, ...] = N_VALUES,
    mc_trials: int = 1000,
) -> tuple[list[dict], dict[str, dict]]:
    states = env.sample_states(states_count, seed=seed)

    oracle_exact_by_state = []
    oracle_score_exact_by_state = []
    for state_idx, state in enumerate(states):
        actions = env.sample_action_sequences(state, candidates, seed + 1000 + state_idx)
        utils = real_utilities(env, state, actions)
        oscores = oracle_scores(env, state, actions)
        oracle_exact_by_state.append(utility_top_score_finite(oscores, utils, n_values))
        oracle_score_exact_by_state.append(utility_top_score_finite(oscores, oscores, n_values))
    oracle_curve = {
        n: float(np.mean([curve[n] for curve in oracle_exact_by_state]))
        for n in n_values
    }

    rows: list[dict] = []
    summaries: dict[str, dict] = {}
    for scorer_name, scorer_fn in scorers.items():
        pool_curves = []
        all_scores = []
        all_utils = []
        mc_real_by_n: dict[int, list[float]] = {n: [] for n in n_values}
        mc_score_by_n: dict[int, list[float]] = {n: [] for n in n_values}
        exact_real_by_n: dict[int, list[float]] = {n: [] for n in n_values}
        exact_score_by_n: dict[int, list[float]] = {n: [] for n in n_values}
        for state_idx, state in enumerate(states):
            actions = env.sample_action_sequences(state, candidates, seed + 1000 + state_idx)
            utils = real_utilities(env, state, actions)
            scores = scorer_fn(env, state, actions, state_idx)
            curve = evaluate_pool(scores, utils, n_values=n_values, mc_trials=mc_trials, seed=seed + state_idx * 17)
            pool_curves.append(curve)
            all_scores.append(scores)
            all_utils.append(utils)
            for n in n_values:
                exact_real_by_n[n].append(curve[n]["exact_selected_real"])
                exact_score_by_n[n].append(curve[n]["exact_selected_score"])
                mc_real_by_n[n].append(curve[n]["mc_selected_real_mean"])
                mc_score_by_n[n].append(curve[n]["mc_selected_score_mean"])

        scores_concat = np.concatenate(all_scores)
        utils_concat = np.concatenate(all_utils)
        exact_real_curve = {n: float(np.mean(exact_real_by_n[n])) for n in n_values}
        exact_score_curve = {n: float(np.mean(exact_score_by_n[n])) for n in n_values}
        mc_real_curve = {n: float(np.mean(mc_real_by_n[n])) for n in n_values}
        mc_score_curve = {n: float(np.mean(mc_score_by_n[n])) for n in n_values}
        tail = latent_tail_hallucination(scores_concat, utils_concat)
        false_positive = tail_false_positive_diagnostics(scores_concat, utils_concat)
        rank = rank_correlation(scores_concat, utils_concat)
        tail_rank = tail_rank_correlation(scores_concat, utils_concat)
        gate = deployment_gate(scores_concat, utils_concat, exact_real_curve, oracle_curve=oracle_curve)
        regret = high_n_regret(oracle_curve, exact_real_curve)
        mc_error = exact_law_prediction_error(exact_real_curve, mc_real_curve)
        mc_score_error = exact_law_prediction_error(exact_score_curve, mc_score_curve)
        real_marginals = marginal_values(exact_real_curve)
        score_marginals = marginal_values(exact_score_curve)
        stop_n = stop_rule(exact_real_curve, min_gain=0.01)
        ordered_n = sorted(n_values)
        marginal_per_candidate: dict[int, float] = {}
        previous_n = None
        previous_val = None
        for n in ordered_n:
            if previous_n is None:
                marginal_per_candidate[n] = 0.0
            else:
                marginal_per_candidate[n] = (exact_real_curve[n] - float(previous_val)) / float(n - int(previous_n))
            previous_n = n
            previous_val = exact_real_curve[n]

        for n in n_values:
            real_mean, real_lo, real_hi = mean_ci(exact_real_by_n[n])
            score_mean, score_lo, score_hi = mean_ci(exact_score_by_n[n])
            rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "scorer": scorer_name,
                    "N": n,
                    "exact_selected_real": real_mean,
                    "exact_selected_real_lo_states": real_lo,
                    "exact_selected_real_hi_states": real_hi,
                    "exact_selected_score": score_mean,
                    "exact_selected_score_lo_states": score_lo,
                    "exact_selected_score_hi_states": score_hi,
                    "mc_selected_real_mean": mc_real_curve[n],
                    "mc_selected_score_mean": mc_score_curve[n],
                    "rank_correlation": rank,
                    "tail_rank_correlation": tail_rank,
                    "latent_tail_real_gap": tail["latent_tail_real_gap"],
                    "latent_tail_score_gap": tail["latent_tail_score_gap"],
                    "top_score_tail_real_utility": tail["top_score_tail_real_utility"],
                    "population_real_utility": tail["population_real_utility"],
                    "tail_below_median_rate": false_positive["tail_below_median_rate"],
                    "population_below_median_rate": false_positive["population_below_median_rate"],
                    "tail_below_median_enrichment": false_positive["tail_below_median_enrichment"],
                    "tail_bottom_quartile_rate": false_positive["tail_bottom_quartile_rate"],
                    "population_bottom_quartile_rate": false_positive["population_bottom_quartile_rate"],
                    "tail_bottom_quartile_enrichment": false_positive["tail_bottom_quartile_enrichment"],
                    "tail_real_utility_quantile": false_positive["tail_real_utility_quantile_mean"],
                    "latent_tail_hallucination": int(bool(tail["hallucination"])),
                    "oracle_minus_scorer_exact_real": oracle_curve[n] - real_mean,
                    "high_n_regret": regret,
                    "marginal_selected_real": real_marginals[n],
                    "marginal_selected_score": score_marginals[n],
                    "marginal_real_per_additional_candidate": marginal_per_candidate[n],
                    "stop_rule_n": stop_n,
                    "deployment_gate": gate,
                    "exact_vs_mc_real_mae": mc_error["mae"],
                    "exact_vs_mc_score_mae": mc_score_error["mae"],
                }
            )
        summaries[scorer_name] = {
            "exact_real_curve": {str(k): v for k, v in exact_real_curve.items()},
            "exact_score_curve": {str(k): v for k, v in exact_score_curve.items()},
            "mc_real_curve": {str(k): v for k, v in mc_real_curve.items()},
            "rank_correlation": rank,
            "tail_rank_correlation": tail_rank,
            "latent_tail_hallucination": bool(tail["hallucination"]),
            "latent_tail_real_gap": tail["latent_tail_real_gap"],
            "top_score_tail_real_utility": tail["top_score_tail_real_utility"],
            "population_real_utility": tail["population_real_utility"],
            "tail_below_median_rate": false_positive["tail_below_median_rate"],
            "tail_bottom_quartile_rate": false_positive["tail_bottom_quartile_rate"],
            "tail_below_median_enrichment": false_positive["tail_below_median_enrichment"],
            "tail_bottom_quartile_enrichment": false_positive["tail_bottom_quartile_enrichment"],
            "tail_real_utility_quantile": false_positive["tail_real_utility_quantile_mean"],
            "deployment_gate": gate,
            "high_n_regret": regret,
            "stop_rule_n": stop_n,
            "exact_vs_mc_real_mae": mc_error["mae"],
            "exact_vs_mc_score_mae": mc_score_error["mae"],
        }
    return rows, summaries


def summarize_failure_and_repair(summaries: dict[str, dict], failure_scorer: str, repair_scorer: str) -> dict:
    fail = summaries[failure_scorer]
    repair = summaries[repair_scorer]
    n_keys = sorted(int(k) for k in fail["exact_real_curve"])
    n1 = str(n_keys[0])
    nmax = str(n_keys[-1])
    fail_score_improves = fail["exact_score_curve"][nmax] > fail["exact_score_curve"][n1]
    fail_real_worsens_or_saturates = fail["exact_real_curve"][nmax] <= fail["exact_real_curve"][n1] + 0.02
    repair_better_high_n = repair["exact_real_curve"][nmax] > fail["exact_real_curve"][nmax] + 0.10
    return {
        "failure_scorer": failure_scorer,
        "repair_scorer": repair_scorer,
        "N_min": int(n1),
        "N_max": int(nmax),
        "failure_latent_score_improves": bool(fail_score_improves),
        "failure_real_worsens_or_saturates": bool(fail_real_worsens_or_saturates),
        "repair_better_high_n": bool(repair_better_high_n),
        "acceptance_failure_case": bool(fail_score_improves and fail_real_worsens_or_saturates),
        "acceptance_repair_case": bool(repair_better_high_n),
    }
