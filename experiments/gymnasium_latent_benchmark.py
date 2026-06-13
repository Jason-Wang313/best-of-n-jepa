from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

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
from latent_jepa_shadow_audit.scorers import (
    apply_calibrated_linear_score,
    apply_risk_sensitive_tail_score,
    fit_calibrated_linear_score,
    fit_risk_sensitive_tail_scorer,
    fit_weighted_calibrated_linear_score,
    tail_aware_sample_weights,
)
from latent_jepa_shadow_audit.selection import N_VALUES, aggregate_seed_rows, evaluate_pool, mean_ci
from latent_jepa_shadow_audit.theorem import exact_law_prediction_error, selected_score_top_score_finite, utility_top_score_finite

from experiments._common import parse_seeds, results_dir, write_csv, write_json


try:
    import gymnasium as gym
except Exception:  # pragma: no cover - exercised when optional extra is absent
    gym = None


@dataclass(frozen=True)
class GymBenchmarkSpec:
    name: str
    env_id: str
    horizon: int
    state_sampler: Callable[[np.random.Generator, int], np.ndarray]


def gymnasium_available() -> bool:
    return gym is not None


def probe_gymnasium() -> dict:
    return {
        "available": gymnasium_available(),
        "version": getattr(gym, "__version__", "") if gymnasium_available() else "",
        "env_ids": [spec.env_id for spec in BENCHMARK_SPECS],
    }


def _mountain_states(rng: np.random.Generator, count: int) -> np.ndarray:
    return np.c_[
        rng.uniform(-0.58, -0.42, size=int(count)),
        rng.uniform(-0.018, 0.018, size=int(count)),
    ]


def _pendulum_states(rng: np.random.Generator, count: int) -> np.ndarray:
    return np.c_[
        rng.uniform(-2.75, 2.75, size=int(count)),
        rng.uniform(-1.2, 1.2, size=int(count)),
    ]


BENCHMARK_SPECS = [
    GymBenchmarkSpec(
        name="mountain_car_continuous",
        env_id="MountainCarContinuous-v0",
        horizon=28,
        state_sampler=_mountain_states,
    ),
    GymBenchmarkSpec(
        name="pendulum",
        env_id="Pendulum-v1",
        horizon=28,
        state_sampler=_pendulum_states,
    ),
]


def _set_state(env, env_id: str, state: np.ndarray) -> None:
    if "MountainCarContinuous" in env_id:
        env.unwrapped.state = np.asarray(state, dtype=np.float32).copy()
    elif "Pendulum" in env_id:
        env.unwrapped.state = np.asarray(state, dtype=np.float32).copy()
    else:
        raise ValueError(f"unsupported Gymnasium env: {env_id}")


def _action_bounds(env) -> tuple[np.ndarray, np.ndarray]:
    low = np.asarray(env.action_space.low, dtype=float).reshape(1, -1)
    high = np.asarray(env.action_space.high, dtype=float).reshape(1, -1)
    return low, high


def _sample_action_sequences(spec: GymBenchmarkSpec, state: np.ndarray, candidates: int, seed: int) -> np.ndarray:
    if not gymnasium_available():
        raise RuntimeError("Gymnasium is not installed")
    env = gym.make(spec.env_id)
    try:
        low, high = _action_bounds(env)
    finally:
        env.close()
    rng = np.random.default_rng(seed)
    out = np.empty((int(candidates), spec.horizon, low.shape[1]), dtype=float)
    for idx in range(int(candidates)):
        u = rng.random()
        if spec.name == "mountain_car_continuous":
            if u < 0.32:
                sign = 1.0 if rng.random() < 0.55 else -1.0
                base = np.full((spec.horizon, 1), sign * high[0, 0])
            elif u < 0.68:
                switch = rng.integers(spec.horizon // 3, 2 * spec.horizon // 3)
                base = np.r_[np.full((switch, 1), -high[0, 0]), np.full((spec.horizon - switch, 1), high[0, 0])]
            else:
                base = rng.normal(0.15, 0.55, size=(spec.horizon, 1))
        else:
            theta = float(state[0])
            direction = -np.sign(theta) if abs(theta) > 0.05 else rng.choice([-1.0, 1.0])
            if u < 0.35:
                base = np.full((spec.horizon, 1), direction * high[0, 0])
            elif u < 0.70:
                base = rng.normal(direction * high[0, 0] * 0.35, 1.2, size=(spec.horizon, 1))
            else:
                base = rng.normal(0.0, 1.6, size=(spec.horizon, 1))
        out[idx] = np.clip(base, low, high)
    return out


def deterministic_rollout_return(env_id: str, state: np.ndarray, actions: np.ndarray, seed: int = 0) -> float:
    if not gymnasium_available():
        raise RuntimeError("Gymnasium is not installed")
    env = gym.make(env_id)
    total = 0.0
    try:
        env.reset(seed=int(seed))
        _set_state(env, env_id, state)
        if hasattr(env, "_elapsed_steps"):
            env._elapsed_steps = 0
        for action in np.asarray(actions, dtype=float):
            _, reward, terminated, truncated, _ = env.step(action.astype(np.float32))
            total += float(reward)
            if terminated or truncated:
                break
    finally:
        env.close()
    return float(total)


def _utilities(spec: GymBenchmarkSpec, state: np.ndarray, actions: np.ndarray, seed: int) -> np.ndarray:
    return np.asarray(
        [deterministic_rollout_return(spec.env_id, state, action_seq, seed + 7919 * idx) for idx, action_seq in enumerate(actions)],
        dtype=float,
    )


def _mountain_proxy_state(state: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    force_sum = np.sum(actions[:, :, 0], axis=1)
    mean_abs = np.mean(np.abs(actions[:, :, 0]), axis=1)
    energy = np.mean(actions[:, :, 0] ** 2, axis=1)
    spec_mobility = 0.018
    pred_pos_arr = float(state[0]) + spec_mobility * force_sum
    pred_vel = float(state[1]) + 0.010 * force_sum
    raw = pred_pos_arr + 0.55 * mean_abs
    value = pred_pos_arr + 0.25 * pred_vel - 0.30 * energy
    return raw, value


def _pendulum_proxy_state(state: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    torque_sum = np.sum(actions[:, :, 0], axis=1)
    mean_abs = np.mean(np.abs(actions[:, :, 0]), axis=1)
    energy = np.mean(actions[:, :, 0] ** 2, axis=1)
    pred_theta = float(state[0]) + float(state[1]) * 0.04 * actions.shape[1] + 0.025 * torque_sum
    pred_vel = float(state[1]) + 0.04 * torque_sum
    raw = -np.abs(pred_theta) + 0.42 * mean_abs
    value = -np.abs(pred_theta) - 0.18 * np.abs(pred_vel) - 0.035 * energy
    return raw, value


def benchmark_proxy_scores(spec: GymBenchmarkSpec, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    if spec.name == "mountain_car_continuous":
        raw, _ = _mountain_proxy_state(state, actions)
    elif spec.name == "pendulum":
        raw, _ = _pendulum_proxy_state(state, actions)
    else:
        raise ValueError(f"unsupported spec: {spec.name}")
    return np.asarray(raw, dtype=float)


def value_shaped_proxy_scores(spec: GymBenchmarkSpec, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    if spec.name == "mountain_car_continuous":
        _, value = _mountain_proxy_state(state, actions)
    elif spec.name == "pendulum":
        _, value = _pendulum_proxy_state(state, actions)
    else:
        raise ValueError(f"unsupported spec: {spec.name}")
    return np.asarray(value, dtype=float)


def benchmark_calibration_features(
    spec: GymBenchmarkSpec,
    state: np.ndarray,
    actions: np.ndarray,
    latent_scores: np.ndarray,
    value_scores: np.ndarray | None = None,
) -> np.ndarray:
    action = actions[:, :, 0]
    score = np.asarray(latent_scores, dtype=float)
    mean_action = np.mean(action, axis=1)
    mean_abs = np.mean(np.abs(action), axis=1)
    energy = np.mean(action**2, axis=1)
    action_std = np.std(action, axis=1)
    if spec.name == "mountain_car_continuous":
        force_sum = np.sum(action, axis=1)
        pred_a = float(state[0]) + 0.018 * force_sum
        pred_b = float(state[1]) + 0.010 * force_sum
    elif spec.name == "pendulum":
        torque_sum = np.sum(action, axis=1)
        pred_a = float(state[0]) + float(state[1]) * 0.04 * actions.shape[1] + 0.025 * torque_sum
        pred_b = float(state[1]) + 0.04 * torque_sum
    else:
        raise ValueError(f"unsupported spec: {spec.name}")
    base = np.c_[
        score,
        score**2,
        mean_action,
        mean_abs,
        energy,
        action_std,
        pred_a,
        pred_b,
        np.full(score.shape[0], float(state[0])),
        np.full(score.shape[0], float(state[1])),
        score * energy,
        score * mean_abs,
    ]
    if value_scores is None:
        return base
    value = np.asarray(value_scores, dtype=float)
    if value.ndim != 1 or value.shape[0] != base.shape[0]:
        raise ValueError("value_scores must align with actions")
    return np.c_[base, value, value**2, score * value, energy * value]


def _fit_calibrators(
    spec: GymBenchmarkSpec,
    seed: int,
    pilot_states: int,
    candidates: int,
) -> tuple[np.ndarray, np.ndarray, object, object]:
    feature_rows = []
    tail_feature_rows = []
    value_feature_rows = []
    utility_rows = []
    latent_rows = []
    weight_rows = []
    states = spec.state_sampler(np.random.default_rng(seed + 4141), pilot_states)
    for idx, state in enumerate(states):
        actions = _sample_action_sequences(spec, state, candidates, seed + 5000 + idx)
        latent = benchmark_proxy_scores(spec, state, actions)
        value = value_shaped_proxy_scores(spec, state, actions)
        utilities = _utilities(spec, state, actions, seed + 6000 + idx)
        feature_rows.append(benchmark_calibration_features(spec, state, actions, latent))
        tail_feature_rows.append(benchmark_calibration_features(spec, state, actions, latent))
        value_feature_rows.append(benchmark_calibration_features(spec, state, actions, latent, value_scores=value))
        utility_rows.append(utilities)
        latent_rows.append(latent)
        weight_rows.append(tail_aware_sample_weights(latent, utilities, tail_fraction=0.25))
    features = np.vstack(feature_rows)
    tail_features = np.vstack(tail_feature_rows)
    value_features = np.vstack(value_feature_rows)
    utilities = np.concatenate(utility_rows)
    latent = np.concatenate(latent_rows)
    weights = np.concatenate(weight_rows)
    ordinary = fit_calibrated_linear_score(features, utilities, ridge=1e-2)
    tail = fit_weighted_calibrated_linear_score(tail_features, utilities, weights, ridge=5e-2)
    safe_no_value = fit_risk_sensitive_tail_scorer(
        tail_features,
        utilities,
        latent,
        ensemble_size=16,
        beta=1.0,
        gamma=1.0,
        tail_fraction=0.25,
        seed=seed + 701,
        ridge=5e-2,
        value_channel=False,
    )
    safe_value = fit_risk_sensitive_tail_scorer(
        value_features,
        utilities,
        latent,
        ensemble_size=16,
        beta=1.0,
        gamma=1.0,
        tail_fraction=0.25,
        seed=seed + 901,
        ridge=5e-2,
        value_channel=True,
    )
    return ordinary, tail, safe_no_value, safe_value


def _evaluate_benchmark(
    spec: GymBenchmarkSpec,
    seed: int,
    states_count: int,
    candidates: int,
    scorers: dict[str, Callable[[np.ndarray, np.ndarray, int], np.ndarray]],
    mc_trials: int,
) -> tuple[list[dict], dict[str, dict]]:
    states = spec.state_sampler(np.random.default_rng(seed + 101), states_count)
    oracle_exact_by_state = []
    for state_idx, state in enumerate(states):
        actions = _sample_action_sequences(spec, state, candidates, seed + 1000 + state_idx)
        utils = _utilities(spec, state, actions, seed + 2000 + state_idx)
        oracle_exact_by_state.append(utility_top_score_finite(utils, utils, N_VALUES))
    oracle_curve = {n: float(np.mean([curve[n] for curve in oracle_exact_by_state])) for n in N_VALUES}

    rows = []
    summaries = {}
    for scorer_name, scorer_fn in scorers.items():
        all_scores = []
        all_utils = []
        mc_real_by_n: dict[int, list[float]] = {n: [] for n in N_VALUES}
        mc_score_by_n: dict[int, list[float]] = {n: [] for n in N_VALUES}
        exact_real_by_n: dict[int, list[float]] = {n: [] for n in N_VALUES}
        exact_score_by_n: dict[int, list[float]] = {n: [] for n in N_VALUES}
        for state_idx, state in enumerate(states):
            actions = _sample_action_sequences(spec, state, candidates, seed + 1000 + state_idx)
            utils = _utilities(spec, state, actions, seed + 2000 + state_idx)
            scores = scorer_fn(state, actions, state_idx)
            curve = evaluate_pool(scores, utils, n_values=N_VALUES, mc_trials=mc_trials, seed=seed + state_idx * 19)
            all_scores.append(scores)
            all_utils.append(utils)
            for n in N_VALUES:
                exact_real_by_n[n].append(curve[n]["exact_selected_real"])
                exact_score_by_n[n].append(curve[n]["exact_selected_score"])
                mc_real_by_n[n].append(curve[n]["mc_selected_real_mean"])
                mc_score_by_n[n].append(curve[n]["mc_selected_score_mean"])
        scores_concat = np.concatenate(all_scores)
        utils_concat = np.concatenate(all_utils)
        exact_real_curve = {n: float(np.mean(exact_real_by_n[n])) for n in N_VALUES}
        exact_score_curve = {n: float(np.mean(exact_score_by_n[n])) for n in N_VALUES}
        mc_real_curve = {n: float(np.mean(mc_real_by_n[n])) for n in N_VALUES}
        mc_score_curve = {n: float(np.mean(mc_score_by_n[n])) for n in N_VALUES}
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
        ordered_n = sorted(N_VALUES)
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
        for n in N_VALUES:
            real_mean, real_lo, real_hi = mean_ci(exact_real_by_n[n])
            score_mean, score_lo, score_hi = mean_ci(exact_score_by_n[n])
            rows.append(
                {
                    "benchmark_env": spec.name,
                    "experiment": f"gymnasium_{spec.name}",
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
            "tail_bottom_quartile_rate": false_positive["tail_bottom_quartile_rate"],
            "tail_bottom_quartile_enrichment": false_positive["tail_bottom_quartile_enrichment"],
            "deployment_gate": gate,
            "high_n_regret": regret,
            "stop_rule_n": stop_n,
            "exact_vs_mc_real_mae": mc_error["mae"],
            "exact_vs_mc_score_mae": mc_score_error["mae"],
        }
    return rows, summaries


def _plot(path: Path, aggregate_csv: Path) -> None:
    import pandas as pd

    df = pd.read_csv(aggregate_csv)
    real_col = "exact_selected_real_mean"
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    for ax, (experiment, group) in zip(axes, df.groupby("experiment")):
        for scorer in [
            "lossy_proxy_latent",
            "tail_calibrated_lossy_proxy",
            "safe_tail_calibrated_gym_no_value",
            "safe_tail_calibrated_gym",
            "value_shaped_proxy",
            "oracle_real_utility",
        ]:
            scorer_group = group[group["scorer"] == scorer].sort_values("N")
            if scorer_group.empty:
                continue
            ax.plot(scorer_group["N"], scorer_group[real_col], marker="o", label=scorer)
        ax.set_xscale("log", base=2)
        ax.set_title(experiment.replace("gymnasium_", ""))
        ax.set_xlabel("N")
        ax.set_ylabel("Exact selected real return")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Figure 29: guarded Gymnasium classic-control benchmark")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--states", type=int, default=16)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--pilot-states", type=int, default=8)
    parser.add_argument("--pilot-candidates", type=int, default=96)
    parser.add_argument("--mc-trials", type=int, default=800)
    parser.add_argument("--require-gymnasium", action="store_true")
    args = parser.parse_args()

    out = results_dir()
    if not gymnasium_available():
        payload = {
            "experiment": "gymnasium_latent_benchmark",
            "dependency_available": False,
            "skipped": True,
            "reason": "Install the optional benchmark extra: pip install -e .[benchmark]",
        }
        write_json(out / "gymnasium_latent_benchmark_summary.json", payload)
        if args.require_gymnasium:
            raise SystemExit(2)
        return

    rows = []
    summaries = {}
    for spec in BENCHMARK_SPECS:
        env_summaries = {}
        for seed in parse_seeds(args.seeds):
            ordinary, tail, safe_no_value, safe_value = _fit_calibrators(
                spec, seed, args.pilot_states, args.pilot_candidates
            )
            scorers = {
                "lossy_proxy_latent": lambda state, actions, i, sp=spec: benchmark_proxy_scores(sp, state, actions),
                "calibrated_lossy_proxy": lambda state, actions, i, sp=spec, w=ordinary: apply_calibrated_linear_score(
                    benchmark_calibration_features(sp, state, actions, benchmark_proxy_scores(sp, state, actions)), w
                ),
                "tail_calibrated_lossy_proxy": lambda state, actions, i, sp=spec, w=tail: apply_calibrated_linear_score(
                    benchmark_calibration_features(sp, state, actions, benchmark_proxy_scores(sp, state, actions)), w
                ),
                "safe_tail_calibrated_gym_no_value": lambda state, actions, i, sp=spec, sm=safe_no_value: apply_risk_sensitive_tail_score(
                    benchmark_calibration_features(sp, state, actions, benchmark_proxy_scores(sp, state, actions)),
                    sm,
                ),
                "safe_tail_calibrated_gym": lambda state, actions, i, sp=spec, sm=safe_value: apply_risk_sensitive_tail_score(
                    benchmark_calibration_features(
                        sp,
                        state,
                        actions,
                        benchmark_proxy_scores(sp, state, actions),
                        value_scores=value_shaped_proxy_scores(sp, state, actions),
                    ),
                    sm,
                ),
                "value_shaped_proxy": lambda state, actions, i, sp=spec: value_shaped_proxy_scores(sp, state, actions),
                "oracle_real_utility": lambda state, actions, i, sp=spec, seed=seed: _utilities(sp, state, actions, seed + 3000 + i),
            }
            seed_rows, seed_summary = _evaluate_benchmark(
                spec,
                seed,
                args.states,
                args.candidates,
                scorers,
                mc_trials=args.mc_trials,
            )
            rows.extend(seed_rows)
            env_summaries[str(seed)] = seed_summary
        summaries[spec.name] = env_summaries

    curves = out / "tables" / "gymnasium_latent_benchmark_curves.csv"
    aggregate = out / "tables" / "gymnasium_latent_benchmark_aggregate.csv"
    figure = out / "figures" / "fig29_gymnasium_latent_benchmark.png"
    write_csv(curves, rows)
    write_csv(aggregate, aggregate_seed_rows(rows))
    _plot(figure, aggregate)

    nmax = str(max(N_VALUES))
    env_support = {}
    for env_name, env_seeds in summaries.items():
        risk_count = 0
        no_value_repair_count = 0
        value_repair_count = 0
        exact_ok_count = 0
        for seed_summary in env_seeds.values():
            raw = seed_summary["lossy_proxy_latent"]
            no_value = seed_summary["safe_tail_calibrated_gym_no_value"]
            value = seed_summary["safe_tail_calibrated_gym"]
            raw_n1 = raw["exact_real_curve"][str(min(N_VALUES))]
            raw_nmax = raw["exact_real_curve"][nmax]
            raw_score_gain = raw["exact_score_curve"][nmax] - raw["exact_score_curve"][str(min(N_VALUES))]
            risk_count += int(
                raw_score_gain > 0.0
                and (raw_nmax < raw_n1 - 0.02 or raw["tail_bottom_quartile_enrichment"] > 1.05)
                and raw["high_n_regret"] > 0.05
            )
            no_value_repair_count += int(no_value["exact_real_curve"][nmax] > raw_nmax + 0.02)
            value_repair_count += int(value["exact_real_curve"][nmax] > raw_nmax + 0.02)
            exact_ok_count += int(raw["exact_vs_mc_real_mae"] <= 1.0 and value["exact_vs_mc_real_mae"] <= 1.0)
        seed_count = len(env_seeds)
        env_support[env_name] = {
            "seed_count": seed_count,
            "risk_seed_count": risk_count,
            "safe_no_value_repair_seed_count": no_value_repair_count,
            "safe_value_repair_seed_count": value_repair_count,
            "exact_law_seed_count": exact_ok_count,
            "passes_guard": bool(
                risk_count >= max(1, seed_count // 2)
                and no_value_repair_count >= max(1, seed_count // 2)
                and value_repair_count >= max(1, seed_count // 2)
                and exact_ok_count == seed_count
            ),
        }

    write_json(
        out / "gymnasium_latent_benchmark_summary.json",
        {
            "experiment": "gymnasium_latent_benchmark",
            "dependency_available": True,
            "gymnasium_version": getattr(gym, "__version__", ""),
            "env_ids": [spec.env_id for spec in BENCHMARK_SPECS],
            "classic_control_only": True,
            "curves_csv": str(curves.relative_to(out.parent)),
            "aggregate_csv": str(aggregate.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "seeds": parse_seeds(args.seeds),
            "states": int(args.states),
            "candidates": int(args.candidates),
            "pilot_states": int(args.pilot_states),
            "repairs_use_eval_real_utilities": False,
            "real_utility": "actual Gymnasium rollout return over the candidate action sequence",
            "claim_boundary": "Classic-control external validation only; no robotics, Fetch, Meta-World, or real-robot validation.",
            "env_support": env_support,
            "benchmark_guard_passed": all(item["passes_guard"] for item in env_support.values()),
            "scorers": {
                "lossy_proxy_latent": "task proxy that omits key state/control information",
                "safe_tail_calibrated_gym_no_value": "pilot-label selected-tail safe scorer without value-shaped feature",
                "safe_tail_calibrated_gym": "pilot-label selected-tail safe scorer with value-shaped proxy channel",
                "value_shaped_proxy": "task-aware analytic proxy, not actual rollout return",
                "oracle_real_utility": "actual rollout return scorer for upper-bound comparison",
            },
        },
    )


if __name__ == "__main__":
    main()
