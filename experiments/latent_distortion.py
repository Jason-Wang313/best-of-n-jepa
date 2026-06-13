from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from latent_jepa_shadow_audit.envs import LatentPointEnv
import numpy as np

from latent_jepa_shadow_audit.plotting import plot_curves
from latent_jepa_shadow_audit.scorers import (
    apply_calibrated_linear_score,
    apply_risk_sensitive_tail_score,
    calibration_features,
    controlled_latent_scores,
    fit_calibrated_linear_score,
    fit_risk_sensitive_tail_scorer,
    fit_weighted_calibrated_linear_score,
    real_utilities,
    safe_calibration_features,
    tail_aware_calibration_features,
    tail_aware_sample_weights,
)
from latent_jepa_shadow_audit.selection import N_VALUES, aggregate_seed_rows

from experiments._common import (
    evaluate_scorer_family,
    parse_seeds,
    results_dir,
    summarize_failure_and_repair,
    write_csv,
    write_json,
)


def fit_shortcut_calibrator(env: LatentPointEnv, seed: int, states: int, candidates: int, tail_aware: bool = False) -> np.ndarray:
    feature_rows = []
    utility_rows = []
    weight_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 222)):
        actions = env.sample_action_sequences(state, candidates, seed + 5000 + idx)
        shortcut = controlled_latent_scores(env, state, actions, "shortcut_latent")
        utilities = real_utilities(env, state, actions)
        if tail_aware:
            feature_rows.append(tail_aware_calibration_features(env, state, actions, shortcut))
            weight_rows.append(tail_aware_sample_weights(shortcut, utilities, tail_fraction=0.25))
        else:
            feature_rows.append(calibration_features(env, state, actions, shortcut))
        utility_rows.append(utilities)
    features = np.vstack(feature_rows)
    utilities = np.concatenate(utility_rows)
    if tail_aware:
        return fit_weighted_calibrated_linear_score(features, utilities, np.concatenate(weight_rows), ridge=5e-2)
    return fit_calibrated_linear_score(features, utilities, ridge=1e-2)


def fit_safe_shortcut_calibrator(env: LatentPointEnv, seed: int, states: int, candidates: int):
    feature_rows = []
    utility_rows = []
    latent_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 333)):
        actions = env.sample_action_sequences(state, candidates, seed + 6000 + idx)
        shortcut = controlled_latent_scores(env, state, actions, "shortcut_latent")
        utilities = real_utilities(env, state, actions)
        value = controlled_latent_scores(env, state, actions, "value_shaped_latent")
        feature_rows.append(safe_calibration_features(env, state, actions, shortcut, value_scores=value))
        utility_rows.append(utilities)
        latent_rows.append(shortcut)
    return fit_risk_sensitive_tail_scorer(
        np.vstack(feature_rows),
        np.concatenate(utility_rows),
        np.concatenate(latent_rows),
        ensemble_size=16,
        beta=1.0,
        gamma=1.0,
        tail_fraction=0.25,
        seed=seed + 811,
        ridge=5e-2,
        value_channel=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--states", type=int, default=24)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--mc-trials", type=int, default=1200)
    parser.add_argument("--horizon", type=int, default=6)
    args = parser.parse_args()

    env = LatentPointEnv(horizon=args.horizon)

    all_rows = []
    per_seed = {}
    for seed in parse_seeds(args.seeds):
        weights = fit_shortcut_calibrator(env, seed, max(4, args.states // 3), max(48, args.candidates // 2))
        tail_weights = fit_shortcut_calibrator(
            env, seed, max(4, args.states // 3), max(48, args.candidates // 2), tail_aware=True
        )
        safe_model = fit_safe_shortcut_calibrator(env, seed, max(4, args.states // 3), max(48, args.candidates // 2))
        scorers = {
            "good_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "good_latent"),
            "lossy_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "lossy_latent"),
            "shortcut_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "shortcut_latent"),
            "calibrated_shortcut_latent": lambda e, s, a, i, w=weights: apply_calibrated_linear_score(
                calibration_features(e, s, a, controlled_latent_scores(e, s, a, "shortcut_latent")), w
            ),
            "tail_calibrated_shortcut_latent": lambda e, s, a, i, w=tail_weights: apply_calibrated_linear_score(
                tail_aware_calibration_features(e, s, a, controlled_latent_scores(e, s, a, "shortcut_latent")), w
            ),
            "uncertainty_calibrated_shortcut_latent": lambda e, s, a, i, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    controlled_latent_scores(e, s, a, "shortcut_latent"),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
                beta=1.0,
                gamma=0.0,
            ),
            "fp_penalized_shortcut_latent": lambda e, s, a, i, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    controlled_latent_scores(e, s, a, "shortcut_latent"),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
                beta=0.0,
                gamma=1.0,
            ),
            "safe_tail_calibrated_shortcut_latent": lambda e, s, a, i, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    controlled_latent_scores(e, s, a, "shortcut_latent"),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
            ),
            "value_shaped_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "value_shaped_latent"),
        }
        rows, summary = evaluate_scorer_family(
            "latent_bottleneck_distortion",
            env,
            seed,
            args.states,
            args.candidates,
            scorers,
            n_values=N_VALUES,
            mc_trials=args.mc_trials,
        )
        all_rows.extend(rows)
        per_seed[str(seed)] = summary

    out = results_dir()
    curves = out / "tables" / "latent_distortion_curves.csv"
    aggregate = out / "tables" / "latent_distortion_aggregate.csv"
    figure = out / "figures" / "latent_distortion_curves.png"
    write_csv(curves, all_rows)
    aggregate_rows = aggregate_seed_rows(all_rows)
    write_csv(aggregate, aggregate_rows)
    plot_curves(aggregate, figure, "Controlled latent bottleneck distortion")

    combined_summary = {}
    for scorer in [
        "good_latent",
        "lossy_latent",
        "shortcut_latent",
        "calibrated_shortcut_latent",
        "tail_calibrated_shortcut_latent",
        "safe_tail_calibrated_shortcut_latent",
        "value_shaped_latent",
    ]:
        combined_summary[scorer] = {
            "supported_by_seed_count": sum(1 for s in per_seed.values() if scorer in s),
            "mean_high_n_regret": float(
                sum(s[scorer]["high_n_regret"] for s in per_seed.values()) / max(1, len(per_seed))
            ),
            "any_tail_hallucination": any(s[scorer]["latent_tail_hallucination"] for s in per_seed.values()),
        }
    first_seed_summary = per_seed[sorted(per_seed, key=int)[0]]
    acceptance = summarize_failure_and_repair(first_seed_summary, "shortcut_latent", "value_shaped_latent")
    write_json(
        out / "latent_distortion_summary.json",
        {
            "experiment": "latent_bottleneck_distortion",
            "label": "controlled latent-planning toy",
            "curves_csv": str(curves.relative_to(out.parent)),
            "aggregate_csv": str(aggregate.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "seeds": sorted(int(s) for s in per_seed),
            "n_values": list(N_VALUES),
            "scorer_summary": combined_summary,
            "acceptance": acceptance,
        },
    )


if __name__ == "__main__":
    main()
