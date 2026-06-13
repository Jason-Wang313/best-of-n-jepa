from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from latent_jepa_shadow_audit.envs import LatentPointEnv
from latent_jepa_shadow_audit.plotting import plot_curves
from latent_jepa_shadow_audit.scorers import (
    apply_calibrated_linear_score,
    apply_risk_sensitive_tail_score,
    calibration_features,
    controlled_latent_scores,
    fit_calibrated_linear_score,
    fit_risk_sensitive_tail_scorer,
    fit_weighted_calibrated_linear_score,
    optimistic_multimodal_scores,
    real_utilities,
    safe_calibration_features,
    tail_aware_calibration_features,
    tail_aware_sample_weights,
)
from latent_jepa_shadow_audit.selection import N_VALUES, aggregate_seed_rows

from experiments._common import evaluate_scorer_family, parse_seeds, results_dir, write_csv, write_json


def fit_multimodal_calibrator(env: LatentPointEnv, seed: int, states: int, candidates: int, tail_aware: bool = False):
    feature_rows = []
    utility_rows = []
    weight_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 441)):
        actions = env.sample_action_sequences(state, candidates, seed + 6000 + idx)
        latent = optimistic_multimodal_scores(env, state, actions)
        utilities = real_utilities(env, state, actions)
        if tail_aware:
            feature_rows.append(tail_aware_calibration_features(env, state, actions, latent))
            weight_rows.append(tail_aware_sample_weights(latent, utilities, tail_fraction=0.25))
        else:
            feature_rows.append(calibration_features(env, state, actions, latent))
        utility_rows.append(utilities)
    features = np.vstack(feature_rows)
    utilities = np.concatenate(utility_rows)
    if tail_aware:
        return fit_weighted_calibrated_linear_score(features, utilities, np.concatenate(weight_rows), ridge=5e-2)
    return fit_calibrated_linear_score(features, utilities, ridge=1e-2)


def fit_safe_multimodal_calibrator(env: LatentPointEnv, seed: int, states: int, candidates: int):
    feature_rows = []
    utility_rows = []
    latent_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 551)):
        actions = env.sample_action_sequences(state, candidates, seed + 7000 + idx)
        latent = optimistic_multimodal_scores(env, state, actions)
        utilities = real_utilities(env, state, actions)
        value = controlled_latent_scores(env, state, actions, "value_shaped_latent")
        feature_rows.append(safe_calibration_features(env, state, actions, latent, value_scores=value))
        utility_rows.append(utilities)
        latent_rows.append(latent)
    return fit_risk_sensitive_tail_scorer(
        np.vstack(feature_rows),
        np.concatenate(utility_rows),
        np.concatenate(latent_rows),
        ensemble_size=16,
        beta=1.0,
        gamma=1.0,
        tail_fraction=0.25,
        seed=seed + 1011,
        ridge=5e-2,
        value_channel=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--states", type=int, default=24)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--mc-trials", type=int, default=1200)
    args = parser.parse_args()

    env = LatentPointEnv(horizon=6)

    rows = []
    summaries = {}
    for seed in parse_seeds(args.seeds):
        pilot_states = max(4, args.states // 3)
        pilot_candidates = max(48, args.candidates // 2)
        weights = fit_multimodal_calibrator(env, seed, pilot_states, pilot_candidates, tail_aware=False)
        tail_weights = fit_multimodal_calibrator(env, seed, pilot_states, pilot_candidates, tail_aware=True)
        safe_model = fit_safe_multimodal_calibrator(env, seed, pilot_states, pilot_candidates)
        scorers = {
            "collapsed_optimistic_latent": lambda e, s, a, i: optimistic_multimodal_scores(e, s, a),
            "calibrated_multimodal_latent": lambda e, s, a, i, w=weights: apply_calibrated_linear_score(
                calibration_features(e, s, a, optimistic_multimodal_scores(e, s, a)), w
            ),
            "tail_calibrated_multimodal_latent": lambda e, s, a, i, w=tail_weights: apply_calibrated_linear_score(
                tail_aware_calibration_features(e, s, a, optimistic_multimodal_scores(e, s, a)), w
            ),
            "uncertainty_calibrated_multimodal_latent": lambda e, s, a, i, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    optimistic_multimodal_scores(e, s, a),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
                beta=1.0,
                gamma=0.0,
            ),
            "fp_penalized_multimodal_latent": lambda e, s, a, i, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    optimistic_multimodal_scores(e, s, a),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
                beta=0.0,
                gamma=1.0,
            ),
            "safe_tail_calibrated_multimodal_latent": lambda e, s, a, i, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    optimistic_multimodal_scores(e, s, a),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
            ),
            "mode_preserving_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "good_latent"),
            "value_shaped_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "value_shaped_latent"),
        }
        seed_rows, seed_summary = evaluate_scorer_family(
            "multimodal_latent_futures",
            env,
            seed,
            args.states,
            args.candidates,
            scorers,
            n_values=N_VALUES,
            mc_trials=args.mc_trials,
        )
        rows.extend(seed_rows)
        summaries[str(seed)] = seed_summary

    out = results_dir()
    curves = out / "tables" / "multimodal_latent_curves.csv"
    aggregate = out / "tables" / "multimodal_latent_aggregate.csv"
    figure = out / "figures" / "multimodal_latent_curves.png"
    write_csv(curves, rows)
    write_csv(aggregate, aggregate_seed_rows(rows))
    plot_curves(aggregate, figure, "Multimodal latent futures")

    risk_records = []
    for summary in summaries.values():
        collapsed = summary["collapsed_optimistic_latent"]
        preserving = summary["mode_preserving_latent"]
        nmax = str(max(N_VALUES))
        high_n_gap = preserving["exact_real_curve"][nmax] - collapsed["exact_real_curve"][nmax]
        risk_records.append(
            {
                "tail_rank_correlation": collapsed["tail_rank_correlation"],
                "high_n_gap_to_mode_preserving": high_n_gap,
                "deployment_gate": collapsed["deployment_gate"],
                "risk_detected": bool(
                    collapsed["latent_tail_hallucination"]
                    or collapsed["deployment_gate"] in {"block_high_n", "collect_pilot_labels"}
                    or collapsed["tail_rank_correlation"] < 0.15
                    or high_n_gap > 0.20
                ),
            }
        )
    high_n_bad = any(item["risk_detected"] for item in risk_records)
    write_json(
        out / "multimodal_latent_summary.json",
        {
            "experiment": "multimodal_latent_futures",
            "label": "controlled latent-planning toy",
            "curves_csv": str(curves.relative_to(out.parent)),
            "aggregate_csv": str(aggregate.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "seeds": sorted(int(s) for s in summaries),
            "collapsed_optimistic_high_n_risk_detected": bool(high_n_bad),
            "risk_records": risk_records,
        },
    )


if __name__ == "__main__":
    main()
