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

from latent_best_of_n.envs import LatentPointEnv
from latent_best_of_n.plotting import plot_curves
from latent_best_of_n.scorers import (
    apply_calibrated_linear_score,
    calibration_features,
    controlled_latent_scores,
    energy_compatibility_scores,
    fit_calibrated_linear_score,
    oracle_scores,
    random_scores,
    real_utilities,
    state_space_planner_scores,
)
from latent_best_of_n.selection import N_VALUES, aggregate_seed_rows

from experiments._common import evaluate_scorer_family, parse_seeds, results_dir, write_csv, write_json


def fit_pilot_calibrator(env: LatentPointEnv, seed: int, states: int, candidates: int) -> np.ndarray:
    feature_rows = []
    utility_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 77)):
        actions = env.sample_action_sequences(state, candidates, seed + 3000 + idx)
        latent = controlled_latent_scores(env, state, actions, "lossy_latent")
        feature_rows.append(calibration_features(env, state, actions, latent))
        utility_rows.append(real_utilities(env, state, actions))
    return fit_calibrated_linear_score(np.vstack(feature_rows), np.concatenate(utility_rows), ridge=1e-2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--states", type=int, default=24)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--pilot-states", type=int, default=8)
    parser.add_argument("--pilot-candidates", type=int, default=96)
    parser.add_argument("--mc-trials", type=int, default=1200)
    args = parser.parse_args()

    env = LatentPointEnv(horizon=6)
    rows = []
    summaries = {}
    for seed in parse_seeds(args.seeds):
        weights = fit_pilot_calibrator(env, seed, args.pilot_states, args.pilot_candidates)
        scorers = {
            "random": lambda e, s, a, i, seed=seed: random_scores(seed + i * 13, len(a)),
            "oracle_real_utility": lambda e, s, a, i: oracle_scores(e, s, a),
            "state_space_planner_baseline": lambda e, s, a, i: state_space_planner_scores(e, s, a),
            "jepa_latent_distance": lambda e, s, a, i: controlled_latent_scores(e, s, a, "lossy_latent"),
            "energy_compatibility": lambda e, s, a, i: energy_compatibility_scores(e, s, a),
            "value_shaped_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "value_shaped_latent"),
            "calibrated_latent": lambda e, s, a, i, w=weights: apply_calibrated_linear_score(
                calibration_features(e, s, a, controlled_latent_scores(e, s, a, "lossy_latent")), w
            ),
        }
        seed_rows, seed_summary = evaluate_scorer_family(
            "representation_space_planning_comparison",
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
    curves = out / "tables" / "representation_comparison_curves.csv"
    aggregate = out / "tables" / "representation_comparison_aggregate.csv"
    figure = out / "figures" / "representation_comparison_curves.png"
    write_csv(curves, rows)
    write_csv(aggregate, aggregate_seed_rows(rows))
    plot_curves(aggregate, figure, "Representation-space planning comparison")

    nmax = str(max(N_VALUES))
    repair_count = 0
    for summary in summaries.values():
        bad = summary["jepa_latent_distance"]["exact_real_curve"][nmax]
        repaired = max(
            summary["value_shaped_latent"]["exact_real_curve"][nmax],
            summary["calibrated_latent"]["exact_real_curve"][nmax],
        )
        repair_count += int(repaired > bad + 0.05)

    write_json(
        out / "representation_comparison_summary.json",
        {
            "experiment": "representation_space_planning_comparison",
            "label": "controlled latent-planning toy",
            "curves_csv": str(curves.relative_to(out.parent)),
            "aggregate_csv": str(aggregate.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "seeds": sorted(int(s) for s in summaries),
            "repair_success_seed_count": repair_count,
            "repair_success": bool(repair_count >= max(1, len(summaries) // 2)),
            "baseline_name": "state_space_planner_baseline",
        },
    )


if __name__ == "__main__":
    main()
