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

from latent_best_of_n.envs import LatentPointEnv
import numpy as np

from latent_best_of_n.plotting import plot_curves
from latent_best_of_n.scorers import (
    apply_calibrated_linear_score,
    calibration_features,
    controlled_latent_scores,
    fit_calibrated_linear_score,
    real_utilities,
)
from latent_best_of_n.selection import N_VALUES, aggregate_seed_rows

from experiments._common import (
    evaluate_scorer_family,
    parse_seeds,
    results_dir,
    summarize_failure_and_repair,
    write_csv,
    write_json,
)


def fit_shortcut_calibrator(env: LatentPointEnv, seed: int, states: int, candidates: int) -> np.ndarray:
    feature_rows = []
    utility_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 222)):
        actions = env.sample_action_sequences(state, candidates, seed + 5000 + idx)
        shortcut = controlled_latent_scores(env, state, actions, "shortcut_latent")
        feature_rows.append(calibration_features(env, state, actions, shortcut))
        utility_rows.append(real_utilities(env, state, actions))
    return fit_calibrated_linear_score(np.vstack(feature_rows), np.concatenate(utility_rows), ridge=1e-2)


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
        scorers = {
            "good_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "good_latent"),
            "lossy_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "lossy_latent"),
            "shortcut_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "shortcut_latent"),
            "calibrated_shortcut_latent": lambda e, s, a, i, w=weights: apply_calibrated_linear_score(
                calibration_features(e, s, a, controlled_latent_scores(e, s, a, "shortcut_latent")), w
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
    for scorer in ["good_latent", "lossy_latent", "shortcut_latent", "calibrated_shortcut_latent", "value_shaped_latent"]:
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
