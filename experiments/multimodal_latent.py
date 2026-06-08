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
from latent_best_of_n.plotting import plot_curves
from latent_best_of_n.scorers import controlled_latent_scores, optimistic_multimodal_scores
from latent_best_of_n.selection import N_VALUES, aggregate_seed_rows

from experiments._common import evaluate_scorer_family, parse_seeds, results_dir, write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--states", type=int, default=24)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--mc-trials", type=int, default=1200)
    args = parser.parse_args()

    env = LatentPointEnv(horizon=6)
    scorers = {
        "collapsed_optimistic_latent": lambda e, s, a, i: optimistic_multimodal_scores(e, s, a),
        "mode_preserving_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "good_latent"),
        "value_shaped_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "value_shaped_latent"),
    }

    rows = []
    summaries = {}
    for seed in parse_seeds(args.seeds):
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
