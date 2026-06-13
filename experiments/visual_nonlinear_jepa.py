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
from latent_jepa_shadow_audit.latent_models import NonlinearMLPJEPAModel, action_features
from latent_jepa_shadow_audit.plotting import plot_curves, plot_hallucination, plot_repair_comparison, plot_tail_diagnostics
from latent_jepa_shadow_audit.scorers import (
    apply_calibrated_linear_score,
    apply_risk_sensitive_tail_score,
    calibration_features,
    controlled_latent_scores,
    oracle_scores,
    random_scores,
    safe_calibration_features,
    safe_calibration_features_no_value,
    tail_aware_calibration_features,
)
from latent_jepa_shadow_audit.selection import N_VALUES, aggregate_seed_rows

from experiments._common import evaluate_scorer_family, parse_seeds, results_dir, write_csv, write_json
from experiments.visual_jepa import (
    fit_safe_visual_calibrator,
    fit_visual_calibrator,
    visual_dataset,
    visual_scores,
    visual_target_projection,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--grid", type=int, default=12)
    parser.add_argument("--train-states", type=int, default=30)
    parser.add_argument("--train-candidates", type=int, default=72)
    parser.add_argument("--val-states", type=int, default=10)
    parser.add_argument("--eval-states", type=int, default=16)
    parser.add_argument("--eval-candidates", type=int, default=96)
    parser.add_argument("--pilot-states", type=int, default=6)
    parser.add_argument("--pilot-candidates", type=int, default=72)
    parser.add_argument("--hidden-dim", type=int, default=18)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--mc-trials", type=int, default=500)
    args = parser.parse_args()

    env = LatentPointEnv(horizon=6)
    out = results_dir()
    rows = []
    history_rows = []
    summaries = {}
    checklist = {
        "visual_observations": True,
        "learned_latent_encoder": True,
        "nonlinear_encoder": True,
        "learned_action_conditioned_predictor": True,
        "predictive_target_embedding": True,
        "latent_space_prediction_and_scoring": True,
        "raw_reconstruction_main_objective": False,
    }

    for seed in parse_seeds(args.seeds):
        train_obs, train_actions, train_future, _ = visual_dataset(
            env, args.train_states, args.train_candidates, seed=seed + 2500, grid=args.grid
        )
        val_obs, val_actions, val_future, _ = visual_dataset(
            env, args.val_states, args.train_candidates, seed=seed + 2700, grid=args.grid
        )
        model = NonlinearMLPJEPAModel(
            obs_dim=train_obs.shape[1],
            action_feat_dim=action_features(train_actions[:1]).shape[1],
            latent_dim=4,
            hidden_dim=args.hidden_dim,
            seed=seed + 211,
            target_projection=visual_target_projection(env, grid=args.grid),
        )
        initial_val_loss = model.loss(val_obs, val_actions, val_future)
        history = model.train(
            train_obs,
            train_actions,
            train_future,
            epochs=args.epochs,
            lr=0.012,
            batch_size=192,
            seed=seed + 41,
        )
        final_val_loss = model.loss(val_obs, val_actions, val_future)
        for item in history:
            history_rows.append(
                {
                    "seed": seed,
                    "epoch": int(item["epoch"]),
                    "train_loss": float(item["loss"]),
                    "initial_val_loss": float(initial_val_loss),
                    "final_val_loss": float(final_val_loss),
                    "hidden_dim": int(args.hidden_dim),
                }
            )

        cal_weights = fit_visual_calibrator(
            model, env, seed, args.pilot_states, args.pilot_candidates, args.grid, tail_aware=False
        )
        tail_weights = fit_visual_calibrator(
            model, env, seed, args.pilot_states, args.pilot_candidates, args.grid, tail_aware=True
        )
        safe_no_value_model = fit_safe_visual_calibrator(
            model, env, seed, args.pilot_states, args.pilot_candidates, args.grid, value_channel=False
        )
        safe_model = fit_safe_visual_calibrator(
            model, env, seed, args.pilot_states, args.pilot_candidates, args.grid, value_channel=True
        )
        scorers = {
            "random": lambda e, s, a, i, seed=seed: random_scores(seed + i * 29, len(a)),
            "visual_nonlinear_jepa_latent": lambda e, s, a, i, m=model, g=args.grid: visual_scores(
                m, e, s, a, grid=g, target="decoy"
            ),
            "visual_nonlinear_goal_latent": lambda e, s, a, i, m=model, g=args.grid: visual_scores(
                m, e, s, a, grid=g, target="goal"
            ),
            "calibrated_visual_nonlinear_jepa": lambda e, s, a, i, m=model, w=cal_weights, g=args.grid: apply_calibrated_linear_score(
                calibration_features(e, s, a, visual_scores(m, e, s, a, grid=g, target="decoy")), w
            ),
            "tail_calibrated_visual_nonlinear_jepa": lambda e, s, a, i, m=model, w=tail_weights, g=args.grid: apply_calibrated_linear_score(
                tail_aware_calibration_features(e, s, a, visual_scores(m, e, s, a, grid=g, target="decoy")), w
            ),
            "safe_tail_calibrated_visual_nonlinear_jepa_no_value": lambda e, s, a, i, m=model, sm=safe_no_value_model, g=args.grid: apply_risk_sensitive_tail_score(
                safe_calibration_features_no_value(e, s, a, visual_scores(m, e, s, a, grid=g, target="decoy")),
                sm,
            ),
            "safe_tail_calibrated_visual_nonlinear_jepa": lambda e, s, a, i, m=model, sm=safe_model, g=args.grid: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    visual_scores(m, e, s, a, grid=g, target="decoy"),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
            ),
            "value_shaped_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "value_shaped_latent"),
            "oracle_real_utility": lambda e, s, a, i: oracle_scores(e, s, a),
        }
        seed_rows, seed_summary = evaluate_scorer_family(
            "visual_nonlinear_jepa_style_latent_planning",
            env,
            seed,
            args.eval_states,
            args.eval_candidates,
            scorers,
            n_values=N_VALUES,
            mc_trials=args.mc_trials,
        )
        rows.extend(seed_rows)
        summaries[str(seed)] = {
            "initial_val_loss": float(initial_val_loss),
            "final_val_loss": float(final_val_loss),
            "loss_decreased": bool(final_val_loss < initial_val_loss),
            "scorers": seed_summary,
        }

    curves = out / "tables" / "visual_nonlinear_jepa_curves.csv"
    aggregate = out / "tables" / "visual_nonlinear_jepa_aggregate.csv"
    training_csv = out / "tables" / "visual_nonlinear_jepa_training.csv"
    figure = out / "figures" / "visual_nonlinear_jepa_curves.png"
    hallucination_figure = out / "figures" / "fig26_visual_nonlinear_jepa_tail_hallucination.png"
    repair_figure = out / "figures" / "fig27_visual_nonlinear_jepa_repair_comparison.png"
    tail_figure = out / "figures" / "fig28_visual_nonlinear_jepa_tail_diagnostics.png"
    write_csv(curves, rows)
    write_csv(aggregate, aggregate_seed_rows(rows))
    write_csv(training_csv, history_rows)
    plot_curves(aggregate, figure, "Nonlinear visual JEPA-style latent planning")
    plot_hallucination(
        aggregate,
        hallucination_figure,
        "visual_nonlinear_jepa_latent",
        "Figure 26: nonlinear visual JEPA latent tail hallucination",
    )
    plot_repair_comparison(
        aggregate,
        repair_figure,
        [
            "random",
            "visual_nonlinear_jepa_latent",
            "calibrated_visual_nonlinear_jepa",
            "tail_calibrated_visual_nonlinear_jepa",
            "safe_tail_calibrated_visual_nonlinear_jepa_no_value",
            "safe_tail_calibrated_visual_nonlinear_jepa",
            "value_shaped_latent",
            "oracle_real_utility",
        ],
        "Figure 27: nonlinear visual JEPA repair comparison",
    )
    plot_tail_diagnostics(aggregate, tail_figure, "Figure 28: nonlinear visual JEPA tail diagnostics")

    nmax = str(max(N_VALUES))
    loss_count = 0
    safe_no_value_repair_count = 0
    safe_repair_count = 0
    for summary in summaries.values():
        loss_count += int(summary["loss_decreased"])
        raw = summary["scorers"]["visual_nonlinear_jepa_latent"]["exact_real_curve"][nmax]
        safe_no_value = summary["scorers"]["safe_tail_calibrated_visual_nonlinear_jepa_no_value"]["exact_real_curve"][nmax]
        safe = summary["scorers"]["safe_tail_calibrated_visual_nonlinear_jepa"]["exact_real_curve"][nmax]
        safe_no_value_repair_count += int(safe_no_value > raw + 0.03)
        safe_repair_count += int(safe > raw + 0.03)

    write_json(
        out / "visual_nonlinear_jepa_summary.json",
        {
            "experiment": "visual_nonlinear_jepa_style_latent_planning",
            "label": "nonlinear JEPA-style visual toy",
            "curves_csv": str(curves.relative_to(out.parent)),
            "aggregate_csv": str(aggregate.relative_to(out.parent)),
            "training_csv": str(training_csv.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "paper_figures": {
                "fig26_hallucination": str(hallucination_figure.relative_to(out.parent)),
                "fig27_repair": str(repair_figure.relative_to(out.parent)),
                "fig28_tail_diagnostics": str(tail_figure.relative_to(out.parent)),
            },
            "seeds": sorted(int(s) for s in summaries),
            "grid": int(args.grid),
            "hidden_dim": int(args.hidden_dim),
            "jepa_validity_checklist": checklist,
            "objective": "joint_embedding_prediction_from_visual_observations_with_one_hidden_layer_encoder",
            "main_score": "negative_visual_target_embedding_energy",
            "shortcut_note": "The raw nonlinear visual JEPA scorer compares predicted future embeddings to a decoy-centered visual target.",
            "no_raw_reconstruction_objective": True,
            "loss_decreased_seed_count": loss_count,
            "safe_tail_calibrated_no_value_repair_seed_count": safe_no_value_repair_count,
            "safe_tail_calibrated_repair_seed_count": safe_repair_count,
            "safe_scorers": {
                "safe_tail_calibrated_visual_nonlinear_jepa_no_value": {
                    "uses_eval_real_utilities": False,
                    "value_channel": False,
                    "feature_family": "tail_aware_no_value",
                },
                "safe_tail_calibrated_visual_nonlinear_jepa": {
                    "uses_eval_real_utilities": False,
                    "value_channel": "value_shaped_latent_feature",
                },
            },
        },
    )


if __name__ == "__main__":
    main()
