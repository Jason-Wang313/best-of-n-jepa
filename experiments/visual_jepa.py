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
from latent_best_of_n.envs import ToyState
from latent_best_of_n.latent_models import LinearJEPAModel, action_features
from latent_best_of_n.plotting import plot_curves, plot_hallucination, plot_repair_comparison, plot_tail_diagnostics
from latent_best_of_n.scorers import (
    apply_calibrated_linear_score,
    calibration_features,
    controlled_latent_scores,
    fit_calibrated_linear_score,
    fit_weighted_calibrated_linear_score,
    oracle_scores,
    random_scores,
    real_utilities,
    state_space_planner_scores,
    tail_aware_calibration_features,
    tail_aware_sample_weights,
)
from latent_best_of_n.selection import N_VALUES, aggregate_seed_rows

from experiments._common import evaluate_scorer_family, parse_seeds, results_dir, write_csv, write_json


def _grid(grid: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-1.35, 1.35, int(grid))
    ys = np.linspace(-1.35, 1.35, int(grid))
    return np.meshgrid(xs, ys)


def _blob(pos: np.ndarray, grid: int, sigma: float = 0.16) -> np.ndarray:
    xx, yy = _grid(grid)
    raw = np.exp(-((xx - float(pos[0])) ** 2 + (yy - float(pos[1])) ** 2) / (2.0 * sigma**2))
    total = float(np.sum(raw))
    return raw / max(total, 1e-12)


def visual_observe(env: LatentPointEnv, state: ToyState | np.ndarray, grid: int = 12) -> np.ndarray:
    """Flatten a tiny visual observation with agent, goal, and decoy channels."""

    arr = state.as_array() if isinstance(state, ToyState) else np.asarray(state, dtype=float)
    agent = _blob(arr[:2], grid)
    goal = _blob(env.goal, grid)
    decoy = _blob(env.decoy, grid)
    # The observation is intentionally visual and mode-hidden. The decoy channel
    # is a plausible semantic/visual shortcut that can dominate latent matching.
    image = np.stack([agent, 0.45 * goal, 0.85 * decoy], axis=0)
    return image.reshape(-1).astype(float)


def visual_target_projection(env: LatentPointEnv, grid: int = 12) -> np.ndarray:
    """Fixed target encoder for flattened visual observations."""

    xx, yy = _grid(grid)
    n = int(grid) * int(grid)
    projection = np.zeros((3 * n, 4), dtype=float)
    agent = slice(0, n)
    decoy_kernel = _blob(env.decoy, grid).reshape(-1)
    goal_kernel = _blob(env.goal, grid).reshape(-1)
    projection[agent, 0] = xx.reshape(-1)
    projection[agent, 1] = yy.reshape(-1)
    projection[agent, 2] = 2.8 * decoy_kernel
    projection[agent, 3] = 0.6 * goal_kernel
    return projection


def visual_dataset(
    env: LatentPointEnv,
    states: int,
    candidates: int,
    seed: int,
    grid: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs_rows = []
    action_rows = []
    future_rows = []
    utilities = []
    for state_idx, state in enumerate(env.sample_states(states, seed)):
        actions = env.sample_action_sequences(state, candidates, seed + 37 * state_idx)
        obs = visual_observe(env, state, grid=grid)
        for action_seq in actions:
            final, _ = env.rollout(state, action_seq)
            obs_rows.append(obs)
            action_rows.append(action_seq)
            future_rows.append(visual_observe(env, final, grid=grid))
            utilities.append(env.real_utility(state, action_seq))
    return (
        np.asarray(obs_rows, dtype=float),
        np.asarray(action_rows, dtype=float),
        np.asarray(future_rows, dtype=float),
        np.asarray(utilities, dtype=float),
    )


def visual_scores(
    model: LinearJEPAModel,
    env: LatentPointEnv,
    state: ToyState | np.ndarray,
    actions: np.ndarray,
    grid: int,
    target: str,
) -> np.ndarray:
    obs = visual_observe(env, state, grid=grid)
    obs_batch = np.repeat(obs[None, :], actions.shape[0], axis=0)
    if target == "decoy":
        target_state = ToyState(float(env.decoy[0]), float(env.decoy[1]), 0, 0.0)
    elif target == "goal":
        target_state = ToyState(float(env.goal[0]), float(env.goal[1]), 0, 0.0)
    else:
        raise ValueError(f"unknown target: {target}")
    target_obs = visual_observe(env, target_state, grid=grid)
    return model.latent_scores(obs_batch, actions, target_obs)


def fit_visual_calibrator(
    model: LinearJEPAModel,
    env: LatentPointEnv,
    seed: int,
    states: int,
    candidates: int,
    grid: int,
    tail_aware: bool,
) -> np.ndarray:
    feature_rows = []
    utility_rows = []
    weight_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 271)):
        actions = env.sample_action_sequences(state, candidates, seed + 7000 + idx)
        latent = visual_scores(model, env, state, actions, grid=grid, target="decoy")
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
    parser.add_argument("--epochs", type=int, default=90)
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
        "learned_action_conditioned_predictor": True,
        "predictive_target_embedding": True,
        "latent_space_prediction_and_scoring": True,
        "raw_reconstruction_main_objective": False,
    }

    for seed in parse_seeds(args.seeds):
        train_obs, train_actions, train_future, _ = visual_dataset(
            env, args.train_states, args.train_candidates, seed=seed + 1500, grid=args.grid
        )
        val_obs, val_actions, val_future, _ = visual_dataset(
            env, args.val_states, args.train_candidates, seed=seed + 1700, grid=args.grid
        )
        model = LinearJEPAModel(
            obs_dim=train_obs.shape[1],
            action_feat_dim=action_features(train_actions[:1]).shape[1],
            latent_dim=4,
            seed=seed + 101,
            target_projection=visual_target_projection(env, grid=args.grid),
        )
        initial_val_loss = model.loss(val_obs, val_actions, val_future)
        history = model.train(
            train_obs,
            train_actions,
            train_future,
            epochs=args.epochs,
            lr=0.018,
            batch_size=192,
            seed=seed + 31,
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
                }
            )

        cal_weights = fit_visual_calibrator(
            model, env, seed, args.pilot_states, args.pilot_candidates, args.grid, tail_aware=False
        )
        tail_weights = fit_visual_calibrator(
            model, env, seed, args.pilot_states, args.pilot_candidates, args.grid, tail_aware=True
        )
        scorers = {
            "random": lambda e, s, a, i, seed=seed: random_scores(seed + i * 23, len(a)),
            "visual_jepa_latent": lambda e, s, a, i, m=model, g=args.grid: visual_scores(
                m, e, s, a, grid=g, target="decoy"
            ),
            "visual_goal_latent": lambda e, s, a, i, m=model, g=args.grid: visual_scores(
                m, e, s, a, grid=g, target="goal"
            ),
            "calibrated_visual_jepa": lambda e, s, a, i, m=model, w=cal_weights, g=args.grid: apply_calibrated_linear_score(
                calibration_features(e, s, a, visual_scores(m, e, s, a, grid=g, target="decoy")), w
            ),
            "tail_calibrated_visual_jepa": lambda e, s, a, i, m=model, w=tail_weights, g=args.grid: apply_calibrated_linear_score(
                tail_aware_calibration_features(e, s, a, visual_scores(m, e, s, a, grid=g, target="decoy")), w
            ),
            "value_shaped_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "value_shaped_latent"),
            "state_space_planner_baseline": lambda e, s, a, i: state_space_planner_scores(e, s, a),
            "oracle_real_utility": lambda e, s, a, i: oracle_scores(e, s, a),
        }
        seed_rows, seed_summary = evaluate_scorer_family(
            "visual_jepa_style_latent_planning",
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

    curves = out / "tables" / "visual_jepa_curves.csv"
    aggregate = out / "tables" / "visual_jepa_aggregate.csv"
    training_csv = out / "tables" / "visual_jepa_training.csv"
    figure = out / "figures" / "visual_jepa_curves.png"
    hallucination_figure = out / "figures" / "fig7_visual_jepa_tail_hallucination.png"
    repair_figure = out / "figures" / "fig8_visual_jepa_repair_comparison.png"
    tail_figure = out / "figures" / "fig9_visual_jepa_tail_diagnostics.png"

    write_csv(curves, rows)
    write_csv(aggregate, aggregate_seed_rows(rows))
    write_csv(training_csv, history_rows)
    plot_curves(aggregate, figure, "Visual JEPA-style latent planning")
    plot_hallucination(aggregate, hallucination_figure, "visual_jepa_latent", "Figure 7: visual JEPA latent tail hallucination")
    plot_repair_comparison(
        aggregate,
        repair_figure,
        [
            "random",
            "visual_jepa_latent",
            "calibrated_visual_jepa",
            "tail_calibrated_visual_jepa",
            "value_shaped_latent",
            "oracle_real_utility",
        ],
        "Figure 8: visual JEPA repair comparison",
    )
    plot_tail_diagnostics(aggregate, tail_figure, "Figure 9: visual JEPA tail diagnostics")

    nmax = str(max(N_VALUES))
    loss_count = 0
    cal_repair_count = 0
    tail_repair_count = 0
    for summary in summaries.values():
        loss_count += int(summary["loss_decreased"])
        raw = summary["scorers"]["visual_jepa_latent"]["exact_real_curve"][nmax]
        cal = summary["scorers"]["calibrated_visual_jepa"]["exact_real_curve"][nmax]
        tail = summary["scorers"]["tail_calibrated_visual_jepa"]["exact_real_curve"][nmax]
        cal_repair_count += int(cal > raw + 0.03)
        tail_repair_count += int(tail > raw + 0.03)

    write_json(
        out / "visual_jepa_summary.json",
        {
            "experiment": "visual_jepa_style_latent_planning",
            "label": "JEPA-style visual toy",
            "curves_csv": str(curves.relative_to(out.parent)),
            "aggregate_csv": str(aggregate.relative_to(out.parent)),
            "training_csv": str(training_csv.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "paper_figures": {
                "fig7_visual_hallucination": str(hallucination_figure.relative_to(out.parent)),
                "fig8_visual_repair": str(repair_figure.relative_to(out.parent)),
                "fig9_visual_tail_diagnostics": str(tail_figure.relative_to(out.parent)),
            },
            "seeds": sorted(int(s) for s in summaries),
            "grid": int(args.grid),
            "jepa_validity_checklist": checklist,
            "objective": "joint_embedding_prediction_from_flattened_visual_observations",
            "main_score": "negative_visual_target_embedding_energy",
            "shortcut_note": "Raw visual JEPA scoring compares predicted future embeddings to a decoy-centered visual target, testing visual shortcut rank distortion.",
            "no_raw_reconstruction_objective": True,
            "loss_decreased_seed_count": loss_count,
            "calibrated_repair_seed_count": cal_repair_count,
            "tail_calibrated_repair_seed_count": tail_repair_count,
        },
    )


if __name__ == "__main__":
    main()
