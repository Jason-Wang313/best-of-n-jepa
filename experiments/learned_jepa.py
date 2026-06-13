from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from latent_jepa_shadow_audit.envs import LatentPointEnv
from latent_jepa_shadow_audit.envs import ToyState
from latent_jepa_shadow_audit.latent_models import LinearJEPAModel, action_features
from latent_jepa_shadow_audit.plotting import (
    plot_curves,
    plot_exact_law_validation,
    plot_hallucination,
    plot_repair_comparison,
    plot_tail_diagnostics,
)
from latent_jepa_shadow_audit.scorers import (
    apply_calibrated_linear_score,
    apply_risk_sensitive_tail_score,
    calibration_features,
    controlled_latent_scores,
    fit_calibrated_linear_score,
    fit_risk_sensitive_tail_scorer,
    fit_weighted_calibrated_linear_score,
    oracle_scores,
    random_scores,
    real_utilities,
    safe_calibration_features,
    safe_calibration_features_no_value,
    state_space_planner_scores,
    tail_aware_calibration_features,
    tail_aware_sample_weights,
)
from latent_jepa_shadow_audit.diagnostics import (
    deployment_gate,
    high_n_regret,
    latent_tail_hallucination,
    rank_correlation,
    tail_rank_correlation,
)
from latent_jepa_shadow_audit.selection import N_VALUES, aggregate_seed_rows
from latent_jepa_shadow_audit.selection import mean_ci
from latent_jepa_shadow_audit.theorem import selected_score_top_score_finite, utility_top_score_finite

from experiments._common import evaluate_scorer_family, parse_seeds, results_dir, write_csv, write_json


def learned_scores(model: LinearJEPAModel, env: LatentPointEnv, state, actions: np.ndarray) -> np.ndarray:
    obs = env.observe(state, include_hidden=False)
    obs_batch = np.repeat(obs[None, :], actions.shape[0], axis=0)
    shortcut_task_obs = env.observe(ToyState(float(env.decoy[0]), float(env.decoy[1]), 0, 0.0), include_hidden=False)
    return model.latent_scores(obs_batch, actions, shortcut_task_obs)


def fit_learned_calibrator(
    model: LinearJEPAModel,
    env: LatentPointEnv,
    seed: int,
    states: int,
    candidates: int,
) -> np.ndarray:
    feature_rows = []
    utility_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 91)):
        actions = env.sample_action_sequences(state, candidates, seed + 4000 + idx)
        latent = learned_scores(model, env, state, actions)
        feature_rows.append(calibration_features(env, state, actions, latent))
        utility_rows.append(real_utilities(env, state, actions))
    return fit_calibrated_linear_score(np.vstack(feature_rows), np.concatenate(utility_rows), ridge=1e-2)


def fit_tail_aware_learned_calibrator(
    model: LinearJEPAModel,
    env: LatentPointEnv,
    seed: int,
    states: int,
    candidates: int,
) -> np.ndarray:
    feature_rows = []
    utility_rows = []
    weight_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 191)):
        actions = env.sample_action_sequences(state, candidates, seed + 5000 + idx)
        latent = learned_scores(model, env, state, actions)
        utilities = real_utilities(env, state, actions)
        feature_rows.append(tail_aware_calibration_features(env, state, actions, latent))
        utility_rows.append(utilities)
        weight_rows.append(tail_aware_sample_weights(latent, utilities, tail_fraction=0.25))
    return fit_weighted_calibrated_linear_score(
        np.vstack(feature_rows),
        np.concatenate(utility_rows),
        np.concatenate(weight_rows),
        ridge=5e-2,
    )


def fit_safe_learned_calibrator(
    model: LinearJEPAModel,
    env: LatentPointEnv,
    seed: int,
    states: int,
    candidates: int,
    value_channel: bool,
):
    feature_rows = []
    utility_rows = []
    latent_rows = []
    for idx, state in enumerate(env.sample_states(states, seed + 291)):
        actions = env.sample_action_sequences(state, candidates, seed + 6000 + idx)
        latent = learned_scores(model, env, state, actions)
        utilities = real_utilities(env, state, actions)
        if value_channel:
            value = controlled_latent_scores(env, state, actions, "value_shaped_latent")
            feature_rows.append(safe_calibration_features(env, state, actions, latent, value_scores=value))
        else:
            feature_rows.append(safe_calibration_features_no_value(env, state, actions, latent))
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
        seed=seed + 703,
        ridge=5e-2,
        value_channel=value_channel,
    )


def budget_values(raw: list[str] | None, pilot_states: int) -> list[int]:
    if raw:
        values = {max(1, int(item)) for token in raw for item in str(token).replace(",", " ").split()}
    else:
        values = {value for value in [1, 2, 4, 6, 8, 12] if value <= int(pilot_states)}
        values.add(int(pilot_states))
    return sorted(value for value in values if value <= int(pilot_states))


def evaluate_exact_budget_scorer(
    env: LatentPointEnv,
    seed: int,
    states_count: int,
    candidates: int,
    scorer_name: str,
    pilot_states: int,
    scorer_fn,
) -> list[dict]:
    states = env.sample_states(states_count, seed=seed)
    exact_real_by_n: dict[int, list[float]] = {n: [] for n in N_VALUES}
    exact_score_by_n: dict[int, list[float]] = {n: [] for n in N_VALUES}
    oracle_by_n: dict[int, list[float]] = {n: [] for n in N_VALUES}
    all_scores = []
    all_utils = []
    for state_idx, state in enumerate(states):
        actions = env.sample_action_sequences(state, candidates, seed + 1000 + state_idx)
        utils = real_utilities(env, state, actions)
        scores = scorer_fn(env, state, actions, state_idx)
        exact_real = utility_top_score_finite(scores, utils, N_VALUES)
        exact_score = selected_score_top_score_finite(scores, N_VALUES)
        oracle_real = utility_top_score_finite(utils, utils, N_VALUES)
        all_scores.append(scores)
        all_utils.append(utils)
        for n in N_VALUES:
            exact_real_by_n[n].append(exact_real[n])
            exact_score_by_n[n].append(exact_score[n])
            oracle_by_n[n].append(oracle_real[n])
    scores_concat = np.concatenate(all_scores)
    utils_concat = np.concatenate(all_utils)
    exact_real_curve = {n: float(np.mean(exact_real_by_n[n])) for n in N_VALUES}
    exact_score_curve = {n: float(np.mean(exact_score_by_n[n])) for n in N_VALUES}
    oracle_curve = {n: float(np.mean(oracle_by_n[n])) for n in N_VALUES}
    tail = latent_tail_hallucination(scores_concat, utils_concat)
    gate = deployment_gate(scores_concat, utils_concat, exact_real_curve, oracle_curve=oracle_curve)
    regret = high_n_regret(oracle_curve, exact_real_curve)
    rows = []
    for n in N_VALUES:
        real_mean, real_lo, real_hi = mean_ci(exact_real_by_n[n])
        score_mean, score_lo, score_hi = mean_ci(exact_score_by_n[n])
        rows.append(
            {
                "experiment": "learned_jepa_calibration_budget",
                "seed": seed,
                "pilot_states": int(pilot_states),
                "scorer": scorer_name,
                "N": int(n),
                "exact_selected_real": real_mean,
                "exact_selected_real_lo_states": real_lo,
                "exact_selected_real_hi_states": real_hi,
                "exact_selected_score": score_mean,
                "exact_selected_score_lo_states": score_lo,
                "exact_selected_score_hi_states": score_hi,
                "oracle_minus_scorer_exact_real": oracle_curve[n] - real_mean,
                "high_n_regret": regret,
                "rank_correlation": rank_correlation(scores_concat, utils_concat),
                "tail_rank_correlation": tail_rank_correlation(scores_concat, utils_concat),
                "latent_tail_real_gap": tail["latent_tail_real_gap"],
                "latent_tail_score_gap": tail["latent_tail_score_gap"],
                "top_score_tail_real_utility": tail["top_score_tail_real_utility"],
                "population_real_utility": tail["population_real_utility"],
                "deployment_gate": gate,
            }
        )
    return rows


def aggregate_budget_rows(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    keys = sorted({(r["experiment"], r["scorer"], int(r["pilot_states"]), int(r["N"])) for r in rows})
    out = []
    for experiment, scorer, pilot_states, n in keys:
        group = [
            r
            for r in rows
            if r["experiment"] == experiment
            and r["scorer"] == scorer
            and int(r["pilot_states"]) == pilot_states
            and int(r["N"]) == n
        ]
        row = {
            "experiment": experiment,
            "scorer": scorer,
            "pilot_states": pilot_states,
            "N": n,
            "num_seeds": len({r["seed"] for r in group}),
        }
        for metric in [
            "exact_selected_real",
            "exact_selected_score",
            "oracle_minus_scorer_exact_real",
            "high_n_regret",
            "rank_correlation",
            "tail_rank_correlation",
            "latent_tail_real_gap",
            "latent_tail_score_gap",
            "top_score_tail_real_utility",
            "population_real_utility",
        ]:
            vals = [float(r[metric]) for r in group if metric in r and np.isfinite(float(r[metric]))]
            if vals:
                mean, lo, hi = mean_ci(vals)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_lo"] = lo
                row[f"{metric}_hi"] = hi
        out.append(row)
    return out


def plot_budget_ablation(aggregate_rows: list[dict], out_path: Path) -> None:
    latest = [row for row in aggregate_rows if int(row["N"]) == max(N_VALUES)]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
    for scorer, label in [
        ("calibrated_learned_latent", "ordinary pilot calibration"),
        ("tail_calibrated_learned_latent", "tail-aware pilot calibration"),
        ("safe_tail_calibrated_learned_latent_no_value", "safe no-value scorer"),
        ("safe_tail_calibrated_learned_latent", "safe selected-tail scorer"),
    ]:
        group = sorted([row for row in latest if row["scorer"] == scorer], key=lambda x: x["pilot_states"])
        if not group:
            continue
        x = [row["pilot_states"] for row in group]
        y = [row["exact_selected_real_mean"] for row in group]
        lo = [row["exact_selected_real_mean"] - row["exact_selected_real_lo"] for row in group]
        hi = [row["exact_selected_real_hi"] - row["exact_selected_real_mean"] for row in group]
        ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=3, label=label)
    ax.set_xlabel("Pilot states with real-utility labels")
    ax.set_ylabel("Exact selected real utility at N=64")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle("Figure 6: pilot-label budget for learned JEPA repair")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--train-states", type=int, default=48)
    parser.add_argument("--train-candidates", type=int, default=96)
    parser.add_argument("--val-states", type=int, default=16)
    parser.add_argument("--eval-states", type=int, default=24)
    parser.add_argument("--eval-candidates", type=int, default=128)
    parser.add_argument("--pilot-states", type=int, default=12)
    parser.add_argument("--pilot-candidates", type=int, default=96)
    parser.add_argument("--pilot-budget-states", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--mc-trials", type=int, default=1200)
    args = parser.parse_args()

    env = LatentPointEnv(horizon=6)
    out = results_dir()
    rows = []
    budget_rows = []
    history_rows = []
    summaries = {}
    budgets = budget_values(args.pilot_budget_states, args.pilot_states)
    checklist = {
        "learned_latent_encoder": True,
        "learned_action_conditioned_predictor": True,
        "predictive_target_embedding": True,
        "latent_space_prediction_and_scoring": True,
        "raw_reconstruction_main_objective": False,
    }

    for seed in parse_seeds(args.seeds):
        train_obs, train_actions, train_future, _ = env.make_dataset(
            args.train_states, args.train_candidates, seed=seed + 500
        )
        val_obs, val_actions, val_future, _ = env.make_dataset(args.val_states, args.train_candidates, seed=seed + 700)
        model = LinearJEPAModel(
            obs_dim=train_obs.shape[1],
            action_feat_dim=action_features(train_actions[:1]).shape[1],
            latent_dim=4,
            seed=seed,
        )
        initial_val_loss = model.loss(val_obs, val_actions, val_future)
        history = model.train(
            train_obs,
            train_actions,
            train_future,
            epochs=args.epochs,
            lr=0.012,
            batch_size=192,
            seed=seed + 11,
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

        weights = fit_learned_calibrator(model, env, seed, args.pilot_states, args.pilot_candidates)
        tail_weights = fit_tail_aware_learned_calibrator(model, env, seed, args.pilot_states, args.pilot_candidates)
        safe_no_value_model = fit_safe_learned_calibrator(
            model, env, seed, args.pilot_states, args.pilot_candidates, value_channel=False
        )
        safe_model = fit_safe_learned_calibrator(
            model, env, seed, args.pilot_states, args.pilot_candidates, value_channel=True
        )
        scorers = {
            "random": lambda e, s, a, i, seed=seed: random_scores(seed + i * 19, len(a)),
            "learned_jepa_latent": lambda e, s, a, i, m=model: learned_scores(m, e, s, a),
            "calibrated_learned_latent": lambda e, s, a, i, m=model, w=weights: apply_calibrated_linear_score(
                calibration_features(e, s, a, learned_scores(m, e, s, a)), w
            ),
            "tail_calibrated_learned_latent": lambda e, s, a, i, m=model, w=tail_weights: apply_calibrated_linear_score(
                tail_aware_calibration_features(e, s, a, learned_scores(m, e, s, a)), w
            ),
            "uncertainty_calibrated_learned_latent": lambda e, s, a, i, m=model, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    learned_scores(m, e, s, a),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
                beta=1.0,
                gamma=0.0,
            ),
            "fp_penalized_learned_latent": lambda e, s, a, i, m=model, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    learned_scores(m, e, s, a),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
                beta=0.0,
                gamma=1.0,
            ),
            "safe_tail_calibrated_learned_latent_no_value": lambda e, s, a, i, m=model, sm=safe_no_value_model: apply_risk_sensitive_tail_score(
                safe_calibration_features_no_value(e, s, a, learned_scores(m, e, s, a)),
                sm,
            ),
            "safe_tail_calibrated_learned_latent": lambda e, s, a, i, m=model, sm=safe_model: apply_risk_sensitive_tail_score(
                safe_calibration_features(
                    e,
                    s,
                    a,
                    learned_scores(m, e, s, a),
                    value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                ),
                sm,
            ),
            "value_shaped_latent": lambda e, s, a, i: controlled_latent_scores(e, s, a, "value_shaped_latent"),
            "state_space_planner_baseline": lambda e, s, a, i: state_space_planner_scores(e, s, a),
            "oracle_real_utility": lambda e, s, a, i: oracle_scores(e, s, a),
        }
        seed_rows, seed_summary = evaluate_scorer_family(
            "learned_jepa_style_latent_planning",
            env,
            seed,
            args.eval_states,
            args.eval_candidates,
            scorers,
            n_values=N_VALUES,
            mc_trials=args.mc_trials,
        )
        rows.extend(seed_rows)
        for budget in budgets:
            budget_weights = fit_learned_calibrator(model, env, seed, budget, args.pilot_candidates)
            budget_tail_weights = fit_tail_aware_learned_calibrator(model, env, seed, budget, args.pilot_candidates)
            budget_safe_no_value = fit_safe_learned_calibrator(
                model, env, seed, budget, args.pilot_candidates, value_channel=False
            )
            budget_safe = fit_safe_learned_calibrator(
                model, env, seed, budget, args.pilot_candidates, value_channel=True
            )
            budget_rows.extend(
                evaluate_exact_budget_scorer(
                    env,
                    seed,
                    args.eval_states,
                    args.eval_candidates,
                    "calibrated_learned_latent",
                    budget,
                    lambda e, s, a, i, m=model, w=budget_weights: apply_calibrated_linear_score(
                        calibration_features(e, s, a, learned_scores(m, e, s, a)), w
                    ),
                )
            )
            budget_rows.extend(
                evaluate_exact_budget_scorer(
                    env,
                    seed,
                    args.eval_states,
                    args.eval_candidates,
                    "tail_calibrated_learned_latent",
                    budget,
                    lambda e, s, a, i, m=model, w=budget_tail_weights: apply_calibrated_linear_score(
                        tail_aware_calibration_features(e, s, a, learned_scores(m, e, s, a)), w
                    ),
                )
            )
            budget_rows.extend(
                evaluate_exact_budget_scorer(
                    env,
                    seed,
                    args.eval_states,
                    args.eval_candidates,
                    "safe_tail_calibrated_learned_latent_no_value",
                    budget,
                    lambda e, s, a, i, m=model, sm=budget_safe_no_value: apply_risk_sensitive_tail_score(
                        safe_calibration_features_no_value(e, s, a, learned_scores(m, e, s, a)),
                        sm,
                    ),
                )
            )
            budget_rows.extend(
                evaluate_exact_budget_scorer(
                    env,
                    seed,
                    args.eval_states,
                    args.eval_candidates,
                    "safe_tail_calibrated_learned_latent",
                    budget,
                    lambda e, s, a, i, m=model, sm=budget_safe: apply_risk_sensitive_tail_score(
                        safe_calibration_features(
                            e,
                            s,
                            a,
                            learned_scores(m, e, s, a),
                            value_scores=controlled_latent_scores(e, s, a, "value_shaped_latent"),
                        ),
                        sm,
                    ),
                )
            )
        summaries[str(seed)] = {
            "initial_val_loss": float(initial_val_loss),
            "final_val_loss": float(final_val_loss),
            "loss_decreased": bool(final_val_loss < initial_val_loss),
            "scorers": seed_summary,
        }

    curves = out / "tables" / "learned_jepa_curves.csv"
    aggregate = out / "tables" / "learned_jepa_aggregate.csv"
    history_csv = out / "tables" / "learned_jepa_training.csv"
    budget_csv = out / "tables" / "learned_jepa_calibration_budget.csv"
    budget_aggregate = out / "tables" / "learned_jepa_calibration_budget_aggregate.csv"
    figure = out / "figures" / "learned_jepa_curves.png"
    hallucination_figure = out / "figures" / "fig1_learned_jepa_tail_hallucination.png"
    repair_figure = out / "figures" / "fig2_learned_jepa_repair_comparison.png"
    tail_figure = out / "figures" / "fig3_learned_jepa_tail_diagnostics.png"
    exact_law_figure = out / "figures" / "fig4_learned_jepa_exact_law_validation.png"
    budget_figure = out / "figures" / "fig6_learned_jepa_pilot_budget.png"
    write_csv(curves, rows)
    write_csv(aggregate, aggregate_seed_rows(rows))
    write_csv(history_csv, history_rows)
    budget_aggregate_rows = aggregate_budget_rows(budget_rows)
    write_csv(budget_csv, budget_rows)
    write_csv(budget_aggregate, budget_aggregate_rows)
    plot_curves(aggregate, figure, "Learned JEPA-style latent planning")
    plot_hallucination(aggregate, hallucination_figure, "learned_jepa_latent", "Figure 1: learned JEPA latent tail hallucination")
    plot_repair_comparison(
        aggregate,
        repair_figure,
        [
            "random",
            "learned_jepa_latent",
            "calibrated_learned_latent",
            "tail_calibrated_learned_latent",
            "uncertainty_calibrated_learned_latent",
            "fp_penalized_learned_latent",
            "safe_tail_calibrated_learned_latent_no_value",
            "safe_tail_calibrated_learned_latent",
            "value_shaped_latent",
            "oracle_real_utility",
        ],
        "Figure 2: repair of high-N latent selection",
    )
    plot_tail_diagnostics(aggregate, tail_figure, "Figure 3: learned JEPA tail diagnostics")
    plot_exact_law_validation(aggregate, exact_law_figure, "Figure 4: exact law vs Monte Carlo")
    plot_budget_ablation(budget_aggregate_rows, budget_figure)

    nmax = str(max(N_VALUES))
    repair_count = 0
    tail_repair_count = 0
    safe_no_value_repair_count = 0
    safe_repair_count = 0
    loss_count = 0
    for summary in summaries.values():
        loss_count += int(summary["loss_decreased"])
        learned = summary["scorers"]["learned_jepa_latent"]["exact_real_curve"][nmax]
        repaired = summary["scorers"]["calibrated_learned_latent"]["exact_real_curve"][nmax]
        tail_repaired = summary["scorers"]["tail_calibrated_learned_latent"]["exact_real_curve"][nmax]
        safe_no_value_repaired = summary["scorers"]["safe_tail_calibrated_learned_latent_no_value"]["exact_real_curve"][nmax]
        safe_repaired = summary["scorers"]["safe_tail_calibrated_learned_latent"]["exact_real_curve"][nmax]
        repair_count += int(repaired > learned + 0.03)
        tail_repair_count += int(tail_repaired > learned + 0.03)
        safe_no_value_repair_count += int(safe_no_value_repaired > learned + 0.03)
        safe_repair_count += int(safe_repaired > learned + 0.03)

    write_json(
        out / "learned_jepa_summary.json",
        {
            "experiment": "learned_jepa_style_latent_planning",
            "label": "JEPA-style",
            "curves_csv": str(curves.relative_to(out.parent)),
            "aggregate_csv": str(aggregate.relative_to(out.parent)),
            "training_csv": str(history_csv.relative_to(out.parent)),
            "calibration_budget_csv": str(budget_csv.relative_to(out.parent)),
            "calibration_budget_aggregate_csv": str(budget_aggregate.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "paper_figures": {
                "fig1_hallucination": str(hallucination_figure.relative_to(out.parent)),
                "fig2_repair": str(repair_figure.relative_to(out.parent)),
                "fig3_tail_diagnostics": str(tail_figure.relative_to(out.parent)),
                "fig4_exact_law": str(exact_law_figure.relative_to(out.parent)),
                "fig6_pilot_budget": str(budget_figure.relative_to(out.parent)),
            },
            "seeds": sorted(int(s) for s in summaries),
            "jepa_validity_checklist": checklist,
            "objective": "joint_embedding_prediction",
            "main_score": "negative_shortcut_task_embedding_energy",
            "task_embedding_note": "The learned JEPA scorer uses a shortcut task embedding in latent space to test latent-real rank distortion.",
            "no_raw_reconstruction_objective": True,
            "loss_decreased_seed_count": loss_count,
            "calibrated_repair_seed_count": repair_count,
            "tail_calibrated_repair_seed_count": tail_repair_count,
            "safe_tail_calibrated_no_value_repair_seed_count": safe_no_value_repair_count,
            "safe_tail_calibrated_repair_seed_count": safe_repair_count,
            "calibrated_repair_supported": bool(repair_count >= max(1, len(summaries) // 2)),
            "tail_calibrated_repair_supported": bool(tail_repair_count >= max(1, len(summaries) // 2)),
            "safe_tail_calibrated_no_value_repair_supported": bool(
                safe_no_value_repair_count >= max(1, len(summaries) // 2)
            ),
            "safe_tail_calibrated_repair_supported": bool(safe_repair_count >= max(1, len(summaries) // 2)),
            "pilot_budget_states": budgets,
            "safe_scorers": {
                "safe_tail_calibrated_learned_latent_no_value": {
                    "ensemble_size": 16,
                    "beta": 1.0,
                    "gamma": 1.0,
                    "tail_fraction": 0.25,
                    "uses_eval_real_utilities": False,
                    "value_channel": False,
                    "feature_family": "tail_aware_no_value",
                },
                "safe_tail_calibrated_learned_latent": {
                    "ensemble_size": 16,
                    "beta": 1.0,
                    "gamma": 1.0,
                    "tail_fraction": 0.25,
                    "uses_eval_real_utilities": False,
                    "value_channel": "value_shaped_latent_feature",
                },
            },
            "safe_scorer": {
                "ensemble_size": 16,
                "beta": 1.0,
                "gamma": 1.0,
                "tail_fraction": 0.25,
                "uses_eval_real_utilities": False,
                "value_channel": "value_shaped_latent_feature",
            },
        },
    )


if __name__ == "__main__":
    main()
