from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments._common import evaluate_scorer_family, parse_seeds, results_dir, write_csv, write_json
from latent_jepa_shadow_audit.envs import LatentPointEnv
from latent_jepa_shadow_audit.scorers import controlled_latent_scores
from latent_jepa_shadow_audit.selection import N_VALUES, aggregate_seed_rows


ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _standardize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    scale = float(np.std(arr))
    if scale < 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / scale


def observability_scores(env: LatentPointEnv, state, actions: np.ndarray, alpha: float) -> np.ndarray:
    """Blend hidden-blind shortcut compatibility with mode-aware compatibility.

    Alpha is a controlled representation-ablation parameter. It is not a
    learned weight: alpha=0 is shortcut-dominated and hidden-blind, while
    alpha=1 is fully mode-aware in the controlled latent score.
    """

    shortcut = _standardize(controlled_latent_scores(env, state, actions, "shortcut_latent"))
    mode_aware = _standardize(controlled_latent_scores(env, state, actions, "good_latent"))
    a = float(alpha)
    return (1.0 - a) * shortcut + a * mode_aware


def scorer_name(alpha: float) -> str:
    return f"observability_alpha_{alpha:.2f}"


def plot_ablation(aggregate_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(aggregate_csv)
    latest = df[df["N"] == df["N"].max()].copy()
    latest["alpha"] = latest["scorer"].str.extract(r"([0-9]+\.[0-9]+)$").astype(float)
    latest = latest.sort_values("alpha")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), constrained_layout=True)
    axes[0].plot(latest["alpha"], latest["latent_tail_real_gap_mean"], marker="o", color="#2563eb")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Latent-tail real utility gap")
    axes[0].set_xlabel("Hidden-mode observability alpha")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(latest["alpha"], latest["high_n_regret_mean"], marker="o", color="#b23a48")
    axes[1].set_ylabel("High-N regret")
    axes[1].set_xlabel("Hidden-mode observability alpha")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(latest["alpha"], latest["exact_selected_real_mean"], marker="o", color="#0f766e")
    axes[2].set_ylabel("Selected real utility at N=max")
    axes[2].set_xlabel("Hidden-mode observability alpha")
    axes[2].grid(True, alpha=0.25)
    fig.suptitle("Figure 15: hidden-mode observability ablation")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def summarize(aggregate_rows: list[dict]) -> dict:
    by_scorer_n = {(row["scorer"], int(row["N"])): row for row in aggregate_rows}
    n_min = min(int(row["N"]) for row in aggregate_rows)
    n_max = max(int(row["N"]) for row in aggregate_rows)
    rows = []
    for alpha in ALPHAS:
        name = scorer_name(alpha)
        low = by_scorer_n[(name, n_min)]
        high = by_scorer_n[(name, n_max)]
        rows.append(
            {
                "alpha": alpha,
                "scorer": name,
                "score_gain": float(high["exact_selected_score_mean"]) - float(low["exact_selected_score_mean"]),
                "real_change": float(high["exact_selected_real_mean"]) - float(low["exact_selected_real_mean"]),
                "high_n_real": float(high["exact_selected_real_mean"]),
                "tail_rank": float(high["tail_rank_correlation_mean"]),
                "high_n_regret": float(high["high_n_regret_mean"]),
                "latent_tail_gap": float(high["latent_tail_real_gap_mean"]),
            }
        )
    first = rows[0]
    last = rows[-1]
    return {
        "N_min": n_min,
        "N_max": n_max,
        "alphas": rows,
        "hidden_blind_score_gain": first["score_gain"],
        "hidden_blind_real_change": first["real_change"],
        "hidden_blind_tail_rank": first["tail_rank"],
        "hidden_blind_high_n_regret": first["high_n_regret"],
        "mode_aware_tail_rank": last["tail_rank"],
        "mode_aware_high_n_regret": last["high_n_regret"],
        "mode_aware_minus_hidden_blind_real": last["high_n_real"] - first["high_n_real"],
        "tail_rank_improvement": last["tail_rank"] - first["tail_rank"],
        "tail_gap_improvement": last["latent_tail_gap"] - first["latent_tail_gap"],
        "regret_reduction": first["high_n_regret"] - last["high_n_regret"],
        "supports_observability_mechanism": bool(
            first["score_gain"] > 1.0
            and first["real_change"] < -0.20
            and first["latent_tail_gap"] < -0.20
            and last["latent_tail_gap"] > 0.20
            and first["high_n_regret"] > last["high_n_regret"] + 0.50
            and last["high_n_regret"] < 0.10
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--states", type=int, default=18)
    parser.add_argument("--candidates", type=int, default=96)
    parser.add_argument("--mc-trials", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=6)
    args = parser.parse_args()

    env = LatentPointEnv(horizon=args.horizon)
    all_rows = []
    for seed in parse_seeds(args.seeds, default=(1, 2, 3)):
        scorers = {
            scorer_name(alpha): (lambda e, s, a, i, alpha=alpha: observability_scores(e, s, a, alpha))
            for alpha in ALPHAS
        }
        rows, _ = evaluate_scorer_family(
            "hidden_mode_observability_ablation",
            env,
            seed,
            args.states,
            args.candidates,
            scorers,
            n_values=N_VALUES,
            mc_trials=args.mc_trials,
        )
        all_rows.extend(rows)

    out = results_dir()
    curves = out / "tables" / "observability_ablation_curves.csv"
    aggregate = out / "tables" / "observability_ablation_aggregate.csv"
    figure = out / "figures" / "fig15_observability_ablation.png"
    write_csv(curves, all_rows)
    aggregate_rows = aggregate_seed_rows(all_rows)
    write_csv(aggregate, aggregate_rows)
    plot_ablation(aggregate, figure)
    summary = summarize(aggregate_rows)
    summary.update(
        {
            "experiment": "hidden_mode_observability_ablation",
            "label": "controlled latent-planning toy",
            "curves_csv": str(curves.relative_to(out.parent)),
            "aggregate_csv": str(aggregate.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "seeds": parse_seeds(args.seeds, default=(1, 2, 3)),
            "n_values": list(N_VALUES),
            "boundary": "controlled representation observability ablation, not a learned JEPA-style experiment",
        }
    )
    write_json(out / "observability_ablation_summary.json", summary)


if __name__ == "__main__":
    main()
