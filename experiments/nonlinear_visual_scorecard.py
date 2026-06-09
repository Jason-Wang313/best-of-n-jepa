from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments._common import results_dir, write_csv, write_json


def _row(df: pd.DataFrame, scorer: str, n: int) -> pd.Series:
    group = df[(df["scorer"] == scorer) & (df["N"] == int(n))]
    if group.empty:
        raise ValueError(f"missing scorer={scorer} N={n}")
    return group.iloc[0]


def _f(row: pd.Series, key: str) -> float:
    if key not in row or pd.isna(row[key]):
        raise ValueError(f"missing metric {key}")
    return float(row[key])


def scorecard_rows(out: Path) -> tuple[list[dict], dict]:
    summary_path = out / "visual_nonlinear_jepa_summary.json"
    aggregate_path = out / "tables" / "visual_nonlinear_jepa_aggregate.csv"
    training_path = out / "tables" / "visual_nonlinear_jepa_training.csv"
    if not summary_path.exists() or not aggregate_path.exists() or not training_path.exists():
        return [], {}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    aggregate = pd.read_csv(aggregate_path)
    training = pd.read_csv(training_path)
    n_min = int(aggregate["N"].min())
    n_max = int(aggregate["N"].max())
    raw_1 = _row(aggregate, "visual_nonlinear_jepa_latent", n_min)
    raw_max = _row(aggregate, "visual_nonlinear_jepa_latent", n_max)
    no_value_max = _row(aggregate, "safe_tail_calibrated_visual_nonlinear_jepa_no_value", n_max)
    safe_max = _row(aggregate, "safe_tail_calibrated_visual_nonlinear_jepa", n_max)
    oracle_max = _row(aggregate, "oracle_real_utility", n_max)
    loss_ratios = []
    for seed in sorted({item for item in training["seed"].unique()}):
        seed_rows = training[training["seed"] == seed]
        if not seed_rows.empty:
            first = seed_rows.iloc[0]
            loss_ratios.append(float(first["final_val_loss"]) / max(float(first["initial_val_loss"]), 1e-12))
    checklist = summary.get("jepa_validity_checklist", {})
    raw_real = _f(raw_max, "exact_selected_real_mean")
    safe_real = _f(safe_max, "exact_selected_real_mean")
    no_value_real = _f(no_value_max, "exact_selected_real_mean")
    row = {
        "family": "visual_nonlinear_jepa",
        "N_min": n_min,
        "N_max": n_max,
        "visual_observations": checklist.get("visual_observations") is True,
        "nonlinear_encoder": checklist.get("nonlinear_encoder") is True,
        "learned_encoder": checklist.get("learned_latent_encoder") is True,
        "action_conditioned_predictor": checklist.get("learned_action_conditioned_predictor") is True,
        "no_raw_reconstruction": checklist.get("raw_reconstruction_main_objective") is False
        and summary.get("no_raw_reconstruction_objective") is True,
        "max_val_loss_ratio": max(loss_ratios) if loss_ratios else float("nan"),
        "loss_decreased_seed_count": int(summary.get("loss_decreased_seed_count", 0)),
        "num_seeds": len(summary.get("seeds", [])),
        "raw_score_gain": _f(raw_max, "exact_selected_score_mean") - _f(raw_1, "exact_selected_score_mean"),
        "raw_real_change": raw_real - _f(raw_1, "exact_selected_real_mean"),
        "raw_tail_rank": _f(raw_max, "tail_rank_correlation_mean"),
        "raw_high_n_regret": _f(raw_max, "high_n_regret_mean"),
        "raw_exact_vs_mc_real_mae": _f(raw_max, "exact_vs_mc_real_mae_mean"),
        "safe_no_value_minus_raw": no_value_real - raw_real,
        "safe_minus_raw": safe_real - raw_real,
        "safe_gap_closed": (safe_real - raw_real) / max(_f(oracle_max, "exact_selected_real_mean") - raw_real, 1e-12),
    }
    row["passes_guard"] = bool(
        row["visual_observations"]
        and row["nonlinear_encoder"]
        and row["learned_encoder"]
        and row["action_conditioned_predictor"]
        and row["no_raw_reconstruction"]
        and row["loss_decreased_seed_count"] == row["num_seeds"]
        and row["max_val_loss_ratio"] < 0.70
        and row["raw_score_gain"] > 0.5
        and row["raw_real_change"] < -0.15
        and row["raw_high_n_regret"] > 0.50
        and row["raw_exact_vs_mc_real_mae"] < 0.04
        and row["safe_no_value_minus_raw"] > 0.03
        and row["safe_minus_raw"] > 0.50
    )
    return [row], summary


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    row = rows[0] if rows else {}
    lines = [
        "# Nonlinear Visual JEPA Scorecard",
        "",
        "This generated scorecard audits the nonlinear visual JEPA-style artifact.",
        "",
        "## Summary",
        "",
        f"- Nonlinear visual guard passed: `{summary['nonlinear_visual_guard_passed']}`",
        f"- Rows audited: `{summary['num_rows']}`",
        "",
        "## Row",
        "",
        "| Family | Loss ratio | Score gain | Real change | Safe no-value | Safe value | Guard |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    if row:
        lines.append(
            "| {family} | {max_val_loss_ratio:.4f} | {raw_score_gain:.4f} | {raw_real_change:.4f} | "
            "{safe_no_value_minus_raw:.4f} | {safe_minus_raw:.4f} | {passes_guard} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: nonlinear visual evidence remains a toy visual artifact, not robotics validation.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    row = rows[0]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), constrained_layout=True)
    axes[0].bar(["score gain", "real change"], [row["raw_score_gain"], row["raw_real_change"]], color=["#2563eb", "#b23a48"])
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("N=1 to N=max")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[1].bar(["safe no-value", "safe value"], [row["safe_no_value_minus_raw"], row["safe_minus_raw"]], color=["#0f766e", "#7c3aed"])
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_ylabel("High-N real utility over raw")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.suptitle("Figure 31: nonlinear visual JEPA claim gate")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows, artifact_summary = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "nonlinear_visual_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "nonlinear_visual_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig31_nonlinear_visual_scorecard.png").relative_to(out.parent)),
        "num_rows": len(rows),
        "artifact_present": bool(artifact_summary),
        "nonlinear_visual_guard_passed": bool(rows and all(row["passes_guard"] for row in rows)),
        "families": rows,
    }
    write_csv(out / "tables" / "nonlinear_visual_scorecard.csv", rows or [{"family": "visual_nonlinear_jepa", "passes_guard": False}])
    write_json(out / "nonlinear_visual_scorecard_summary.json", summary)
    write_markdown(out / "nonlinear_visual_scorecard.md", rows, summary)
    if rows:
        plot_scorecard(out / "figures" / "fig31_nonlinear_visual_scorecard.png", rows)


if __name__ == "__main__":
    main()
