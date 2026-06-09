from __future__ import annotations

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


FAMILIES = [
    ("controlled_shortcut", "latent_distortion_aggregate.csv", "shortcut_latent", "safe_tail_calibrated_shortcut_latent", "value_shaped_latent"),
    ("learned_jepa", "learned_jepa_aggregate.csv", "learned_jepa_latent", "safe_tail_calibrated_learned_latent", "value_shaped_latent"),
    ("visual_jepa", "visual_jepa_aggregate.csv", "visual_jepa_latent", "safe_tail_calibrated_visual_jepa", "value_shaped_latent"),
    ("visual_nonlinear_jepa", "visual_nonlinear_jepa_aggregate.csv", "visual_nonlinear_jepa_latent", "safe_tail_calibrated_visual_nonlinear_jepa", "value_shaped_latent"),
    ("multimodal_latent", "multimodal_latent_aggregate.csv", "collapsed_optimistic_latent", "safe_tail_calibrated_multimodal_latent", "value_shaped_latent"),
    ("representation_comparison", "representation_comparison_aggregate.csv", "jepa_latent_distance", "safe_tail_calibrated_latent", "value_shaped_latent"),
]


def _row(df: pd.DataFrame, scorer: str, n: int) -> pd.Series:
    group = df[(df["scorer"] == scorer) & (df["N"] == int(n))]
    if group.empty:
        raise ValueError(f"missing scorer={scorer} N={n}")
    return group.iloc[0]


def _f(row: pd.Series, key: str) -> float:
    if key not in row or pd.isna(row[key]):
        raise ValueError(f"missing numeric key {key}")
    return float(row[key])


def _diff_interval(left: pd.Series, right: pd.Series, metric: str) -> tuple[float, float, float]:
    mean = _f(left, f"{metric}_mean") - _f(right, f"{metric}_mean")
    lower = _f(left, f"{metric}_lo") - _f(right, f"{metric}_hi")
    upper = _f(left, f"{metric}_hi") - _f(right, f"{metric}_lo")
    return mean, lower, upper


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename, raw_name, calibrated_name, value_name in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        n_min = int(df["N"].min())
        n_max = int(df["N"].max())
        raw_1 = _row(df, raw_name, n_min)
        raw_max = _row(df, raw_name, n_max)
        calibrated_max = _row(df, calibrated_name, n_max)
        value_max = _row(df, value_name, n_max)

        score_mean, score_lower, score_upper = _diff_interval(raw_max, raw_1, "exact_selected_score")
        real_mean, real_lower, real_upper = _diff_interval(raw_max, raw_1, "exact_selected_real")
        cal_mean, cal_lower, cal_upper = _diff_interval(calibrated_max, raw_max, "exact_selected_real")
        value_mean, value_lower, value_upper = _diff_interval(value_max, raw_max, "exact_selected_real")
        row = {
            "family": family,
            "aggregate_csv": str((out / "tables" / filename).relative_to(out.parent)),
            "raw_scorer": raw_name,
            "calibrated_scorer": calibrated_name,
            "value_scorer": value_name,
            "N_min": n_min,
            "N_max": n_max,
            "raw_score_gain_mean": score_mean,
            "raw_score_gain_lower": score_lower,
            "raw_score_gain_upper": score_upper,
            "raw_real_change_mean": real_mean,
            "raw_real_change_lower": real_lower,
            "raw_real_change_upper": real_upper,
            "raw_high_n_regret_mean": _f(raw_max, "high_n_regret_mean"),
            "raw_high_n_regret_lower": _f(raw_max, "high_n_regret_lo"),
            "raw_high_n_regret_upper": _f(raw_max, "high_n_regret_hi"),
            "raw_tail_rank_mean": _f(raw_max, "tail_rank_correlation_mean"),
            "raw_tail_rank_lower": _f(raw_max, "tail_rank_correlation_lo"),
            "raw_tail_rank_upper": _f(raw_max, "tail_rank_correlation_hi"),
            "calibrated_minus_raw_mean": cal_mean,
            "calibrated_minus_raw_lower": cal_lower,
            "calibrated_minus_raw_upper": cal_upper,
            "value_minus_raw_mean": value_mean,
            "value_minus_raw_lower": value_lower,
            "value_minus_raw_upper": value_upper,
        }
        row["interval_score_up_utility_down"] = bool(score_lower > 0.0 and real_upper < 0.0)
        row["interval_large_regret"] = bool(row["raw_high_n_regret_lower"] > 0.30)
        row["interval_weak_tail_rank"] = bool(row["raw_tail_rank_upper"] < 0.15)
        row["interval_calibrated_repair"] = bool(cal_lower > 0.0)
        row["interval_value_repair"] = bool(value_lower > 0.0)
        rows.append(row)
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Interval Robustness Scorecard",
        "",
        "This file is generated from aggregate CSV confidence intervals. It checks whether key effect directions survive conservative interval arithmetic.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Interval-supported score-up/utility-down families: `{summary['num_interval_score_up_utility_down']}`",
        f"- Interval-supported large-regret families: `{summary['num_interval_large_regret']}`",
        f"- Interval-supported weak-tail-rank families: `{summary['num_interval_weak_tail_rank']}`",
        f"- Interval-supported calibrated-repair families: `{summary['num_interval_calibrated_repair']}`",
        f"- Interval-supported value-repair families: `{summary['num_interval_value_repair']}`",
        "",
        "## Rows",
        "",
        "| Family | Score gain lower | Real change upper | Regret lower | Tail-rank upper | Cal repair lower | Value repair lower |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {raw_score_gain_lower:.4f} | {raw_real_change_upper:.4f} | "
            "{raw_high_n_regret_lower:.4f} | {raw_tail_rank_upper:.4f} | "
            "{calibrated_minus_raw_lower:.4f} | {value_minus_raw_lower:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: intervals are based on the small seed counts in the CPU toy artifacts.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    axes[0].bar([i - 0.18 for i in x], [row["raw_score_gain_lower"] for row in rows], width=0.36, label="score gain lower")
    axes[0].bar([i + 0.18 for i in x], [row["raw_real_change_upper"] for row in rows], width=0.36, label="real change upper")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("Conservative interval bound")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar([i - 0.18 for i in x], [row["calibrated_minus_raw_lower"] for row in rows], width=0.36, label="calibrated repair lower")
    axes[1].bar([i + 0.18 for i in x], [row["value_minus_raw_lower"] for row in rows], width=0.36, label="value repair lower")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("Conservative high-N repair lower bound")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 12: interval robustness scorecard")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "interval_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "interval_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig12_interval_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "num_interval_score_up_utility_down": int(sum(row["interval_score_up_utility_down"] for row in rows)),
        "num_interval_large_regret": int(sum(row["interval_large_regret"] for row in rows)),
        "num_interval_weak_tail_rank": int(sum(row["interval_weak_tail_rank"] for row in rows)),
        "num_interval_calibrated_repair": int(sum(row["interval_calibrated_repair"] for row in rows)),
        "num_interval_value_repair": int(sum(row["interval_value_repair"] for row in rows)),
        "families": rows,
    }
    write_csv(out / "tables" / "interval_scorecard.csv", rows)
    write_json(out / "interval_scorecard_summary.json", summary)
    write_markdown(out / "interval_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig12_interval_scorecard.png", rows)


if __name__ == "__main__":
    main()
