from __future__ import annotations

import csv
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


FAMILIES = [
    {
        "family": "controlled_shortcut",
        "aggregate": "latent_distortion_aggregate.csv",
        "raw": "shortcut_latent",
        "calibrated": "safe_tail_calibrated_shortcut_latent",
        "value": "value_shaped_latent",
    },
    {
        "family": "learned_jepa",
        "aggregate": "learned_jepa_aggregate.csv",
        "raw": "learned_jepa_latent",
        "calibrated": "safe_tail_calibrated_learned_latent",
        "value": "value_shaped_latent",
    },
    {
        "family": "visual_jepa",
        "aggregate": "visual_jepa_aggregate.csv",
        "raw": "visual_jepa_latent",
        "calibrated": "safe_tail_calibrated_visual_jepa",
        "value": "value_shaped_latent",
    },
    {
        "family": "multimodal_latent",
        "aggregate": "multimodal_latent_aggregate.csv",
        "raw": "collapsed_optimistic_latent",
        "calibrated": "safe_tail_calibrated_multimodal_latent",
        "value": "value_shaped_latent",
    },
    {
        "family": "representation_comparison",
        "aggregate": "representation_comparison_aggregate.csv",
        "raw": "jepa_latent_distance",
        "calibrated": "safe_tail_calibrated_latent",
        "value": "value_shaped_latent",
    },
]


def _row(df: pd.DataFrame, scorer: str, n: int) -> pd.Series:
    group = df[(df["scorer"] == scorer) & (df["N"] == int(n))]
    if group.empty:
        raise ValueError(f"missing scorer={scorer} N={n}")
    return group.iloc[0]


def _f(row: pd.Series, name: str, default: float = float("nan")) -> float:
    return float(row[name]) if name in row and pd.notna(row[name]) else default


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for spec in FAMILIES:
        df = pd.read_csv(out / "tables" / spec["aggregate"])
        n_min = int(df["N"].min())
        n_max = int(df["N"].max())
        raw_1 = _row(df, spec["raw"], n_min)
        raw_max = _row(df, spec["raw"], n_max)
        cal_max = _row(df, spec["calibrated"], n_max)
        value_max = _row(df, spec["value"], n_max)
        raw_high_real = _f(raw_max, "exact_selected_real_mean")
        row = {
            "family": spec["family"],
            "raw_scorer": spec["raw"],
            "calibrated_scorer": spec["calibrated"],
            "value_scorer": spec["value"],
            "N_min": n_min,
            "N_max": n_max,
            "raw_score_gain": _f(raw_max, "exact_selected_score_mean") - _f(raw_1, "exact_selected_score_mean"),
            "raw_real_change": _f(raw_max, "exact_selected_real_mean") - _f(raw_1, "exact_selected_real_mean"),
            "raw_high_n_real": raw_high_real,
            "raw_high_n_regret": _f(raw_max, "high_n_regret_mean"),
            "raw_tail_rank_correlation": _f(raw_max, "tail_rank_correlation_mean"),
            "raw_latent_tail_real_gap": _f(raw_max, "latent_tail_real_gap_mean"),
            "raw_exact_vs_mc_real_mae": _f(raw_max, "exact_vs_mc_real_mae_mean"),
            "calibrated_high_n_real": _f(cal_max, "exact_selected_real_mean"),
            "calibrated_minus_raw": _f(cal_max, "exact_selected_real_mean") - raw_high_real,
            "calibrated_high_n_regret": _f(cal_max, "high_n_regret_mean"),
            "value_high_n_real": _f(value_max, "exact_selected_real_mean"),
            "value_minus_raw": _f(value_max, "exact_selected_real_mean") - raw_high_real,
            "value_high_n_regret": _f(value_max, "high_n_regret_mean"),
        }
        row["score_up_utility_down"] = bool(row["raw_score_gain"] > 0.0 and row["raw_real_change"] < 0.0)
        row["large_high_n_regret"] = bool(row["raw_high_n_regret"] > 0.30)
        row["weak_or_negative_tail_rank"] = bool(row["raw_tail_rank_correlation"] < 0.15)
        row["calibrated_repairs_tail"] = bool(row["calibrated_minus_raw"] > 0.03)
        row["value_repairs_tail"] = bool(row["value_minus_raw"] > 0.25 and row["value_high_n_regret"] < row["raw_high_n_regret"])
        rows.append(row)
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Paper Scorecard",
        "",
        "This file is generated from the current result CSV artifacts. It is a compact effect-size view, not a new experiment.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Score-up/utility-down families: `{summary['num_score_up_utility_down']}`",
        f"- Large high-N regret families: `{summary['num_large_high_n_regret']}`",
        f"- Weak or negative tail-rank families: `{summary['num_weak_or_negative_tail_rank']}`",
        f"- Calibrated repair families: `{summary['num_calibrated_repairs_tail']}`",
        f"- Value-shaped repair families: `{summary['num_value_repairs_tail']}`",
        "",
        "## Rows",
        "",
        "| Family | Raw score gain | Raw real change | Raw regret | Tail rank | Calibrated minus raw | Value minus raw |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {raw_score_gain:.4f} | {raw_real_change:.4f} | {raw_high_n_regret:.4f} | "
            "{raw_tail_rank_correlation:.4f} | {calibrated_minus_raw:.4f} | {value_minus_raw:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: these are CPU toy/mechanism artifacts. They do not claim robot or benchmark validation.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    x = range(len(rows))
    axes[0].bar(x, [row["raw_score_gain"] for row in rows], width=0.38, label="raw score gain")
    axes[0].bar(
        [i + 0.38 for i in x],
        [row["raw_real_change"] for row in rows],
        width=0.38,
        label="raw real change",
    )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks([i + 0.19 for i in x], families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("N=1 to N=max effect")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar([i - 0.18 for i in x], [row["calibrated_minus_raw"] for row in rows], width=0.36, label="calibrated - raw")
    axes[1].bar([i + 0.18 for i in x], [row["value_minus_raw"] for row in rows], width=0.36, label="value-shaped - raw")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(list(x), families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("High-N real utility repair")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.suptitle("Figure 10: cross-family latent-tail scorecard")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "paper_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "paper_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig10_paper_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "num_score_up_utility_down": sum(int(row["score_up_utility_down"]) for row in rows),
        "num_large_high_n_regret": sum(int(row["large_high_n_regret"]) for row in rows),
        "num_weak_or_negative_tail_rank": sum(int(row["weak_or_negative_tail_rank"]) for row in rows),
        "num_calibrated_repairs_tail": sum(int(row["calibrated_repairs_tail"]) for row in rows),
        "num_value_repairs_tail": sum(int(row["value_repairs_tail"]) for row in rows),
        "families": rows,
    }
    table = out / "tables" / "paper_scorecard.csv"
    write_csv(table, rows)
    write_json(out / "paper_scorecard_summary.json", summary)
    write_markdown(out / "paper_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig10_paper_scorecard.png", rows)


if __name__ == "__main__":
    main()
