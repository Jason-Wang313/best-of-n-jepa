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
    ("multimodal_latent", "multimodal_latent_aggregate.csv", "collapsed_optimistic_latent", "safe_tail_calibrated_multimodal_latent", "value_shaped_latent"),
    ("observability_ablation", "observability_ablation_aggregate.csv", "observability_alpha_0.00", "observability_alpha_1.00", "observability_alpha_1.00"),
    ("representation_comparison", "representation_comparison_aggregate.csv", "jepa_latent_distance", "safe_tail_calibrated_latent", "value_shaped_latent"),
]


def _row(df: pd.DataFrame, scorer: str, n: int) -> pd.Series:
    group = df[(df["scorer"] == scorer) & (df["N"] == int(n))]
    if group.empty:
        raise ValueError(f"missing scorer={scorer} N={n}")
    return group.iloc[0]


def _f(row: pd.Series, name: str) -> float:
    if name not in row or pd.isna(row[name]):
        raise ValueError(f"missing metric {name}")
    return float(row[name])


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename, raw, calibrated, value in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        n_max = int(df["N"].max())
        raw_row = _row(df, raw, n_max)
        cal_row = _row(df, calibrated, n_max)
        value_row = _row(df, value, n_max)
        raw_bottom = _f(raw_row, "tail_bottom_quartile_rate_mean")
        cal_bottom = _f(cal_row, "tail_bottom_quartile_rate_mean")
        value_bottom = _f(value_row, "tail_bottom_quartile_rate_mean")
        raw_quantile = _f(raw_row, "tail_real_utility_quantile_mean")
        cal_quantile = _f(cal_row, "tail_real_utility_quantile_mean")
        value_quantile = _f(value_row, "tail_real_utility_quantile_mean")
        rows.append(
            {
                "family": family,
                "aggregate_csv": str((out / "tables" / filename).relative_to(out.parent)),
                "N": n_max,
                "raw_scorer": raw,
                "calibrated_or_mode_scorer": calibrated,
                "value_or_mode_scorer": value,
                "raw_tail_below_median_rate": _f(raw_row, "tail_below_median_rate_mean"),
                "raw_tail_bottom_quartile_rate": raw_bottom,
                "raw_tail_bottom_quartile_enrichment": _f(raw_row, "tail_bottom_quartile_enrichment_mean"),
                "raw_tail_real_utility_quantile": raw_quantile,
                "calibrated_tail_bottom_quartile_rate": cal_bottom,
                "calibrated_tail_real_utility_quantile": cal_quantile,
                "value_tail_bottom_quartile_rate": value_bottom,
                "value_tail_real_utility_quantile": value_quantile,
                "calibrated_bottom_quartile_reduction": raw_bottom - cal_bottom,
                "value_bottom_quartile_reduction": raw_bottom - value_bottom,
                "calibrated_quantile_gain": cal_quantile - raw_quantile,
                "value_quantile_gain": value_quantile - raw_quantile,
            }
        )
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Tail False-Positive Scorecard",
        "",
        "This file is generated from aggregate CSV artifacts. It summarizes whether the upper latent-score tail contains low-real-utility candidates.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Raw families with bottom-quartile enrichment above 1.0: `{summary['num_raw_bottom_quartile_enriched']}`",
        f"- Raw families with mean tail real-utility quantile below 0.50: `{summary['num_raw_tail_quantile_below_half']}`",
        f"- Calibrated or mode-aware families reducing bottom-quartile tail rate: `{summary['num_calibrated_or_mode_reduces_bottom_quartile']}`",
        f"- Value or mode-aware families reducing bottom-quartile tail rate: `{summary['num_value_or_mode_reduces_bottom_quartile']}`",
        "",
        "## Rows",
        "",
        "| Family | Raw bottom-q rate | Raw bottom-q enrich | Raw real quantile | Cal/mode bottom-q reduction | Value/mode bottom-q reduction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {raw_tail_bottom_quartile_rate:.4f} | {raw_tail_bottom_quartile_enrichment:.4f} | "
            "{raw_tail_real_utility_quantile:.4f} | {calibrated_bottom_quartile_reduction:.4f} | "
            "{value_bottom_quartile_reduction:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: false-positive rates are pool-relative diagnostics for toy artifacts, not external safety certification.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    axes[0].bar([i - 0.22 for i in x], [row["raw_tail_bottom_quartile_rate"] for row in rows], width=0.22, label="raw")
    axes[0].bar([i for i in x], [row["calibrated_tail_bottom_quartile_rate"] for row in rows], width=0.22, label="cal/mode")
    axes[0].bar([i + 0.22 for i in x], [row["value_tail_bottom_quartile_rate"] for row in rows], width=0.22, label="value/mode")
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("Top-score tail in bottom utility quartile")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar([i - 0.22 for i in x], [row["raw_tail_real_utility_quantile"] for row in rows], width=0.22, label="raw")
    axes[1].bar([i for i in x], [row["calibrated_tail_real_utility_quantile"] for row in rows], width=0.22, label="cal/mode")
    axes[1].bar([i + 0.22 for i in x], [row["value_tail_real_utility_quantile"] for row in rows], width=0.22, label="value/mode")
    axes[1].axhline(0.5, color="black", linewidth=0.9, linestyle="--", label="median rank")
    axes[1].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("Mean real-utility quantile in top-score tail")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 16: selected-tail false-positive diagnostics")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "tail_false_positive_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "tail_false_positive_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig16_tail_false_positive_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "num_raw_bottom_quartile_enriched": int(sum(row["raw_tail_bottom_quartile_enrichment"] > 1.0 for row in rows)),
        "num_raw_tail_quantile_below_half": int(sum(row["raw_tail_real_utility_quantile"] < 0.50 for row in rows)),
        "num_calibrated_or_mode_reduces_bottom_quartile": int(sum(row["calibrated_bottom_quartile_reduction"] > 0.05 for row in rows)),
        "num_value_or_mode_reduces_bottom_quartile": int(sum(row["value_bottom_quartile_reduction"] > 0.05 for row in rows)),
        "families": rows,
    }
    write_csv(out / "tables" / "tail_false_positive_scorecard.csv", rows)
    write_json(out / "tail_false_positive_scorecard_summary.json", summary)
    write_markdown(out / "tail_false_positive_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig16_tail_false_positive_scorecard.png", rows)


if __name__ == "__main__":
    main()
