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


def _metrics(row: pd.Series) -> dict[str, float]:
    return {
        "real": _f(row, "exact_selected_real_mean"),
        "tail_rank": _f(row, "tail_rank_correlation_mean"),
        "tail_gap": _f(row, "latent_tail_real_gap_mean"),
        "bottom_quartile_enrichment": _f(row, "tail_bottom_quartile_enrichment_mean"),
        "tail_real_quantile": _f(row, "tail_real_utility_quantile_mean"),
        "high_n_regret": _f(row, "high_n_regret_mean"),
    }


def _improves_tail(candidate: dict[str, float], raw: dict[str, float]) -> bool:
    regret_drop = raw["high_n_regret"] - candidate["high_n_regret"]
    gap_gain = candidate["tail_gap"] - raw["tail_gap"]
    quantile_gain = candidate["tail_real_quantile"] - raw["tail_real_quantile"]
    return regret_drop > 0.20 or gap_gain > 0.20 or quantile_gain > 0.15


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename, raw_scorer, calibrated_scorer, value_scorer in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        n_max = int(df["N"].max())
        raw = _metrics(_row(df, raw_scorer, n_max))
        calibrated = _metrics(_row(df, calibrated_scorer, n_max))
        value = _metrics(_row(df, value_scorer, n_max))
        raw_tail_order_bad = raw["tail_rank"] < 0.15
        raw_tail_quality_bad = (
            raw["tail_gap"] < 0.0
            or raw["bottom_quartile_enrichment"] > 1.0
            or raw["tail_real_quantile"] < 0.50
        )
        raw_rank_preservation_violation = raw["high_n_regret"] > 0.30 and (
            raw_tail_order_bad or raw_tail_quality_bad
        )
        row = {
            "family": family,
            "aggregate_csv": str((out / "tables" / filename).relative_to(out.parent)),
            "N": n_max,
            "raw_scorer": raw_scorer,
            "calibrated_or_mode_scorer": calibrated_scorer,
            "value_or_mode_scorer": value_scorer,
            "raw_tail_rank_correlation": raw["tail_rank"],
            "raw_latent_tail_real_gap": raw["tail_gap"],
            "raw_tail_bottom_quartile_enrichment": raw["bottom_quartile_enrichment"],
            "raw_tail_real_utility_quantile": raw["tail_real_quantile"],
            "raw_high_n_regret": raw["high_n_regret"],
            "raw_tail_order_bad": raw_tail_order_bad,
            "raw_tail_quality_bad": raw_tail_quality_bad,
            "raw_rank_preservation_violation": raw_rank_preservation_violation,
            "calibrated_tail_rank_correlation": calibrated["tail_rank"],
            "calibrated_latent_tail_real_gap": calibrated["tail_gap"],
            "calibrated_tail_real_utility_quantile": calibrated["tail_real_quantile"],
            "calibrated_high_n_regret": calibrated["high_n_regret"],
            "calibrated_or_mode_repairs_tail": _improves_tail(calibrated, raw),
            "value_tail_rank_correlation": value["tail_rank"],
            "value_latent_tail_real_gap": value["tail_gap"],
            "value_tail_real_utility_quantile": value["tail_real_quantile"],
            "value_high_n_regret": value["high_n_regret"],
            "value_or_mode_repairs_tail": _improves_tail(value, raw),
            "value_or_mode_tail_safe": value["high_n_regret"] < 0.05
            and value["tail_real_quantile"] > 0.80
            and value["tail_gap"] > 0.75,
        }
        rows.append(row)
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Rank-Preservation Scorecard",
        "",
        "This file is generated from aggregate CSV artifacts. It audits the paper's rank-preservation requirement: high-N latent planning should preserve real-utility ordering or at least avoid selected-tail real-utility loss.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Raw high-N rank-preservation violations: `{summary['num_raw_rank_preservation_violations']}`",
        f"- Raw selected tails with low real-utility quality: `{summary['num_raw_tail_quality_bad']}`",
        f"- Calibrated or mode-aware tail repairs: `{summary['num_calibrated_or_mode_tail_repairs']}`",
        f"- Value-shaped or mode-aware tail repairs: `{summary['num_value_or_mode_tail_repairs']}`",
        f"- Value-shaped or mode-aware selected tails passing the toy safety proxy: `{summary['num_value_or_mode_tail_safe']}`",
        "",
        "## Rows",
        "",
        "| Family | Raw tail rank | Raw tail gap | Raw tail quantile | Raw regret | Raw violation | Cal/mode repair | Value/mode repair |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {raw_tail_rank_correlation:.4f} | {raw_latent_tail_real_gap:.4f} | "
            "{raw_tail_real_utility_quantile:.4f} | {raw_high_n_regret:.4f} | {raw_rank_preservation_violation} | "
            "{calibrated_or_mode_repairs_tail} | {value_or_mode_repairs_tail} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: this is a selected-tail diagnostic for toy artifacts. It does not certify a representation or planner outside these generated pools.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    axes[0].bar([i - 0.22 for i in x], [row["raw_tail_real_utility_quantile"] for row in rows], width=0.22, label="raw")
    axes[0].bar([i for i in x], [row["calibrated_tail_real_utility_quantile"] for row in rows], width=0.22, label="cal/mode")
    axes[0].bar([i + 0.22 for i in x], [row["value_tail_real_utility_quantile"] for row in rows], width=0.22, label="value/mode")
    axes[0].axhline(0.5, color="black", linewidth=0.9, linestyle="--")
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("Top-score tail real-utility quantile")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].scatter(
        [row["raw_tail_rank_correlation"] for row in rows],
        [row["raw_high_n_regret"] for row in rows],
        label="raw",
        marker="o",
    )
    axes[1].scatter(
        [row["value_tail_rank_correlation"] for row in rows],
        [row["value_high_n_regret"] for row in rows],
        label="value/mode",
        marker="s",
    )
    axes[1].axvline(0.15, color="black", linewidth=0.9, linestyle="--")
    axes[1].axhline(0.30, color="black", linewidth=0.9, linestyle=":")
    axes[1].set_xlabel("Tail rank correlation")
    axes[1].set_ylabel("High-N regret")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 17: rank-preservation requirement audit")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "rank_preservation_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "rank_preservation_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig17_rank_preservation_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "num_raw_rank_preservation_violations": int(sum(row["raw_rank_preservation_violation"] for row in rows)),
        "num_raw_tail_quality_bad": int(sum(row["raw_tail_quality_bad"] for row in rows)),
        "num_calibrated_or_mode_tail_repairs": int(sum(row["calibrated_or_mode_repairs_tail"] for row in rows)),
        "num_value_or_mode_tail_repairs": int(sum(row["value_or_mode_repairs_tail"] for row in rows)),
        "num_value_or_mode_tail_safe": int(sum(row["value_or_mode_tail_safe"] for row in rows)),
        "families": rows,
    }
    write_csv(out / "tables" / "rank_preservation_scorecard.csv", rows)
    write_json(out / "rank_preservation_scorecard_summary.json", summary)
    write_markdown(out / "rank_preservation_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig17_rank_preservation_scorecard.png", rows)


if __name__ == "__main__":
    main()
