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


def _rows_for(df: pd.DataFrame, scorer: str) -> pd.DataFrame:
    group = df[df["scorer"] == scorer].sort_values("N")
    if group.empty:
        raise ValueError(f"missing scorer={scorer}")
    return group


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
    for family, filename, raw_scorer, calibrated_scorer, value_scorer in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        raw_curve = _rows_for(df, raw_scorer)
        n_max = int(raw_curve["N"].max())
        peak_idx = raw_curve["exact_selected_real_mean"].astype(float).idxmax()
        peak = raw_curve.loc[peak_idx]
        high = _row(df, raw_scorer, n_max)
        calibrated_high = _row(df, calibrated_scorer, n_max)
        value_high = _row(df, value_scorer, n_max)
        peak_n = int(peak["N"])
        peak_real = _f(peak, "exact_selected_real_mean")
        high_real = _f(high, "exact_selected_real_mean")
        peak_score = _f(peak, "exact_selected_score_mean")
        high_score = _f(high, "exact_selected_score_mean")
        overselect_loss = peak_real - high_real
        score_gain_after_peak = high_score - peak_score
        stop_rule_n = _f(high, "stop_rule_n_mean")
        rows.append(
            {
                "family": family,
                "aggregate_csv": str((out / "tables" / filename).relative_to(out.parent)),
                "raw_scorer": raw_scorer,
                "calibrated_or_mode_scorer": calibrated_scorer,
                "value_or_mode_scorer": value_scorer,
                "N_peak_real": peak_n,
                "N_high": n_max,
                "peak_real_utility": peak_real,
                "high_n_real_utility": high_real,
                "overselection_loss": overselect_loss,
                "peak_latent_score": peak_score,
                "high_n_latent_score": high_score,
                "score_gain_after_real_peak": score_gain_after_peak,
                "high_n_regret": _f(high, "high_n_regret_mean"),
                "stop_rule_n": stop_rule_n,
                "real_peak_before_high_n": bool(peak_n < n_max),
                "overselection_loss_gt_0_03": bool(overselect_loss > 0.03),
                "severe_overselection_loss": bool(overselect_loss > 0.50),
                "score_keeps_improving_after_peak": bool(score_gain_after_peak > 0.0),
                "stop_rule_before_high_n": bool(stop_rule_n < n_max),
                "stop_rule_near_real_peak": bool(stop_rule_n <= max(float(peak_n * 2), 2.0)),
                "calibrated_or_mode_high_n_real": _f(calibrated_high, "exact_selected_real_mean"),
                "value_or_mode_high_n_real": _f(value_high, "exact_selected_real_mean"),
                "calibrated_or_mode_minus_raw_high_n": _f(calibrated_high, "exact_selected_real_mean") - high_real,
                "value_or_mode_minus_raw_high_n": _f(value_high, "exact_selected_real_mean") - high_real,
            }
        )
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Overselection Scorecard",
        "",
        "This file is generated from aggregate CSV artifacts. It audits whether real utility peaks at a smaller candidate count while latent score keeps improving up to high `N`.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Raw families whose real-utility peak occurs before high `N`: `{summary['num_raw_real_peak_before_high_n']}`",
        f"- Raw families with over-selection loss above 0.03: `{summary['num_raw_overselection_loss_gt_0_03']}`",
        f"- Raw families with severe over-selection loss above 0.50: `{summary['num_raw_severe_overselection_loss']}`",
        f"- Raw families where score keeps improving after the real peak: `{summary['num_raw_score_keeps_improving_after_peak']}`",
        f"- Raw families whose stop rule triggers before high `N`: `{summary['num_raw_stop_before_high_n']}`",
        f"- Value-shaped or mode-aware high-N repairs: `{summary['num_value_or_mode_high_n_repairs']}`",
        "",
        "## Rows",
        "",
        "| Family | Peak N | High N | Peak real | High-N real | Overselect loss | Score gain after peak | Stop rule N | Value/mode repair |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {N_peak_real} | {N_high} | {peak_real_utility:.4f} | {high_n_real_utility:.4f} | "
            "{overselection_loss:.4f} | {score_gain_after_real_peak:.4f} | {stop_rule_n:.2f} | "
            "{value_or_mode_minus_raw_high_n:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: over-selection loss is measured on finite toy candidate pools. It is a diagnostic for these artifacts, not a universal stopping guarantee.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    axes[0].bar([i - 0.18 for i in x], [row["overselection_loss"] for row in rows], width=0.36, label="real loss after peak")
    axes[0].bar([i + 0.18 for i in x], [row["score_gain_after_real_peak"] for row in rows], width=0.36, label="score gain after peak")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("High-N minus peak effect")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar([i - 0.18 for i in x], [row["N_peak_real"] for row in rows], width=0.36, label="real peak N")
    axes[1].bar([i + 0.18 for i in x], [row["stop_rule_n"] for row in rows], width=0.36, label="stop-rule N")
    axes[1].axhline(64, color="black", linewidth=0.8, linestyle=":", label="high N")
    axes[1].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("Candidate count")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 19: over-selection after real-utility peak")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "overselection_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "overselection_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig19_overselection_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "num_raw_real_peak_before_high_n": int(sum(row["real_peak_before_high_n"] for row in rows)),
        "num_raw_overselection_loss_gt_0_03": int(sum(row["overselection_loss_gt_0_03"] for row in rows)),
        "num_raw_severe_overselection_loss": int(sum(row["severe_overselection_loss"] for row in rows)),
        "num_raw_score_keeps_improving_after_peak": int(sum(row["score_keeps_improving_after_peak"] for row in rows)),
        "num_raw_stop_before_high_n": int(sum(row["stop_rule_before_high_n"] for row in rows)),
        "num_raw_stop_near_real_peak": int(sum(row["stop_rule_near_real_peak"] for row in rows)),
        "num_calibrated_or_mode_high_n_repairs": int(sum(row["calibrated_or_mode_minus_raw_high_n"] > 0.20 for row in rows)),
        "num_value_or_mode_high_n_repairs": int(sum(row["value_or_mode_minus_raw_high_n"] > 0.25 for row in rows)),
        "families": rows,
    }
    write_csv(out / "tables" / "overselection_scorecard.csv", rows)
    write_json(out / "overselection_scorecard_summary.json", summary)
    write_markdown(out / "overselection_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig19_overselection_scorecard.png", rows)


if __name__ == "__main__":
    main()
