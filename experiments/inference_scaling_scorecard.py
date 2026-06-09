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


def _rows_for(df: pd.DataFrame, scorer: str) -> pd.DataFrame:
    group = df[df["scorer"] == scorer].sort_values("N")
    if group.empty:
        raise ValueError(f"missing scorer={scorer}")
    return group


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename, raw_scorer, calibrated_scorer, value_scorer in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        n_values = sorted(int(n) for n in df["N"].unique())
        n_min = int(n_values[0])
        n_max = int(n_values[-1])
        raw_curve = _rows_for(df, raw_scorer)
        raw_1 = _row(df, raw_scorer, n_min)
        raw_max = _row(df, raw_scorer, n_max)
        calibrated_max = _row(df, calibrated_scorer, n_max)
        value_max = _row(df, value_scorer, n_max)
        raw_steps = raw_curve[raw_curve["N"] > n_min]
        negative_real_marginal_steps = int((raw_steps["marginal_real_per_additional_candidate_mean"].astype(float) < 0.0).sum())
        severe_negative_real_marginal_steps = int((raw_steps["marginal_real_per_additional_candidate_mean"].astype(float) < -0.005).sum())
        positive_score_marginal_steps = int((raw_steps["marginal_selected_score_mean"].astype(float) > 0.0).sum())
        raw_high_real = _f(raw_max, "exact_selected_real_mean")
        row = {
            "family": family,
            "aggregate_csv": str((out / "tables" / filename).relative_to(out.parent)),
            "N_min": n_min,
            "N_max": n_max,
            "num_doubling_steps": int(len(n_values) - 1),
            "raw_scorer": raw_scorer,
            "calibrated_or_mode_scorer": calibrated_scorer,
            "value_or_mode_scorer": value_scorer,
            "raw_score_gain": _f(raw_max, "exact_selected_score_mean") - _f(raw_1, "exact_selected_score_mean"),
            "raw_real_change": raw_high_real - _f(raw_1, "exact_selected_real_mean"),
            "raw_high_n_regret": _f(raw_max, "high_n_regret_mean"),
            "raw_stop_rule_n": _f(raw_max, "stop_rule_n_mean"),
            "negative_real_marginal_steps": negative_real_marginal_steps,
            "severe_negative_real_marginal_steps": severe_negative_real_marginal_steps,
            "positive_score_marginal_steps": positive_score_marginal_steps,
            "score_improves_all_steps": bool(positive_score_marginal_steps == len(raw_steps)),
            "score_up_utility_down": bool(
                _f(raw_max, "exact_selected_score_mean") - _f(raw_1, "exact_selected_score_mean") > 0.0
                and raw_high_real - _f(raw_1, "exact_selected_real_mean") < 0.0
            ),
            "any_negative_real_marginal_after_more_n": bool(negative_real_marginal_steps > 0),
            "stop_rule_before_high_n": bool(_f(raw_max, "stop_rule_n_mean") < n_max),
            "calibrated_or_mode_high_n_real": _f(calibrated_max, "exact_selected_real_mean"),
            "value_or_mode_high_n_real": _f(value_max, "exact_selected_real_mean"),
            "calibrated_or_mode_minus_raw": _f(calibrated_max, "exact_selected_real_mean") - raw_high_real,
            "value_or_mode_minus_raw": _f(value_max, "exact_selected_real_mean") - raw_high_real,
        }
        rows.append(row)
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Inference-Scaling Scorecard",
        "",
        "This file is generated from aggregate CSV artifacts. It audits whether adding candidates keeps improving latent score after real-utility gains have stalled or reversed.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Raw families with positive latent-score gain: `{summary['num_raw_positive_score_gain']}`",
        f"- Raw families where score improves at every doubling step: `{summary['num_raw_score_improves_all_steps']}`",
        f"- Raw score-up/utility-down families: `{summary['num_raw_score_up_utility_down']}`",
        f"- Raw families with any negative real marginal step: `{summary['num_raw_any_negative_real_marginal']}`",
        f"- Raw families whose stop rule is before high N: `{summary['num_raw_stop_before_high_n']}`",
        f"- Calibrated or mode-aware high-N repairs: `{summary['num_calibrated_or_mode_high_n_repairs']}`",
        f"- Value-shaped or mode-aware high-N repairs: `{summary['num_value_or_mode_high_n_repairs']}`",
        "",
        "## Rows",
        "",
        "| Family | Score gain | Real change | Negative marginal steps | Stop rule N | Raw regret | Cal/mode repair | Value/mode repair |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {raw_score_gain:.4f} | {raw_real_change:.4f} | {negative_real_marginal_steps} | "
            "{raw_stop_rule_n:.2f} | {raw_high_n_regret:.4f} | {calibrated_or_mode_minus_raw:.4f} | "
            "{value_or_mode_minus_raw:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: this is a finite-pool toy audit of inference scaling. It is not a runtime policy for unvalidated physical systems.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    axes[0].bar([i - 0.18 for i in x], [row["raw_score_gain"] for row in rows], width=0.36, label="raw score gain")
    axes[0].bar([i + 0.18 for i in x], [row["raw_real_change"] for row in rows], width=0.36, label="raw real change")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("N=1 to high-N change")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar([i - 0.18 for i in x], [row["negative_real_marginal_steps"] for row in rows], width=0.36, label="negative real marginal steps")
    axes[1].bar([i + 0.18 for i in x], [row["raw_stop_rule_n"] for row in rows], width=0.36, label="stop-rule N")
    axes[1].axhline(64, color="black", linewidth=0.8, linestyle=":", label="high N")
    axes[1].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("Count / N")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 18: inference-scaling marginal value audit")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "inference_scaling_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "inference_scaling_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig18_inference_scaling_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "num_raw_positive_score_gain": int(sum(row["raw_score_gain"] > 0.0 for row in rows)),
        "num_raw_score_improves_all_steps": int(sum(row["score_improves_all_steps"] for row in rows)),
        "num_raw_score_up_utility_down": int(sum(row["score_up_utility_down"] for row in rows)),
        "num_raw_any_negative_real_marginal": int(sum(row["any_negative_real_marginal_after_more_n"] for row in rows)),
        "num_raw_severe_negative_real_marginal": int(sum(row["severe_negative_real_marginal_steps"] >= 3 for row in rows)),
        "num_raw_stop_before_high_n": int(sum(row["stop_rule_before_high_n"] for row in rows)),
        "num_calibrated_or_mode_high_n_repairs": int(sum(row["calibrated_or_mode_minus_raw"] > 0.20 for row in rows)),
        "num_value_or_mode_high_n_repairs": int(sum(row["value_or_mode_minus_raw"] > 0.25 for row in rows)),
        "families": rows,
    }
    write_csv(out / "tables" / "inference_scaling_scorecard.csv", rows)
    write_json(out / "inference_scaling_scorecard_summary.json", summary)
    write_markdown(out / "inference_scaling_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig18_inference_scaling_scorecard.png", rows)


if __name__ == "__main__":
    main()
