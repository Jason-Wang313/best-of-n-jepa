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


def _increase_lower(later: pd.Series, earlier: pd.Series, metric: str) -> float:
    return _f(later, f"{metric}_lo") - _f(earlier, f"{metric}_hi")


def _change_upper(later: pd.Series, earlier: pd.Series, metric: str) -> float:
    return _f(later, f"{metric}_hi") - _f(earlier, f"{metric}_lo")


def _repair_lower(repair: pd.Series, raw: pd.Series) -> float:
    return _f(repair, "exact_selected_real_lo") - _f(raw, "exact_selected_real_hi")


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename, raw_scorer, calibrated_scorer, value_scorer in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        n_min = int(df["N"].min())
        n_max = int(df["N"].max())
        raw_1 = _row(df, raw_scorer, n_min)
        raw_high = _row(df, raw_scorer, n_max)
        calibrated_high = _row(df, calibrated_scorer, n_max)
        value_high = _row(df, value_scorer, n_max)

        score_gain_lower = _increase_lower(raw_high, raw_1, "exact_selected_score")
        real_change_upper = _change_upper(raw_high, raw_1, "exact_selected_real")
        regret_lower = _f(raw_high, "high_n_regret_lo")
        tail_rank_upper = _f(raw_high, "tail_rank_correlation_hi")
        exact_law_mae_upper = _f(raw_high, "exact_vs_mc_real_mae_hi")
        calibrated_repair_lower = _repair_lower(calibrated_high, raw_high)
        value_repair_lower = _repair_lower(value_high, raw_high)

        rows.append(
            {
                "family": family,
                "aggregate_csv": str((out / "tables" / filename).relative_to(out.parent)),
                "raw_scorer": raw_scorer,
                "calibrated_or_mode_scorer": calibrated_scorer,
                "value_or_mode_scorer": value_scorer,
                "N_min": n_min,
                "N_high": n_max,
                "score_gain_lower": score_gain_lower,
                "real_change_upper": real_change_upper,
                "high_n_regret_lower": regret_lower,
                "tail_rank_upper": tail_rank_upper,
                "exact_law_mae_upper": exact_law_mae_upper,
                "calibrated_or_mode_repair_lower": calibrated_repair_lower,
                "value_or_mode_repair_lower": value_repair_lower,
                "robust_score_gain": bool(score_gain_lower > 0.0),
                "robust_real_drop": bool(real_change_upper < 0.0),
                "robust_large_regret": bool(regret_lower > 0.30),
                "robust_weak_tail_rank": bool(tail_rank_upper < 0.15),
                "robust_exact_law": bool(exact_law_mae_upper < 0.03),
                "robust_calibrated_or_mode_repair": bool(calibrated_repair_lower > 0.0),
                "robust_value_or_mode_repair": bool(value_repair_lower > 0.0),
                "robust_hallucination_margin": bool(score_gain_lower > 0.0 and real_change_upper < 0.0 and regret_lower > 0.30 and tail_rank_upper < 0.15),
            }
        )
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Claim Margin Scorecard",
        "",
        "This generated scorecard uses conservative interval arithmetic on aggregate CSV artifacts. It reports lower bounds for score gains and repair effects, and upper bounds for real-utility change, tail rank, and exact-law error.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Robust score-gain families: `{summary['num_robust_score_gain']}`",
        f"- Robust real-drop families: `{summary['num_robust_real_drop']}`",
        f"- Robust hallucination-margin families: `{summary['num_robust_hallucination_margin']}`",
        f"- Robust calibrated/mode repair families: `{summary['num_robust_calibrated_or_mode_repair']}`",
        f"- Robust value/mode repair families: `{summary['num_robust_value_or_mode_repair']}`",
        f"- Learned JEPA robust hallucination margin: `{summary['learned_jepa_robust_hallucination_margin']}`",
        f"- Visual JEPA robust hallucination margin: `{summary['visual_jepa_robust_hallucination_margin']}`",
        "",
        "## Rows",
        "",
        "| Family | Score gain lower | Real change upper | Regret lower | Tail-rank upper | Cal/mode repair lower | Value/mode repair lower | Exact-law MAE upper |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {score_gain_lower:.4f} | {real_change_upper:.4f} | {high_n_regret_lower:.4f} | "
            "{tail_rank_upper:.4f} | {calibrated_or_mode_repair_lower:.4f} | {value_or_mode_repair_lower:.4f} | "
            "{exact_law_mae_upper:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: these margins are conservative checks over small CPU-toy seed intervals. They strengthen toy claims but do not constitute benchmark or robot validation.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    axes[0].bar([i - 0.18 for i in x], [row["score_gain_lower"] for row in rows], width=0.36, label="score gain lower")
    axes[0].bar([i + 0.18 for i in x], [row["real_change_upper"] for row in rows], width=0.36, label="real change upper")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("Conservative interval margin")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar([i - 0.18 for i in x], [row["calibrated_or_mode_repair_lower"] for row in rows], width=0.36, label="cal/mode repair lower")
    axes[1].bar([i + 0.18 for i in x], [row["value_or_mode_repair_lower"] for row in rows], width=0.36, label="value/mode repair lower")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("Conservative repair margin")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 21: conservative claim margins")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    by_family = {row["family"]: row for row in rows}
    summary = {
        "table": str((out / "tables" / "claim_margin_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "claim_margin_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig21_claim_margin_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "num_robust_score_gain": int(sum(row["robust_score_gain"] for row in rows)),
        "num_robust_real_drop": int(sum(row["robust_real_drop"] for row in rows)),
        "num_robust_large_regret": int(sum(row["robust_large_regret"] for row in rows)),
        "num_robust_weak_tail_rank": int(sum(row["robust_weak_tail_rank"] for row in rows)),
        "num_robust_exact_law": int(sum(row["robust_exact_law"] for row in rows)),
        "num_robust_calibrated_or_mode_repair": int(sum(row["robust_calibrated_or_mode_repair"] for row in rows)),
        "num_robust_value_or_mode_repair": int(sum(row["robust_value_or_mode_repair"] for row in rows)),
        "num_robust_hallucination_margin": int(sum(row["robust_hallucination_margin"] for row in rows)),
        "learned_jepa_robust_hallucination_margin": bool(by_family["learned_jepa"]["robust_hallucination_margin"]),
        "visual_jepa_robust_hallucination_margin": bool(by_family["visual_jepa"]["robust_hallucination_margin"]),
        "learned_jepa_calibrated_repair_lower": float(by_family["learned_jepa"]["calibrated_or_mode_repair_lower"]),
        "learned_jepa_safe_repair_lower": float(by_family["learned_jepa"]["calibrated_or_mode_repair_lower"]),
        "visual_jepa_safe_repair_lower": float(by_family["visual_jepa"]["calibrated_or_mode_repair_lower"]),
        "learned_jepa_value_repair_lower": float(by_family["learned_jepa"]["value_or_mode_repair_lower"]),
        "families": rows,
    }
    write_csv(out / "tables" / "claim_margin_scorecard.csv", rows)
    write_json(out / "claim_margin_scorecard_summary.json", summary)
    write_markdown(out / "claim_margin_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig21_claim_margin_scorecard.png", rows)


if __name__ == "__main__":
    main()
