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


AGGREGATES = [
    ("controlled_latent_distortion", "latent_distortion_aggregate.csv"),
    ("learned_jepa", "learned_jepa_aggregate.csv"),
    ("visual_jepa", "visual_jepa_aggregate.csv"),
    ("multimodal_latent", "multimodal_latent_aggregate.csv"),
    ("observability_ablation", "observability_ablation_aggregate.csv"),
    ("representation_comparison", "representation_comparison_aggregate.csv"),
]


def _metric(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df:
        raise ValueError(f"missing required metric {name}")
    return pd.to_numeric(df[name], errors="coerce")


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename in AGGREGATES:
        df = pd.read_csv(out / "tables" / filename)
        real = _metric(df, "exact_vs_mc_real_mae_mean")
        score = _metric(df, "exact_vs_mc_score_mae_mean")
        regret = _metric(df, "high_n_regret_mean")
        tail_rank = _metric(df, "tail_rank_correlation_mean")
        rows.append(
            {
                "family": family,
                "aggregate_csv": str((out / "tables" / filename).relative_to(out.parent)),
                "num_rows": int(len(df)),
                "num_scorers": int(df["scorer"].nunique()),
                "max_exact_vs_mc_real_mae": float(real.max()),
                "mean_exact_vs_mc_real_mae": float(real.mean()),
                "max_exact_vs_mc_score_mae": float(score.max()),
                "mean_exact_vs_mc_score_mae": float(score.mean()),
                "max_high_n_regret": float(regret.max()),
                "min_tail_rank_correlation": float(tail_rank.min()),
                "all_real_mae_below_0_03": bool(real.max() < 0.03),
                "all_score_mae_below_0_03": bool(score.max() < 0.03),
            }
        )
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Exact-Law Validation Scorecard",
        "",
        "This file is generated from aggregate CSV artifacts. It checks whether Monte Carlo selected-utility estimates agree with the exact finite-pool Best-of-N law.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Total aggregate rows audited: `{summary['total_rows']}`",
        f"- Max exact-vs-MC real-utility MAE: `{summary['max_exact_vs_mc_real_mae']:.6f}`",
        f"- Max exact-vs-MC selected-score MAE: `{summary['max_exact_vs_mc_score_mae']:.6f}`",
        f"- Families below real-MAE threshold 0.03: `{summary['num_real_mae_below_0_03']}`",
        f"- Families below score-MAE threshold 0.03: `{summary['num_score_mae_below_0_03']}`",
        "",
        "## Rows",
        "",
        "| Family | Rows | Scorers | Max real MAE | Mean real MAE | Max score MAE | Mean score MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {num_rows} | {num_scorers} | {max_exact_vs_mc_real_mae:.6f} | "
            "{mean_exact_vs_mc_real_mae:.6f} | {max_exact_vs_mc_score_mae:.6f} | "
            "{mean_exact_vs_mc_score_mae:.6f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: Monte Carlo is used as a check. Exact finite-pool curves are the source of monotonic selected-score claims.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    fig, ax = plt.subplots(figsize=(7.4, 3.8), constrained_layout=True)
    x = list(range(len(rows)))
    ax.bar([i - 0.18 for i in x], [row["max_exact_vs_mc_real_mae"] for row in rows], width=0.36, label="real utility MAE")
    ax.bar([i + 0.18 for i in x], [row["max_exact_vs_mc_score_mae"] for row in rows], width=0.36, label="selected score MAE")
    ax.axhline(0.03, color="black", linewidth=0.9, linestyle="--", label="0.03 threshold")
    ax.set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Max exact-vs-MC MAE")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle("Figure 11: exact-law validation scorecard")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "exact_law_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "exact_law_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig11_exact_law_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "total_rows": int(sum(row["num_rows"] for row in rows)),
        "max_exact_vs_mc_real_mae": float(max(row["max_exact_vs_mc_real_mae"] for row in rows)),
        "max_exact_vs_mc_score_mae": float(max(row["max_exact_vs_mc_score_mae"] for row in rows)),
        "num_real_mae_below_0_03": int(sum(row["all_real_mae_below_0_03"] for row in rows)),
        "num_score_mae_below_0_03": int(sum(row["all_score_mae_below_0_03"] for row in rows)),
        "families": rows,
    }
    write_csv(out / "tables" / "exact_law_scorecard.csv", rows)
    write_json(out / "exact_law_scorecard_summary.json", summary)
    write_markdown(out / "exact_law_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig11_exact_law_scorecard.png", rows)


if __name__ == "__main__":
    main()
