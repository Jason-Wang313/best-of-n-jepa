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
    ("controlled_shortcut", "latent_distortion_aggregate.csv", "shortcut_latent", "calibrated_shortcut_latent", "tail_calibrated_shortcut_latent", "uncertainty_calibrated_shortcut_latent", "fp_penalized_shortcut_latent", "safe_tail_calibrated_shortcut_latent"),
    ("learned_jepa", "learned_jepa_aggregate.csv", "learned_jepa_latent", "calibrated_learned_latent", "tail_calibrated_learned_latent", "uncertainty_calibrated_learned_latent", "fp_penalized_learned_latent", "safe_tail_calibrated_learned_latent"),
    ("visual_jepa", "visual_jepa_aggregate.csv", "visual_jepa_latent", "calibrated_visual_jepa", "tail_calibrated_visual_jepa", "uncertainty_calibrated_visual_jepa", "fp_penalized_visual_jepa", "safe_tail_calibrated_visual_jepa"),
    ("multimodal_latent", "multimodal_latent_aggregate.csv", "collapsed_optimistic_latent", "calibrated_multimodal_latent", "tail_calibrated_multimodal_latent", "uncertainty_calibrated_multimodal_latent", "fp_penalized_multimodal_latent", "safe_tail_calibrated_multimodal_latent"),
    ("representation_comparison", "representation_comparison_aggregate.csv", "jepa_latent_distance", "calibrated_latent", "tail_calibrated_latent", "uncertainty_calibrated_latent", "fp_penalized_latent", "safe_tail_calibrated_latent"),
]


def _row(df: pd.DataFrame, scorer: str, n: int) -> pd.Series:
    group = df[(df["scorer"] == scorer) & (df["N"] == int(n))]
    if group.empty:
        raise ValueError(f"missing scorer={scorer} N={n}")
    return group.iloc[0]


def _f(row: pd.Series, key: str) -> float:
    if key not in row or pd.isna(row[key]):
        raise ValueError(f"missing metric {key}")
    return float(row[key])


def _ablation_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename, raw, ordinary, tail, uncertainty, fp, safe in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        n_max = int(df["N"].max())
        raw_row = _row(df, raw, n_max)
        ordinary_row = _row(df, ordinary, n_max)
        tail_row = _row(df, tail, n_max)
        uncertainty_row = _row(df, uncertainty, n_max)
        fp_row = _row(df, fp, n_max)
        safe_row = _row(df, safe, n_max)
        raw_real = _f(raw_row, "exact_selected_real_mean")
        ordinary_real = _f(ordinary_row, "exact_selected_real_mean")
        tail_real = _f(tail_row, "exact_selected_real_mean")
        uncertainty_real = _f(uncertainty_row, "exact_selected_real_mean")
        fp_real = _f(fp_row, "exact_selected_real_mean")
        safe_real = _f(safe_row, "exact_selected_real_mean")
        rows.append(
            {
                "row_type": "ablation",
                "family": family,
                "N": n_max,
                "pilot_states": "",
                "raw_scorer": raw,
                "ordinary_scorer": ordinary,
                "tail_scorer": tail,
                "uncertainty_scorer": uncertainty,
                "false_positive_scorer": fp,
                "safe_scorer": safe,
                "raw_high_n_real": raw_real,
                "ordinary_high_n_real": ordinary_real,
                "tail_high_n_real": tail_real,
                "uncertainty_high_n_real": uncertainty_real,
                "false_positive_high_n_real": fp_real,
                "safe_high_n_real": safe_real,
                "ordinary_minus_raw": ordinary_real - raw_real,
                "tail_increment_over_ordinary": tail_real - ordinary_real,
                "uncertainty_increment_over_tail": uncertainty_real - tail_real,
                "false_positive_increment_over_tail": fp_real - tail_real,
                "full_safe_increment_over_tail": safe_real - tail_real,
                "safe_minus_raw": safe_real - raw_real,
                "safe_high_n_regret": _f(safe_row, "high_n_regret_mean"),
                "safe_tail_bottom_quartile_rate": _f(safe_row, "tail_bottom_quartile_rate_mean"),
                "safe_tail_real_utility_quantile": _f(safe_row, "tail_real_utility_quantile_mean"),
            }
        )
    return rows


def _budget_rows(out: Path) -> list[dict]:
    path = out / "tables" / "learned_jepa_calibration_budget_aggregate.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if df.empty:
        return []
    n_max = int(df["N"].max())
    rows = []
    raw_lookup = {}
    for scorer in ["calibrated_learned_latent", "tail_calibrated_learned_latent", "safe_tail_calibrated_learned_latent"]:
        group = df[(df["scorer"] == scorer) & (df["N"] == n_max)]
        for _, item in group.iterrows():
            raw_lookup[(scorer, int(item["pilot_states"]))] = float(item["exact_selected_real_mean"])
    for budget in sorted({int(item) for item in df["pilot_states"].unique()}):
        rows.append(
            {
                "row_type": "pilot_budget",
                "family": "learned_jepa",
                "N": n_max,
                "pilot_states": budget,
                "raw_scorer": "",
                "ordinary_scorer": "calibrated_learned_latent",
                "tail_scorer": "tail_calibrated_learned_latent",
                "uncertainty_scorer": "",
                "false_positive_scorer": "",
                "safe_scorer": "safe_tail_calibrated_learned_latent",
                "raw_high_n_real": "",
                "ordinary_high_n_real": raw_lookup.get(("calibrated_learned_latent", budget), float("nan")),
                "tail_high_n_real": raw_lookup.get(("tail_calibrated_learned_latent", budget), float("nan")),
                "uncertainty_high_n_real": "",
                "false_positive_high_n_real": "",
                "safe_high_n_real": raw_lookup.get(("safe_tail_calibrated_learned_latent", budget), float("nan")),
                "ordinary_minus_raw": "",
                "tail_increment_over_ordinary": raw_lookup.get(("tail_calibrated_learned_latent", budget), float("nan"))
                - raw_lookup.get(("calibrated_learned_latent", budget), float("nan")),
                "uncertainty_increment_over_tail": "",
                "false_positive_increment_over_tail": "",
                "full_safe_increment_over_tail": raw_lookup.get(("safe_tail_calibrated_learned_latent", budget), float("nan"))
                - raw_lookup.get(("tail_calibrated_learned_latent", budget), float("nan")),
                "safe_minus_raw": "",
                "safe_high_n_regret": "",
                "safe_tail_bottom_quartile_rate": "",
                "safe_tail_real_utility_quantile": "",
            }
        )
    return rows


def scorecard_rows(out: Path) -> list[dict]:
    return _ablation_rows(out) + _budget_rows(out)


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    ablations = [row for row in rows if row["row_type"] == "ablation"]
    budgets = [row for row in rows if row["row_type"] == "pilot_budget"]
    lines = [
        "# Repair Ablation Scorecard",
        "",
        "This generated scorecard attributes high-N repair to ordinary calibration, selected-tail weighting, uncertainty lower-confidence scoring, false-positive penalties, and the full safe scorer.",
        "",
        "## Summary",
        "",
        f"- Ablation families: `{summary['num_ablation_families']}`",
        f"- Full safe scorer beats ordinary calibration in: `{summary['num_safe_beats_ordinary']}` families",
        f"- Full safe scorer beats tail-only calibration in: `{summary['num_safe_beats_tail']}` families",
        f"- Learned JEPA safe beats tail-only: `{summary['learned_jepa_safe_beats_tail']}`",
        f"- Visual JEPA safe beats tail-only: `{summary['visual_jepa_safe_beats_tail']}`",
        f"- Pilot budgets audited: `{summary['pilot_budget_states']}`",
        "",
        "## Ablations",
        "",
        "| Family | Ordinary-raw | Tail increment | Uncertainty increment | FP increment | Full safe increment | Safe-raw |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ablations:
        lines.append(
            "| {family} | {ordinary_minus_raw:.4f} | {tail_increment_over_ordinary:.4f} | "
            "{uncertainty_increment_over_tail:.4f} | {false_positive_increment_over_tail:.4f} | "
            "{full_safe_increment_over_tail:.4f} | {safe_minus_raw:.4f} |".format(**row)
        )
    if budgets:
        lines.extend(["", "## Pilot Budget Robustness", "", "| Pilot states | Ordinary | Tail | Safe | Safe-tail |", "|---:|---:|---:|---:|---:|"])
        for row in budgets:
            lines.append(
                "| {pilot_states} | {ordinary_high_n_real:.4f} | {tail_high_n_real:.4f} | "
                "{safe_high_n_real:.4f} | {full_safe_increment_over_tail:.4f} |".format(**row)
            )
    lines.append("")
    lines.append("Boundary: ablations reuse fitted toy artifacts and do not tune hyperparameters on eval utilities.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    ablations = [row for row in rows if row["row_type"] == "ablation"]
    budgets = [row for row in rows if row["row_type"] == "pilot_budget"]
    families = [row["family"] for row in ablations]
    x = list(range(len(ablations)))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    axes[0].bar([i - 0.18 for i in x], [row["tail_increment_over_ordinary"] for row in ablations], width=0.18, label="tail")
    axes[0].bar([i for i in x], [row["uncertainty_increment_over_tail"] for row in ablations], width=0.18, label="uncertainty")
    axes[0].bar([i + 0.18 for i in x], [row["false_positive_increment_over_tail"] for row in ablations], width=0.18, label="FP")
    axes[0].bar([i + 0.36 for i in x], [row["full_safe_increment_over_tail"] for row in ablations], width=0.18, label="full")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("High-N real utility increment")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    if budgets:
        budget_x = [int(row["pilot_states"]) for row in budgets]
        axes[1].plot(budget_x, [float(row["ordinary_high_n_real"]) for row in budgets], marker="o", label="ordinary")
        axes[1].plot(budget_x, [float(row["tail_high_n_real"]) for row in budgets], marker="o", label="tail")
        axes[1].plot(budget_x, [float(row["safe_high_n_real"]) for row in budgets], marker="o", label="safe")
    axes[1].set_xlabel("Pilot states")
    axes[1].set_ylabel("Learned JEPA high-N real utility")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 24: repair ablations and pilot-budget robustness")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    ablations = [row for row in rows if row["row_type"] == "ablation"]
    budgets = [row for row in rows if row["row_type"] == "pilot_budget"]
    by_family = {row["family"]: row for row in ablations}
    summary = {
        "table": str((out / "tables" / "repair_ablation_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "repair_ablation_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig24_repair_ablation_scorecard.png").relative_to(out.parent)),
        "num_ablation_families": len(ablations),
        "num_safe_beats_ordinary": int(sum(row["safe_high_n_real"] > row["ordinary_high_n_real"] for row in ablations)),
        "num_safe_beats_tail": int(sum(row["safe_high_n_real"] > row["tail_high_n_real"] for row in ablations)),
        "learned_jepa_safe_beats_tail": bool(by_family["learned_jepa"]["safe_high_n_real"] > by_family["learned_jepa"]["tail_high_n_real"]),
        "visual_jepa_safe_beats_tail": bool(by_family["visual_jepa"]["safe_high_n_real"] > by_family["visual_jepa"]["tail_high_n_real"]),
        "mean_full_safe_increment_over_tail": float(sum(row["full_safe_increment_over_tail"] for row in ablations) / len(ablations)),
        "pilot_budget_states": [int(row["pilot_states"]) for row in budgets],
        "pilot_budget_rows": budgets,
        "families": ablations,
    }
    write_csv(out / "tables" / "repair_ablation_scorecard.csv", rows)
    write_json(out / "repair_ablation_scorecard_summary.json", summary)
    write_markdown(out / "repair_ablation_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig24_repair_ablation_scorecard.png", rows)


if __name__ == "__main__":
    main()
