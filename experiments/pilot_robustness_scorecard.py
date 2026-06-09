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


SPECS = [
    (
        "learned_jepa",
        "learned_jepa_calibration_budget_aggregate.csv",
        "calibrated_learned_latent",
        "tail_calibrated_learned_latent",
        "safe_tail_calibrated_learned_latent_no_value",
        "safe_tail_calibrated_learned_latent",
    ),
    (
        "visual_jepa",
        "visual_jepa_calibration_budget_aggregate.csv",
        "calibrated_visual_jepa",
        "tail_calibrated_visual_jepa",
        "safe_tail_calibrated_visual_jepa_no_value",
        "safe_tail_calibrated_visual_jepa",
    ),
]

CANONICAL_LEARNED_BUDGETS = [1, 2, 4, 6, 8, 12]


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename, ordinary, tail, no_value, safe in SPECS:
        path = out / "tables" / filename
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        n_max = int(df["N"].max())
        latest = df[df["N"] == n_max]
        for budget in sorted(int(item) for item in latest["pilot_states"].unique()):
            lookup = {
                scorer: latest[(latest["pilot_states"] == budget) & (latest["scorer"] == scorer)]
                for scorer in [ordinary, tail, no_value, safe]
            }
            if any(group.empty for group in lookup.values()):
                continue
            ordinary_real = float(lookup[ordinary].iloc[0]["exact_selected_real_mean"])
            tail_real = float(lookup[tail].iloc[0]["exact_selected_real_mean"])
            no_value_real = float(lookup[no_value].iloc[0]["exact_selected_real_mean"])
            safe_real = float(lookup[safe].iloc[0]["exact_selected_real_mean"])
            rows.append(
                {
                    "family": family,
                    "N": n_max,
                    "pilot_states": budget,
                    "ordinary_scorer": ordinary,
                    "tail_scorer": tail,
                    "safe_no_value_scorer": no_value,
                    "safe_value_scorer": safe,
                    "ordinary_high_n_real": ordinary_real,
                    "tail_high_n_real": tail_real,
                    "safe_no_value_high_n_real": no_value_real,
                    "safe_value_high_n_real": safe_real,
                    "tail_minus_ordinary": tail_real - ordinary_real,
                    "safe_no_value_minus_ordinary": no_value_real - ordinary_real,
                    "safe_value_minus_ordinary": safe_real - ordinary_real,
                    "safe_value_minus_no_value": safe_real - no_value_real,
                }
            )
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Pilot Robustness Scorecard",
        "",
        "This generated scorecard audits pilot-label budget sensitivity for learned and visual JEPA-style repairs.",
        "",
        "## Summary",
        "",
        f"- Learned budgets: `{summary['learned_budget_states']}`",
        f"- Visual budgets: `{summary['visual_budget_states']}`",
        f"- Learned canonical budget grid present: `{summary['learned_canonical_budgets_present']}`",
        f"- Visual budget rows present: `{summary['visual_budget_rows_present']}`",
        f"- No-value positive counts: `{summary['num_safe_no_value_positive_over_ordinary']}`",
        f"- Full safe positive counts: `{summary['num_safe_value_positive_over_ordinary']}`",
        "",
        "## Rows",
        "",
        "| Family | Pilot states | Ordinary | Tail | Safe no-value | Safe value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {pilot_states} | {ordinary_high_n_real:.4f} | {tail_high_n_real:.4f} | "
            "{safe_no_value_high_n_real:.4f} | {safe_value_high_n_real:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: budget robustness is measured on small pilot-label toy artifacts, not as a universal sample-complexity guarantee.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    for ax, family in zip(axes, ["learned_jepa", "visual_jepa"]):
        group = sorted([row for row in rows if row["family"] == family], key=lambda row: row["pilot_states"])
        if not group:
            continue
        x = [row["pilot_states"] for row in group]
        ax.plot(x, [row["ordinary_high_n_real"] for row in group], marker="o", label="ordinary")
        ax.plot(x, [row["tail_high_n_real"] for row in group], marker="o", label="tail")
        ax.plot(x, [row["safe_no_value_high_n_real"] for row in group], marker="o", label="safe no-value")
        ax.plot(x, [row["safe_value_high_n_real"] for row in group], marker="o", label="safe value")
        ax.set_title(family)
        ax.set_xlabel("Pilot states")
        ax.set_ylabel("High-N real utility")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Figure 33: pilot-label robustness")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    learned_budgets = sorted({int(row["pilot_states"]) for row in rows if row["family"] == "learned_jepa"})
    visual_budgets = sorted({int(row["pilot_states"]) for row in rows if row["family"] == "visual_jepa"})
    summary = {
        "table": str((out / "tables" / "pilot_robustness_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "pilot_robustness_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig33_pilot_robustness_scorecard.png").relative_to(out.parent)),
        "num_rows": len(rows),
        "learned_budget_states": learned_budgets,
        "visual_budget_states": visual_budgets,
        "learned_canonical_budgets_present": bool(set(CANONICAL_LEARNED_BUDGETS).issubset(set(learned_budgets))),
        "visual_budget_rows_present": bool(len(visual_budgets) >= 4),
        "num_safe_no_value_positive_over_ordinary": int(sum(row["safe_no_value_minus_ordinary"] > 0.0 for row in rows)),
        "num_safe_value_positive_over_ordinary": int(sum(row["safe_value_minus_ordinary"] > 0.0 for row in rows)),
        "pilot_robustness_guard_passed": bool(
            set(CANONICAL_LEARNED_BUDGETS).issubset(set(learned_budgets))
            and len(visual_budgets) >= 4
            and any(row["family"] == "learned_jepa" and row["safe_no_value_scorer"] for row in rows)
            and any(row["family"] == "visual_jepa" and row["safe_no_value_scorer"] for row in rows)
        ),
        "rows": rows,
    }
    write_csv(out / "tables" / "pilot_robustness_scorecard.csv", rows or [{"family": "", "pilot_states": ""}])
    write_json(out / "pilot_robustness_scorecard_summary.json", summary)
    write_markdown(out / "pilot_robustness_scorecard.md", rows, summary)
    if rows:
        plot_scorecard(out / "figures" / "fig33_pilot_robustness_scorecard.png", rows)


if __name__ == "__main__":
    main()
