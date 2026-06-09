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


FAMILIES = [
    (
        "learned_jepa",
        "learned_jepa_aggregate.csv",
        "learned_jepa_summary.json",
        "learned_jepa_latent",
        "safe_tail_calibrated_learned_latent_no_value",
        "safe_tail_calibrated_learned_latent",
    ),
    (
        "visual_jepa",
        "visual_jepa_aggregate.csv",
        "visual_jepa_summary.json",
        "visual_jepa_latent",
        "safe_tail_calibrated_visual_jepa_no_value",
        "safe_tail_calibrated_visual_jepa",
    ),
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


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, aggregate_name, summary_name, raw, no_value, value in FAMILIES:
        aggregate_path = out / "tables" / aggregate_name
        summary_path = out / summary_name
        if not aggregate_path.exists() or not summary_path.exists():
            continue
        df = pd.read_csv(aggregate_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        n_max = int(df["N"].max())
        raw_row = _row(df, raw, n_max)
        no_value_row = _row(df, no_value, n_max)
        value_row = _row(df, value, n_max)
        raw_real = _f(raw_row, "exact_selected_real_mean")
        no_value_real = _f(no_value_row, "exact_selected_real_mean")
        value_real = _f(value_row, "exact_selected_real_mean")
        no_value_meta = (summary.get("safe_scorers") or {}).get(no_value, {})
        value_meta = (summary.get("safe_scorers") or {}).get(value, {})
        conservative_lower = _f(no_value_row, "exact_selected_real_lo") - _f(raw_row, "exact_selected_real_hi")
        row = {
            "family": family,
            "N": n_max,
            "raw_scorer": raw,
            "safe_no_value_scorer": no_value,
            "safe_value_scorer": value,
            "raw_high_n_real": raw_real,
            "safe_no_value_high_n_real": no_value_real,
            "safe_value_high_n_real": value_real,
            "safe_no_value_minus_raw": no_value_real - raw_real,
            "safe_value_minus_raw": value_real - raw_real,
            "safe_value_minus_no_value": value_real - no_value_real,
            "safe_no_value_conservative_repair_lower": conservative_lower,
            "safe_no_value_tail_bottom_quartile_rate": _f(no_value_row, "tail_bottom_quartile_rate_mean"),
            "raw_tail_bottom_quartile_rate": _f(raw_row, "tail_bottom_quartile_rate_mean"),
            "safe_no_value_uses_eval_real_utilities": no_value_meta.get("uses_eval_real_utilities"),
            "safe_no_value_value_channel": no_value_meta.get("value_channel"),
            "safe_value_uses_eval_real_utilities": value_meta.get("uses_eval_real_utilities"),
            "safe_value_value_channel": value_meta.get("value_channel"),
        }
        row["passes_realism_gate"] = bool(
            row["safe_no_value_minus_raw"] > 0.03
            and row["safe_no_value_conservative_repair_lower"] > 0.0
            and row["safe_no_value_uses_eval_real_utilities"] is False
            and row["safe_no_value_value_channel"] is False
            and row["safe_value_uses_eval_real_utilities"] is False
            and row["safe_value_minus_raw"] > row["safe_no_value_minus_raw"]
        )
        rows.append(row)
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Safe-Scorer Realism Scorecard",
        "",
        "This generated scorecard compares selected-tail safe scoring with and without the toy value-shaped channel.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- No-value safe improves raw in learned and visual: `{summary['learned_visual_no_value_improves_raw']}`",
        f"- Positive no-value conservative lower bounds: `{summary['learned_visual_positive_no_value_lower']}`",
        f"- Realism guard passed: `{summary['safe_realism_guard_passed']}`",
        "",
        "## Rows",
        "",
        "| Family | No-value - raw | Value - raw | Conservative lower | No-value channel | Guard |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {safe_no_value_minus_raw:.4f} | {safe_value_minus_raw:.4f} | "
            "{safe_no_value_conservative_repair_lower:.4f} | {safe_no_value_value_channel} | {passes_realism_gate} |".format(
                **row
            )
        )
    lines.append("")
    lines.append("Boundary: the no-value safe scorer still uses pilot real-utility labels, but not eval real utilities or the value-shaped feature channel.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(7.6, 3.8), constrained_layout=True)
    ax.bar([i - 0.18 for i in x], [row["safe_no_value_minus_raw"] for row in rows], width=0.36, label="safe no-value")
    ax.bar([i + 0.18 for i in x], [row["safe_value_minus_raw"] for row in rows], width=0.36, label="safe value")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x, families)
    ax.set_ylabel("High-N real utility over raw")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle("Figure 32: safe scorer no-value realism ablation")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    by_family = {row["family"]: row for row in rows}
    learned_visual_present = "learned_jepa" in by_family and "visual_jepa" in by_family
    learned_visual_no_value_improves = bool(
        learned_visual_present
        and by_family["learned_jepa"]["safe_no_value_minus_raw"] > 0.03
        and by_family["visual_jepa"]["safe_no_value_minus_raw"] > 0.03
    )
    learned_visual_positive_lower = bool(
        learned_visual_present
        and by_family["learned_jepa"]["safe_no_value_conservative_repair_lower"] > 0.0
        and by_family["visual_jepa"]["safe_no_value_conservative_repair_lower"] > 0.0
    )
    summary = {
        "table": str((out / "tables" / "safe_realism_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "safe_realism_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig32_safe_realism_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "learned_visual_no_value_improves_raw": learned_visual_no_value_improves,
        "learned_visual_positive_no_value_lower": learned_visual_positive_lower,
        "num_no_value_passes": int(sum(row["passes_realism_gate"] for row in rows)),
        "safe_realism_guard_passed": bool(learned_visual_no_value_improves and learned_visual_positive_lower),
        "families": rows,
    }
    write_csv(out / "tables" / "safe_realism_scorecard.csv", rows or [{"family": "", "passes_realism_gate": False}])
    write_json(out / "safe_realism_scorecard_summary.json", summary)
    write_markdown(out / "safe_realism_scorecard.md", rows, summary)
    if rows:
        plot_scorecard(out / "figures" / "fig32_safe_realism_scorecard.png", rows)


if __name__ == "__main__":
    main()
