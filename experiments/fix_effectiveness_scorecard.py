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
    ("controlled_shortcut", "latent_distortion_aggregate.csv", "latent_distortion_curves.csv", "shortcut_latent", "calibrated_shortcut_latent", "tail_calibrated_shortcut_latent", "safe_tail_calibrated_shortcut_latent", "value_shaped_latent", ""),
    ("learned_jepa", "learned_jepa_aggregate.csv", "learned_jepa_curves.csv", "learned_jepa_latent", "calibrated_learned_latent", "tail_calibrated_learned_latent", "safe_tail_calibrated_learned_latent", "value_shaped_latent", "oracle_real_utility"),
    ("visual_jepa", "visual_jepa_aggregate.csv", "visual_jepa_curves.csv", "visual_jepa_latent", "calibrated_visual_jepa", "tail_calibrated_visual_jepa", "safe_tail_calibrated_visual_jepa", "value_shaped_latent", "oracle_real_utility"),
    ("multimodal_latent", "multimodal_latent_aggregate.csv", "multimodal_latent_curves.csv", "collapsed_optimistic_latent", "calibrated_multimodal_latent", "tail_calibrated_multimodal_latent", "safe_tail_calibrated_multimodal_latent", "value_shaped_latent", ""),
    ("representation_comparison", "representation_comparison_aggregate.csv", "representation_comparison_curves.csv", "jepa_latent_distance", "calibrated_latent", "tail_calibrated_latent", "safe_tail_calibrated_latent", "value_shaped_latent", "oracle_real_utility"),
]

GATE_SEVERITY = {"allow_high_n": 0, "stop_early": 1, "collect_pilot_labels": 2, "block_high_n": 3}


def _row(df: pd.DataFrame, scorer: str, n: int) -> pd.Series:
    group = df[(df["scorer"] == scorer) & (df["N"] == int(n))]
    if group.empty:
        raise ValueError(f"missing scorer={scorer} N={n}")
    return group.iloc[0]


def _f(row: pd.Series, key: str) -> float:
    if key not in row or pd.isna(row[key]):
        raise ValueError(f"missing metric {key}")
    return float(row[key])


def _majority_gate(curves: pd.DataFrame, scorer: str, n: int) -> str:
    group = curves[(curves["scorer"] == scorer) & (curves["N"] == int(n))]
    if group.empty or "deployment_gate" not in group:
        return "unknown"
    return str(group["deployment_gate"].mode().iloc[0])


def _oracle_real(raw_row: pd.Series, oracle_row: pd.Series | None) -> float:
    if oracle_row is not None:
        return _f(oracle_row, "exact_selected_real_mean")
    return _f(raw_row, "exact_selected_real_mean") + _f(raw_row, "high_n_regret_mean")


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, aggregate_name, curves_name, raw, ordinary, tail, safe, value, oracle in FAMILIES:
        aggregate = pd.read_csv(out / "tables" / aggregate_name)
        curves = pd.read_csv(out / "tables" / curves_name)
        n_max = int(aggregate["N"].max())
        raw_row = _row(aggregate, raw, n_max)
        ordinary_row = _row(aggregate, ordinary, n_max)
        tail_row = _row(aggregate, tail, n_max)
        safe_row = _row(aggregate, safe, n_max)
        value_row = _row(aggregate, value, n_max)
        oracle_row = _row(aggregate, oracle, n_max) if oracle else None
        raw_real = _f(raw_row, "exact_selected_real_mean")
        oracle_real = _oracle_real(raw_row, oracle_row)
        safe_real = _f(safe_row, "exact_selected_real_mean")
        raw_gate = _majority_gate(curves, raw, n_max)
        safe_gate = _majority_gate(curves, safe, n_max)
        rows.append(
            {
                "family": family,
                "N": n_max,
                "raw_scorer": raw,
                "ordinary_scorer": ordinary,
                "tail_scorer": tail,
                "safe_scorer": safe,
                "value_scorer": value,
                "oracle_scorer": oracle or "oracle_curve_from_regret",
                "raw_high_n_real": raw_real,
                "ordinary_high_n_real": _f(ordinary_row, "exact_selected_real_mean"),
                "tail_high_n_real": _f(tail_row, "exact_selected_real_mean"),
                "safe_high_n_real": safe_real,
                "value_high_n_real": _f(value_row, "exact_selected_real_mean"),
                "oracle_high_n_real": oracle_real,
                "ordinary_minus_raw": _f(ordinary_row, "exact_selected_real_mean") - raw_real,
                "tail_minus_raw": _f(tail_row, "exact_selected_real_mean") - raw_real,
                "safe_minus_raw": safe_real - raw_real,
                "value_minus_raw": _f(value_row, "exact_selected_real_mean") - raw_real,
                "safe_gap_closed": (safe_real - raw_real) / max(oracle_real - raw_real, 1e-12),
                "raw_high_n_regret": _f(raw_row, "high_n_regret_mean"),
                "safe_high_n_regret": _f(safe_row, "high_n_regret_mean"),
                "raw_deployment_gate": raw_gate,
                "safe_deployment_gate": safe_gate,
                "safe_gate_improves": GATE_SEVERITY.get(safe_gate, 99) < GATE_SEVERITY.get(raw_gate, 99),
            }
        )
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Fix Effectiveness Scorecard",
        "",
        "This generated scorecard compares raw latent scoring, ordinary calibration, selected-tail calibration, the full safe scorer, value-shaped scoring, and the oracle high-N curve.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Safe scorer improves high-N real utility in: `{summary['num_safe_improves_raw']}` families",
        f"- Safe scorer improves deployment gate in: `{summary['num_safe_gate_improvements']}` families",
        f"- Mean safe oracle-gap closure: `{summary['mean_safe_gap_closed']:.4f}`",
        "",
        "## Rows",
        "",
        "| Family | Raw | Ordinary | Tail | Safe | Value | Oracle | Safe gap closed | Raw gate | Safe gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {raw_high_n_real:.4f} | {ordinary_high_n_real:.4f} | {tail_high_n_real:.4f} | "
            "{safe_high_n_real:.4f} | {value_high_n_real:.4f} | {oracle_high_n_real:.4f} | "
            "{safe_gap_closed:.4f} | {raw_deployment_gate} | {safe_deployment_gate} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: safe scoring is evaluated only in controlled CPU toy settings with pilot labels and toy value-shaped features.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    axes[0].bar([i - 0.24 for i in x], [row["ordinary_minus_raw"] for row in rows], width=0.24, label="ordinary")
    axes[0].bar([i for i in x], [row["tail_minus_raw"] for row in rows], width=0.24, label="tail")
    axes[0].bar([i + 0.24 for i in x], [row["safe_minus_raw"] for row in rows], width=0.24, label="safe")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("High-N real utility over raw")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar(x, [row["safe_gap_closed"] for row in rows], color="#0f766e")
    axes[1].axhline(0.8, color="black", linewidth=0.8, linestyle=":")
    axes[1].axhline(0.9, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("Oracle gap closed by safe scorer")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.suptitle("Figure 22: fix effectiveness scorecard")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "fix_effectiveness_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "fix_effectiveness_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig22_fix_effectiveness_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "num_safe_improves_raw": int(sum(row["safe_minus_raw"] > 0.03 for row in rows)),
        "num_safe_gate_improvements": int(sum(row["safe_gate_improves"] for row in rows)),
        "mean_safe_gap_closed": float(sum(row["safe_gap_closed"] for row in rows) / len(rows)),
        "learned_jepa_safe_gap_closed": float(next(row["safe_gap_closed"] for row in rows if row["family"] == "learned_jepa")),
        "visual_jepa_safe_gap_closed": float(next(row["safe_gap_closed"] for row in rows if row["family"] == "visual_jepa")),
        "families": rows,
    }
    write_csv(out / "tables" / "fix_effectiveness_scorecard.csv", rows)
    write_json(out / "fix_effectiveness_scorecard_summary.json", summary)
    write_markdown(out / "fix_effectiveness_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig22_fix_effectiveness_scorecard.png", rows)


if __name__ == "__main__":
    main()
