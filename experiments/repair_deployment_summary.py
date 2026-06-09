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


COMPARISONS = [
    ("controlled", "latent_distortion_curves.csv", "shortcut_latent", "safe_tail_calibrated_shortcut_latent", "value_shaped_latent"),
    ("learned_jepa", "learned_jepa_curves.csv", "learned_jepa_latent", "safe_tail_calibrated_learned_latent", "value_shaped_latent"),
    ("visual_jepa", "visual_jepa_curves.csv", "visual_jepa_latent", "safe_tail_calibrated_visual_jepa", "value_shaped_latent"),
    ("multimodal", "multimodal_latent_curves.csv", "collapsed_optimistic_latent", "safe_tail_calibrated_multimodal_latent", "value_shaped_latent"),
    ("comparison", "representation_comparison_curves.csv", "jepa_latent_distance", "safe_tail_calibrated_latent", "value_shaped_latent"),
]


def latest_row(df: pd.DataFrame, scorer: str) -> pd.Series:
    group = df[df["scorer"] == scorer]
    if group.empty:
        raise ValueError(f"missing scorer {scorer}")
    return group[group["N"] == group["N"].max()].mean(numeric_only=True)


def majority_gate(df: pd.DataFrame, scorer: str) -> str:
    group = df[(df["scorer"] == scorer) & (df["N"] == df["N"].max())]
    if group.empty or "deployment_gate" not in group:
        return "unknown"
    return str(group["deployment_gate"].mode().iloc[0])


def main() -> None:
    out = results_dir()
    rows = []
    for family, csv_name, raw, calibrated, value in COMPARISONS:
        df = pd.read_csv(out / "tables" / csv_name)
        raw_row = latest_row(df, raw)
        calibrated_row = latest_row(df, calibrated)
        value_row = latest_row(df, value)
        rows.append(
            {
                "family": family,
                "N": int(raw_row["N"]),
                "raw_scorer": raw,
                "calibrated_scorer": calibrated,
                "value_scorer": value,
                "raw_high_n_real": float(raw_row["exact_selected_real"]),
                "calibrated_high_n_real": float(calibrated_row["exact_selected_real"]),
                "value_high_n_real": float(value_row["exact_selected_real"]),
                "calibrated_minus_raw": float(calibrated_row["exact_selected_real"] - raw_row["exact_selected_real"]),
                "value_minus_raw": float(value_row["exact_selected_real"] - raw_row["exact_selected_real"]),
                "raw_high_n_regret": float(raw_row["high_n_regret"]),
                "calibrated_high_n_regret": float(calibrated_row["high_n_regret"]),
                "value_high_n_regret": float(value_row["high_n_regret"]),
                "raw_tail_rank_correlation": float(raw_row["tail_rank_correlation"]),
                "calibrated_tail_rank_correlation": float(calibrated_row["tail_rank_correlation"]),
                "value_tail_rank_correlation": float(value_row["tail_rank_correlation"]),
                "raw_deployment_gate": majority_gate(df, raw),
                "calibrated_deployment_gate": majority_gate(df, calibrated),
                "value_deployment_gate": majority_gate(df, value),
            }
        )

    table = out / "tables" / "repair_deployment_summary.csv"
    figure = out / "figures" / "fig5_repair_deployment_summary.png"
    write_csv(table, rows)

    fig, ax = plt.subplots(figsize=(7.4, 3.8), constrained_layout=True)
    families = [row["family"] for row in rows]
    ax.bar([i - 0.18 for i in range(len(rows))], [row["calibrated_minus_raw"] for row in rows], width=0.36, label="calibrated - raw")
    ax.bar([i + 0.18 for i in range(len(rows))], [row["value_minus_raw"] for row in rows], width=0.36, label="value-shaped - raw")
    ax.set_xticks(range(len(rows)), families)
    ax.set_ylabel("High-N real utility improvement")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle("Figure 5: repair and deployment summary")
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=180)
    plt.close(fig)

    gate_changes = [
        row
        for row in rows
        if row["raw_deployment_gate"] in {"block_high_n", "collect_pilot_labels"}
        and row["calibrated_deployment_gate"] in {"allow_high_n", "stop_early"}
    ]
    value_gate_changes = [
        row
        for row in rows
        if row["raw_deployment_gate"] in {"block_high_n", "collect_pilot_labels"}
        and row["value_deployment_gate"] in {"allow_high_n", "stop_early"}
    ]
    write_json(
        out / "repair_deployment_summary.json",
        {
            "table": str(table.relative_to(out.parent)),
            "figure": str(figure.relative_to(out.parent)),
            "num_families": len(rows),
            "num_gate_repairs_safe_scorer": len(gate_changes),
            "num_gate_repairs_value_shaped": len(value_gate_changes),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
