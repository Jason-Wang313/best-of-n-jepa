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
    ("controlled_shortcut", "latent_distortion_curves.csv", "shortcut_latent", "safe_tail_calibrated_shortcut_latent", "value_shaped_latent"),
    ("learned_jepa", "learned_jepa_curves.csv", "learned_jepa_latent", "safe_tail_calibrated_learned_latent", "value_shaped_latent"),
    ("visual_jepa", "visual_jepa_curves.csv", "visual_jepa_latent", "safe_tail_calibrated_visual_jepa", "value_shaped_latent"),
    ("multimodal_latent", "multimodal_latent_curves.csv", "collapsed_optimistic_latent", "safe_tail_calibrated_multimodal_latent", "value_shaped_latent"),
    ("representation_comparison", "representation_comparison_curves.csv", "jepa_latent_distance", "safe_tail_calibrated_latent", "value_shaped_latent"),
]

GATE_SEVERITY = {
    "allow_high_n": 0,
    "stop_early": 1,
    "collect_pilot_labels": 2,
    "block_high_n": 3,
}


def _majority_gate(group: pd.DataFrame) -> str:
    if group.empty:
        return "unknown"
    return str(group["deployment_gate"].mode().iloc[0])


def _role_row(df: pd.DataFrame, family: str, role: str, scorer: str, n_max: int) -> dict:
    latest = df[(df["scorer"] == scorer) & (df["N"] == n_max)]
    if latest.empty:
        raise ValueError(f"missing scorer={scorer} N={n_max}")
    return {
        "family": family,
        "role": role,
        "scorer": scorer,
        "N": int(n_max),
        "deployment_gate": _majority_gate(latest),
        "gate_severity": int(GATE_SEVERITY.get(_majority_gate(latest), 99)),
        "mean_high_n_real": float(pd.to_numeric(latest["exact_selected_real"], errors="coerce").mean()),
        "mean_high_n_regret": float(pd.to_numeric(latest["high_n_regret"], errors="coerce").mean()),
        "mean_tail_rank_correlation": float(pd.to_numeric(latest["tail_rank_correlation"], errors="coerce").mean()),
        "mean_stop_rule_n": float(pd.to_numeric(latest["stop_rule_n"], errors="coerce").mean()),
        "mean_marginal_real_per_candidate": float(pd.to_numeric(latest["marginal_real_per_additional_candidate"], errors="coerce").mean()),
        "num_seed_rows": int(len(latest)),
    }


def scorecard_rows(out: Path) -> tuple[list[dict], list[dict]]:
    role_rows = []
    family_rows = []
    for family, filename, raw, calibrated, value in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        n_max = int(df["N"].max())
        raw_row = _role_row(df, family, "raw", raw, n_max)
        calibrated_row = _role_row(df, family, "calibrated", calibrated, n_max)
        value_row = _role_row(df, family, "value_shaped", value, n_max)
        role_rows.extend([raw_row, calibrated_row, value_row])
        family_rows.append(
            {
                "family": family,
                "N": n_max,
                "raw_scorer": raw,
                "calibrated_scorer": calibrated,
                "value_scorer": value,
                "raw_gate": raw_row["deployment_gate"],
                "calibrated_gate": calibrated_row["deployment_gate"],
                "value_gate": value_row["deployment_gate"],
                "raw_gate_severity": raw_row["gate_severity"],
                "calibrated_gate_severity": calibrated_row["gate_severity"],
                "value_gate_severity": value_row["gate_severity"],
                "calibrated_gate_improves": bool(calibrated_row["gate_severity"] < raw_row["gate_severity"]),
                "value_gate_improves": bool(value_row["gate_severity"] < raw_row["gate_severity"]),
                "calibrated_minus_raw_high_n_real": calibrated_row["mean_high_n_real"] - raw_row["mean_high_n_real"],
                "value_minus_raw_high_n_real": value_row["mean_high_n_real"] - raw_row["mean_high_n_real"],
                "raw_high_n_regret": raw_row["mean_high_n_regret"],
                "calibrated_high_n_regret": calibrated_row["mean_high_n_regret"],
                "value_high_n_regret": value_row["mean_high_n_regret"],
                "raw_stop_rule_n": raw_row["mean_stop_rule_n"],
                "calibrated_stop_rule_n": calibrated_row["mean_stop_rule_n"],
                "value_stop_rule_n": value_row["mean_stop_rule_n"],
            }
        )
    return role_rows, family_rows


def write_markdown(path: Path, family_rows: list[dict], summary: dict) -> None:
    lines = [
        "# Deployment Gate Scorecard",
        "",
        "This file is generated from per-seed curve CSV artifacts. It summarizes high-N deployment gates, regret, stop rules, and repair-induced gate changes.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Raw families blocked or sent to pilot labels: `{summary['num_raw_block_or_collect']}`",
        f"- Value-shaped families allowed or stopped early: `{summary['num_value_allow_or_stop']}`",
        f"- Calibrated gate improvements: `{summary['num_calibrated_gate_improvements']}`",
        f"- Value-shaped gate improvements: `{summary['num_value_gate_improvements']}`",
        f"- Mean value-shaped high-N real-utility improvement: `{summary['mean_value_minus_raw_high_n_real']:.4f}`",
        "",
        "## Rows",
        "",
        "| Family | Raw gate | Calibrated gate | Value gate | Calibrated minus raw | Value minus raw | Raw regret |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in family_rows:
        lines.append(
            "| {family} | {raw_gate} | {calibrated_gate} | {value_gate} | "
            "{calibrated_minus_raw_high_n_real:.4f} | {value_minus_raw_high_n_real:.4f} | "
            "{raw_high_n_regret:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: gates are diagnostic policies for toy artifacts, not deployment certification.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, family_rows: list[dict]) -> None:
    families = [row["family"] for row in family_rows]
    x = list(range(len(family_rows)))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    axes[0].bar([i - 0.22 for i in x], [row["raw_gate_severity"] for row in family_rows], width=0.22, label="raw")
    axes[0].bar([i for i in x], [row["calibrated_gate_severity"] for row in family_rows], width=0.22, label="calibrated")
    axes[0].bar([i + 0.22 for i in x], [row["value_gate_severity"] for row in family_rows], width=0.22, label="value")
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("Gate severity (0 allow, 3 block)")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].bar([i - 0.18 for i in x], [row["calibrated_minus_raw_high_n_real"] for row in family_rows], width=0.36, label="calibrated - raw")
    axes[1].bar([i + 0.18 for i in x], [row["value_minus_raw_high_n_real"] for row in family_rows], width=0.36, label="value - raw")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("High-N real-utility improvement")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 13: deployment gate scorecard")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    role_rows, family_rows = scorecard_rows(out)
    summary = {
        "role_table": str((out / "tables" / "deployment_gate_scorecard_roles.csv").relative_to(out.parent)),
        "family_table": str((out / "tables" / "deployment_gate_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "deployment_gate_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig13_deployment_gate_scorecard.png").relative_to(out.parent)),
        "num_families": len(family_rows),
        "num_raw_block_or_collect": int(sum(row["raw_gate"] in {"block_high_n", "collect_pilot_labels"} for row in family_rows)),
        "num_value_allow_or_stop": int(sum(row["value_gate"] in {"allow_high_n", "stop_early"} for row in family_rows)),
        "num_calibrated_gate_improvements": int(sum(row["calibrated_gate_improves"] for row in family_rows)),
        "num_safe_gate_improvements": int(sum(row["calibrated_gate_improves"] for row in family_rows)),
        "num_value_gate_improvements": int(sum(row["value_gate_improves"] for row in family_rows)),
        "mean_calibrated_minus_raw_high_n_real": float(sum(row["calibrated_minus_raw_high_n_real"] for row in family_rows) / len(family_rows)),
        "mean_value_minus_raw_high_n_real": float(sum(row["value_minus_raw_high_n_real"] for row in family_rows) / len(family_rows)),
        "families": family_rows,
    }
    write_csv(out / "tables" / "deployment_gate_scorecard_roles.csv", role_rows)
    write_csv(out / "tables" / "deployment_gate_scorecard.csv", family_rows)
    write_json(out / "deployment_gate_scorecard_summary.json", summary)
    write_markdown(out / "deployment_gate_scorecard.md", family_rows, summary)
    plot_scorecard(out / "figures" / "fig13_deployment_gate_scorecard.png", family_rows)


if __name__ == "__main__":
    main()
