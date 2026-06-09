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
    ("controlled_shortcut", "latent_distortion_aggregate.csv", "shortcut_latent", "safe_tail_calibrated_shortcut_latent", "value_shaped_latent", ""),
    ("learned_jepa", "learned_jepa_aggregate.csv", "learned_jepa_latent", "safe_tail_calibrated_learned_latent", "value_shaped_latent", "oracle_real_utility"),
    ("visual_jepa", "visual_jepa_aggregate.csv", "visual_jepa_latent", "safe_tail_calibrated_visual_jepa", "value_shaped_latent", "oracle_real_utility"),
    ("multimodal_latent", "multimodal_latent_aggregate.csv", "collapsed_optimistic_latent", "safe_tail_calibrated_multimodal_latent", "value_shaped_latent", ""),
    ("representation_comparison", "representation_comparison_aggregate.csv", "jepa_latent_distance", "safe_tail_calibrated_latent", "value_shaped_latent", "oracle_real_utility"),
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


def _oracle_mean(raw_row: pd.Series, oracle_row: pd.Series | None) -> float:
    if oracle_row is not None:
        return _f(oracle_row, "exact_selected_real_mean")
    return _f(raw_row, "exact_selected_real_mean") + _f(raw_row, "high_n_regret_mean")


def scorecard_rows(out: Path) -> list[dict]:
    rows = []
    for family, filename, raw, safe, value, oracle in FAMILIES:
        df = pd.read_csv(out / "tables" / filename)
        n_max = int(df["N"].max())
        raw_row = _row(df, raw, n_max)
        safe_row = _row(df, safe, n_max)
        value_row = _row(df, value, n_max)
        oracle_row = _row(df, oracle, n_max) if oracle else None
        raw_real = _f(raw_row, "exact_selected_real_mean")
        safe_real = _f(safe_row, "exact_selected_real_mean")
        value_real = _f(value_row, "exact_selected_real_mean")
        oracle_real = _oracle_mean(raw_row, oracle_row)
        gap = max(oracle_real - raw_real, 1e-12)
        raw_bottom = _f(raw_row, "tail_bottom_quartile_rate_mean")
        safe_bottom = _f(safe_row, "tail_bottom_quartile_rate_mean")
        raw_below_median = _f(raw_row, "tail_below_median_rate_mean")
        safe_below_median = _f(safe_row, "tail_below_median_rate_mean")
        conservative_lower = (_f(safe_row, "exact_selected_real_lo") - _f(raw_row, "exact_selected_real_hi")) / gap
        bottom_reduction = (raw_bottom - safe_bottom) / max(raw_bottom, 1e-12)
        rows.append(
            {
                "family": family,
                "aggregate_csv": str((out / "tables" / filename).relative_to(out.parent)),
                "N": n_max,
                "raw_scorer": raw,
                "safe_scorer": safe,
                "value_scorer": value,
                "oracle_scorer": oracle or "oracle_curve_from_regret",
                "raw_high_n_real": raw_real,
                "safe_high_n_real": safe_real,
                "value_high_n_real": value_real,
                "oracle_high_n_real": oracle_real,
                "safe_gap_closed": (safe_real - raw_real) / gap,
                "value_gap_closed": (value_real - raw_real) / gap,
                "conservative_safe_gap_closed_lower": conservative_lower,
                "raw_tail_bottom_quartile_rate": raw_bottom,
                "safe_tail_bottom_quartile_rate": safe_bottom,
                "selected_tail_bottom_quartile_reduction": bottom_reduction,
                "raw_tail_below_median_rate": raw_below_median,
                "safe_tail_below_median_rate": safe_below_median,
                "selected_tail_below_median_reduction": (raw_below_median - safe_below_median) / max(raw_below_median, 1e-12),
                "safe_conservative_lower_real": _f(safe_row, "exact_selected_real_lo"),
                "safe_high_n_regret": _f(safe_row, "high_n_regret_mean"),
                "safe_tail_real_utility_quantile": _f(safe_row, "tail_real_utility_quantile_mean"),
            }
        )
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Oracle Gap Closure Scorecard",
        "",
        "This generated scorecard measures how much of the high-N oracle gap is closed by the full safe scorer and whether selected-tail false positives are reduced.",
        "",
        "## Summary",
        "",
        f"- Families audited: `{summary['num_families']}`",
        f"- Learned JEPA safe gap closed: `{summary['learned_jepa_safe_gap_closed']:.4f}`",
        f"- Visual JEPA safe gap closed: `{summary['visual_jepa_safe_gap_closed']:.4f}`",
        f"- Core families with at least 50% bottom-quartile reduction: `{summary['num_core_bottom_quartile_reduction_50']}`",
        f"- Learned and visual positive conservative repair lower bounds: `{summary['learned_visual_positive_conservative_lower']}`",
        "",
        "## Rows",
        "",
        "| Family | Safe gap closed | Conservative lower | Bottom-q reduction | Safe lower real | Safe regret |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {family} | {safe_gap_closed:.4f} | {conservative_safe_gap_closed_lower:.4f} | "
            "{selected_tail_bottom_quartile_reduction:.4f} | {safe_conservative_lower_real:.4f} | "
            "{safe_high_n_regret:.4f} |".format(**row)
        )
    lines.append("")
    lines.append("Boundary: oracle-gap closure is computed against finite toy candidate pools and is not an external validation claim.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    families = [row["family"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), constrained_layout=True)
    axes[0].bar(x, [row["safe_gap_closed"] for row in rows], color="#2563eb")
    axes[0].axhline(0.8, color="black", linewidth=0.8, linestyle=":")
    axes[0].axhline(0.9, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylabel("Safe oracle-gap closure")
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(x, [row["selected_tail_bottom_quartile_reduction"] for row in rows], color="#0f766e")
    axes[1].axhline(0.5, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_xticks(x, families, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylabel("Bottom-quartile tail reduction")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.suptitle("Figure 23: oracle-gap closure and selected-tail risk")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    by_family = {row["family"]: row for row in rows}
    core = [row for row in rows if row["family"] in {"controlled_shortcut", "learned_jepa", "visual_jepa", "multimodal_latent"}]
    summary = {
        "table": str((out / "tables" / "oracle_gap_closure_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "oracle_gap_closure_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig23_oracle_gap_closure_scorecard.png").relative_to(out.parent)),
        "num_families": len(rows),
        "learned_jepa_safe_gap_closed": float(by_family["learned_jepa"]["safe_gap_closed"]),
        "visual_jepa_safe_gap_closed": float(by_family["visual_jepa"]["safe_gap_closed"]),
        "learned_jepa_conservative_safe_gap_closed_lower": float(by_family["learned_jepa"]["conservative_safe_gap_closed_lower"]),
        "visual_jepa_conservative_safe_gap_closed_lower": float(by_family["visual_jepa"]["conservative_safe_gap_closed_lower"]),
        "num_core_bottom_quartile_reduction_50": int(sum(row["selected_tail_bottom_quartile_reduction"] >= 0.50 for row in core)),
        "mean_core_bottom_quartile_reduction": float(sum(row["selected_tail_bottom_quartile_reduction"] for row in core) / len(core)),
        "learned_visual_positive_conservative_lower": bool(
            by_family["learned_jepa"]["conservative_safe_gap_closed_lower"] > 0.0
            and by_family["visual_jepa"]["conservative_safe_gap_closed_lower"] > 0.0
        ),
        "families": rows,
    }
    write_csv(out / "tables" / "oracle_gap_closure_scorecard.csv", rows)
    write_json(out / "oracle_gap_closure_scorecard_summary.json", summary)
    write_markdown(out / "oracle_gap_closure_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig23_oracle_gap_closure_scorecard.png", rows)


if __name__ == "__main__":
    main()
