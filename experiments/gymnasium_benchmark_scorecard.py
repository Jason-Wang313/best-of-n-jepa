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


def _row(df: pd.DataFrame, scorer: str, n: int) -> pd.Series:
    group = df[(df["scorer"] == scorer) & (df["N"] == int(n))]
    if group.empty:
        raise ValueError(f"missing scorer={scorer} N={n}")
    return group.iloc[0]


def _f(row: pd.Series, key: str, default: float | None = None) -> float:
    if key not in row or pd.isna(row[key]):
        if default is not None:
            return float(default)
        raise ValueError(f"missing metric {key}")
    return float(row[key])


def scorecard_rows(out: Path) -> list[dict]:
    path = out / "tables" / "gymnasium_latent_benchmark_aggregate.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    rows = []
    for experiment, group in df.groupby("experiment"):
        n_min = int(group["N"].min())
        n_max = int(group["N"].max())
        raw_1 = _row(group, "lossy_proxy_latent", n_min)
        raw_max = _row(group, "lossy_proxy_latent", n_max)
        no_value_max = _row(group, "safe_tail_calibrated_gym_no_value", n_max)
        value_max = _row(group, "safe_tail_calibrated_gym", n_max)
        value_proxy_max = _row(group, "value_shaped_proxy", n_max)
        oracle_max = _row(group, "oracle_real_utility", n_max)
        raw_score_gain = _f(raw_max, "exact_selected_score_mean") - _f(raw_1, "exact_selected_score_mean")
        raw_real_change = _f(raw_max, "exact_selected_real_mean") - _f(raw_1, "exact_selected_real_mean")
        raw_real = _f(raw_max, "exact_selected_real_mean")
        no_value_real = _f(no_value_max, "exact_selected_real_mean")
        value_real = _f(value_max, "exact_selected_real_mean")
        rows.append(
            {
                "benchmark_env": experiment.replace("gymnasium_", ""),
                "experiment": experiment,
                "N_min": n_min,
                "N_max": n_max,
                "raw_score_gain": raw_score_gain,
                "raw_real_change": raw_real_change,
                "raw_high_n_real": raw_real,
                "raw_high_n_regret": _f(raw_max, "high_n_regret_mean"),
                "raw_tail_bottom_quartile_enrichment": _f(raw_max, "tail_bottom_quartile_enrichment_mean"),
                "raw_tail_rank_correlation": _f(raw_max, "tail_rank_correlation_mean", default=float("nan")),
                "max_exact_vs_mc_real_mae": float(group["exact_vs_mc_real_mae_mean"].max()),
                "safe_no_value_high_n_real": no_value_real,
                "safe_no_value_minus_raw": no_value_real - raw_real,
                "safe_value_high_n_real": value_real,
                "safe_value_minus_raw": value_real - raw_real,
                "value_proxy_high_n_real": _f(value_proxy_max, "exact_selected_real_mean"),
                "oracle_high_n_real": _f(oracle_max, "exact_selected_real_mean"),
                "exact_law_gate": bool(group["exact_vs_mc_real_mae_mean"].max() <= 1.0),
                "high_n_risk_gate": bool(
                    raw_score_gain > 0.0
                    and (raw_real_change < -0.02 or _f(raw_max, "tail_bottom_quartile_enrichment_mean") > 1.05)
                    and _f(raw_max, "high_n_regret_mean") > 0.05
                ),
                "safe_no_value_repair_gate": bool(no_value_real > raw_real + 0.02),
                "safe_value_repair_gate": bool(value_real > raw_real + 0.02),
            }
        )
    for row in rows:
        row["passes_guard"] = bool(
            row["exact_law_gate"]
            and row["high_n_risk_gate"]
            and row["safe_no_value_repair_gate"]
            and row["safe_value_repair_gate"]
        )
    return rows


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Gymnasium Benchmark Scorecard",
        "",
        "This generated scorecard audits the guarded external benchmark artifacts. The scope is classic-control Gymnasium environments only.",
        "",
        "## Summary",
        "",
        f"- Dependency available: `{summary['dependency_available']}`",
        f"- Environments audited: `{summary['num_envs']}`",
        f"- Environments passing all gates: `{summary['num_envs_passing_guard']}`",
        f"- Benchmark guard passed: `{summary['benchmark_guard_passed']}`",
        "",
        "## Rows",
        "",
        "| Env | Score gain | Real change | Raw regret | Exact law | Risk | Safe no-value | Safe value |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {benchmark_env} | {raw_score_gain:.4f} | {raw_real_change:.4f} | {raw_high_n_regret:.4f} | "
            "{exact_law_gate} | {high_n_risk_gate} | {safe_no_value_repair_gate} | {safe_value_repair_gate} |".format(
                **row
            )
        )
    lines.append("")
    lines.append("Boundary: this is external classic-control validation. It is not robotics, Fetch, Meta-World, or real-robot validation.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict]) -> None:
    envs = [row["benchmark_env"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
    axes[0].bar([i - 0.18 for i in x], [row["raw_score_gain"] for row in rows], width=0.36, label="raw score gain")
    axes[0].bar([i + 0.18 for i in x], [row["raw_real_change"] for row in rows], width=0.36, label="raw real change")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, envs, rotation=25, ha="right")
    axes[0].set_ylabel("N=1 to N=max")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[1].bar([i - 0.18 for i in x], [row["safe_no_value_minus_raw"] for row in rows], width=0.36, label="safe no-value")
    axes[1].bar([i + 0.18 for i in x], [row["safe_value_minus_raw"] for row in rows], width=0.36, label="safe value")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, envs, rotation=25, ha="right")
    axes[1].set_ylabel("High-N real return over raw")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.suptitle("Figure 30: Gymnasium benchmark claim gate")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    benchmark_summary_path = out / "gymnasium_latent_benchmark_summary.json"
    dependency_available = False
    if benchmark_summary_path.exists():
        import json

        dependency_available = bool(json.loads(benchmark_summary_path.read_text(encoding="utf-8")).get("dependency_available"))
    rows = scorecard_rows(out)
    summary = {
        "table": str((out / "tables" / "gymnasium_benchmark_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "gymnasium_benchmark_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig30_gymnasium_benchmark_scorecard.png").relative_to(out.parent)),
        "dependency_available": dependency_available,
        "classic_control_only": True,
        "num_envs": len(rows),
        "num_envs_passing_guard": int(sum(row["passes_guard"] for row in rows)),
        "benchmark_guard_passed": bool(rows and all(row["passes_guard"] for row in rows)),
        "families": rows,
        "claim_boundary": "Classic-control Gymnasium only; no robotics, Fetch, Meta-World, or real-robot validation.",
    }
    write_csv(out / "tables" / "gymnasium_benchmark_scorecard.csv", rows or [{"benchmark_env": "", "passes_guard": False}])
    write_json(out / "gymnasium_benchmark_scorecard_summary.json", summary)
    write_markdown(out / "gymnasium_benchmark_scorecard.md", rows, summary)
    if rows:
        plot_scorecard(out / "figures" / "fig30_gymnasium_benchmark_scorecard.png", rows)


if __name__ == "__main__":
    main()
