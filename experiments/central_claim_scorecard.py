from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments._common import results_dir, write_csv, write_json


CLAIM_SENTENCE = (
    "JEPA-style latent planners can chase representation shadows: as the candidate budget N grows, "
    "the top-scored latent future can become worse or no better in real utility, while "
    "risk-sensitive selected-tail calibration and value-shaped scoring can repair the selected "
    "tail in the controlled toy settings audited here."
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _row(df: pd.DataFrame, scorer: str, n: int) -> pd.Series:
    group = df[(df["scorer"] == scorer) & (df["N"] == int(n))]
    if group.empty:
        raise ValueError(f"missing scorer={scorer} N={n}")
    return group.iloc[0]


def _f(row: pd.Series, name: str, default: float = float("nan")) -> float:
    if name not in row or pd.isna(row[name]):
        return default
    return float(row[name])


def _component(name: str, ok: bool, partial: bool, evidence: dict[str, Any]) -> dict[str, Any]:
    if ok:
        status = "SUPPORTED"
    elif partial:
        status = "PARTIAL"
    else:
        status = "UNSUPPORTED"
    return {
        "component": name,
        "status": status,
        "supported": bool(ok),
        "partial": bool(partial and not ok),
        "evidence": json.dumps(evidence, sort_keys=True),
        **evidence,
    }


def _learned_component(out: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    summary = _load_json(out / "learned_jepa_summary.json")
    checklist = summary.get("jepa_validity_checklist") or {}
    validity_ok = (
        checklist.get("learned_latent_encoder") is True
        and checklist.get("learned_action_conditioned_predictor") is True
        and checklist.get("predictive_target_embedding") is True
        and checklist.get("latent_space_prediction_and_scoring") is True
        and checklist.get("raw_reconstruction_main_objective") is False
        and summary.get("no_raw_reconstruction_objective") is True
    )
    validity = _component(
        "learned_jepa_validity",
        validity_ok,
        bool(checklist),
        {
            "learned_latent_encoder": checklist.get("learned_latent_encoder"),
            "learned_action_conditioned_predictor": checklist.get("learned_action_conditioned_predictor"),
            "predictive_target_embedding": checklist.get("predictive_target_embedding"),
            "latent_space_prediction_and_scoring": checklist.get("latent_space_prediction_and_scoring"),
            "raw_reconstruction_main_objective": checklist.get("raw_reconstruction_main_objective"),
        },
    )

    df = pd.read_csv(out / "tables" / "learned_jepa_aggregate.csv")
    n_min = int(df["N"].min())
    n_max = int(df["N"].max())
    raw_1 = _row(df, "learned_jepa_latent", n_min)
    raw_max = _row(df, "learned_jepa_latent", n_max)
    calibrated_max = _row(df, "calibrated_learned_latent", n_max)
    tail_cal_max = _row(df, "tail_calibrated_learned_latent", n_max)
    safe_max = _row(df, "safe_tail_calibrated_learned_latent", n_max)
    value_max = _row(df, "value_shaped_latent", n_max)
    score_gain = _f(raw_max, "exact_selected_score_mean") - _f(raw_1, "exact_selected_score_mean")
    real_change = _f(raw_max, "exact_selected_real_mean") - _f(raw_1, "exact_selected_real_mean")
    tail_rank = _f(raw_max, "tail_rank_correlation_mean")
    regret = _f(raw_max, "high_n_regret_mean")
    exact_mae = _f(raw_max, "exact_vs_mc_real_mae_mean")
    calibrated_repair = _f(calibrated_max, "exact_selected_real_mean") - _f(raw_max, "exact_selected_real_mean")
    tail_calibrated_repair = _f(tail_cal_max, "exact_selected_real_mean") - _f(raw_max, "exact_selected_real_mean")
    safe_repair = _f(safe_max, "exact_selected_real_mean") - _f(raw_max, "exact_selected_real_mean")
    value_repair = _f(value_max, "exact_selected_real_mean") - _f(raw_max, "exact_selected_real_mean")
    learned_failure = _component(
        "learned_jepa_tail_hallucination",
        score_gain > 1.0 and real_change < -0.30 and tail_rank < 0.15 and regret > 0.50 and exact_mae < 0.03,
        score_gain > 0.25 and real_change <= 0.02,
        {
            "N_min": n_min,
            "N_max": n_max,
            "raw_score_gain": score_gain,
            "raw_real_change": real_change,
            "tail_rank_correlation": tail_rank,
            "high_n_regret": regret,
            "exact_vs_mc_real_mae": exact_mae,
        },
    )
    learned_repair = _component(
        "learned_jepa_selected_tail_repair",
        calibrated_repair > 0.50 and tail_calibrated_repair > 0.50 and safe_repair > 1.0 and value_repair > 1.0,
        calibrated_repair > 0.10 or value_repair > 0.25,
        {
            "calibrated_minus_raw_high_n": calibrated_repair,
            "tail_calibrated_minus_raw_high_n": tail_calibrated_repair,
            "safe_tail_calibrated_minus_raw_high_n": safe_repair,
            "value_minus_raw_high_n": value_repair,
        },
    )
    return validity, learned_failure, learned_repair


def _visual_component(out: Path) -> dict[str, Any]:
    df = pd.read_csv(out / "tables" / "visual_jepa_aggregate.csv")
    n_min = int(df["N"].min())
    n_max = int(df["N"].max())
    raw_1 = _row(df, "visual_jepa_latent", n_min)
    raw_max = _row(df, "visual_jepa_latent", n_max)
    cal_max = _row(df, "calibrated_visual_jepa", n_max)
    safe_max = _row(df, "safe_tail_calibrated_visual_jepa", n_max)
    value_max = _row(df, "value_shaped_latent", n_max)
    score_gain = _f(raw_max, "exact_selected_score_mean") - _f(raw_1, "exact_selected_score_mean")
    real_change = _f(raw_max, "exact_selected_real_mean") - _f(raw_1, "exact_selected_real_mean")
    calibrated_repair = _f(cal_max, "exact_selected_real_mean") - _f(raw_max, "exact_selected_real_mean")
    safe_repair = _f(safe_max, "exact_selected_real_mean") - _f(raw_max, "exact_selected_real_mean")
    value_repair = _f(value_max, "exact_selected_real_mean") - _f(raw_max, "exact_selected_real_mean")
    return _component(
        "visual_jepa_replication",
        score_gain > 1.0 and real_change < -0.30 and calibrated_repair > 0.50 and safe_repair > 1.0 and value_repair > 1.0,
        score_gain > 0.25 and real_change <= 0.02 and value_repair > 0.25,
        {
            "raw_score_gain": score_gain,
            "raw_real_change": real_change,
            "tail_rank_correlation": _f(raw_max, "tail_rank_correlation_mean"),
            "high_n_regret": _f(raw_max, "high_n_regret_mean"),
            "calibrated_minus_raw_high_n": calibrated_repair,
            "safe_tail_calibrated_minus_raw_high_n": safe_repair,
            "value_minus_raw_high_n": value_repair,
        },
    )


def scorecard_rows(out: Path) -> list[dict[str, Any]]:
    paper = _load_json(out / "paper_scorecard_summary.json")
    exact = _load_json(out / "exact_law_scorecard_summary.json")
    interval = _load_json(out / "interval_scorecard_summary.json")
    deployment = _load_json(out / "deployment_gate_scorecard_summary.json")
    tail_fp = _load_json(out / "tail_false_positive_scorecard_summary.json")
    rank = _load_json(out / "rank_preservation_scorecard_summary.json")
    inference = _load_json(out / "inference_scaling_scorecard_summary.json")
    overselection = _load_json(out / "overselection_scorecard_summary.json")

    rows = list(_learned_component(out))
    rows.append(_visual_component(out))
    rows.append(
        _component(
            "cross_family_failure_breadth",
            paper.get("num_families", 0) >= 5
            and paper.get("num_score_up_utility_down", 0) >= 3
            and paper.get("num_large_high_n_regret", 0) >= 5
            and paper.get("num_weak_or_negative_tail_rank", 0) >= 5,
            bool(paper),
            {
                "num_families": paper.get("num_families"),
                "num_score_up_utility_down": paper.get("num_score_up_utility_down"),
                "num_large_high_n_regret": paper.get("num_large_high_n_regret"),
                "num_weak_or_negative_tail_rank": paper.get("num_weak_or_negative_tail_rank"),
            },
        )
    )
    rows.append(
        _component(
            "selected_tail_rank_distortion",
            tail_fp.get("num_raw_bottom_quartile_enriched", 0) >= 4
            and rank.get("num_raw_rank_preservation_violations", 0) >= 6
            and rank.get("num_value_or_mode_tail_repairs", 0) >= 6,
            bool(tail_fp or rank),
            {
                "num_raw_bottom_quartile_enriched": tail_fp.get("num_raw_bottom_quartile_enriched"),
                "num_raw_rank_preservation_violations": rank.get("num_raw_rank_preservation_violations"),
                "num_value_or_mode_tail_repairs": rank.get("num_value_or_mode_tail_repairs"),
            },
        )
    )
    rows.append(
        _component(
            "inference_pressure_and_overselection",
            inference.get("num_raw_score_improves_all_steps", 0) >= 6
            and inference.get("num_raw_any_negative_real_marginal", 0) >= 6
            and overselection.get("num_raw_real_peak_before_high_n", 0) >= 5
            and overselection.get("num_raw_score_keeps_improving_after_peak", 0) >= 5,
            bool(inference or overselection),
            {
                "num_raw_score_improves_all_steps": inference.get("num_raw_score_improves_all_steps"),
                "num_raw_any_negative_real_marginal": inference.get("num_raw_any_negative_real_marginal"),
                "num_raw_real_peak_before_high_n": overselection.get("num_raw_real_peak_before_high_n"),
                "num_raw_score_keeps_improving_after_peak": overselection.get("num_raw_score_keeps_improving_after_peak"),
            },
        )
    )
    rows.append(
        _component(
            "repair_and_deployment_gates",
            deployment.get("num_value_gate_improvements", 0) >= 5
            and deployment.get("num_calibrated_gate_improvements", 0) >= 4
            and deployment.get("num_raw_block_or_collect", 0) >= 5,
            bool(deployment),
            {
            "num_raw_block_or_collect": deployment.get("num_raw_block_or_collect"),
            "num_calibrated_gate_improvements": deployment.get("num_calibrated_gate_improvements"),
            "num_safe_gate_improvements": deployment.get("num_safe_gate_improvements"),
            "num_value_gate_improvements": deployment.get("num_value_gate_improvements"),
            "mean_value_minus_raw_high_n_real": deployment.get("mean_value_minus_raw_high_n_real"),
        },
    )
    )
    rows.append(
        _component(
            "exact_law_and_interval_checks",
            exact.get("max_exact_vs_mc_real_mae", 1.0) < 0.03
            and exact.get("max_exact_vs_mc_score_mae", 1.0) < 0.03
            and interval.get("num_interval_large_regret", 0) >= 5
            and interval.get("num_interval_value_repair", 0) >= 5,
            bool(exact or interval),
            {
                "max_exact_vs_mc_real_mae": exact.get("max_exact_vs_mc_real_mae"),
                "max_exact_vs_mc_score_mae": exact.get("max_exact_vs_mc_score_mae"),
                "num_interval_large_regret": interval.get("num_interval_large_regret"),
                "num_interval_value_repair": interval.get("num_interval_value_repair"),
            },
        )
    )
    return rows


def write_markdown(path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    lines = [
        "# Central Claim Scorecard",
        "",
        "This generated scorecard compresses the paper's central sentence into auditable components.",
        "",
        "## Claim Sentence",
        "",
        f"> {CLAIM_SENTENCE}",
        "",
        "## Summary",
        "",
        f"- Central claim supported: `{summary['central_claim_supported']}`",
        f"- Components supported: `{summary['num_supported']}` / `{summary['num_components']}`",
        f"- Components partial: `{summary['num_partial']}`",
        f"- Components unsupported: `{summary['num_unsupported']}`",
        f"- Learned raw score gain: `{summary['learned_raw_score_gain']:.4f}`",
        f"- Learned raw real change: `{summary['learned_raw_real_change']:.4f}`",
        f"- Learned value-shaped repair at high N: `{summary['learned_value_repair']:.4f}`",
        "",
        "## Components",
        "",
        "| Component | Status | Evidence |",
        "|---|---:|---|",
    ]
    for row in rows:
        lines.append(f"| {row['component']} | {row['status']} | {row['evidence'].replace('|', '/')} |")
    lines.append("")
    lines.append("Boundary: this is a scorecard over CPU toy artifacts. It does not upgrade the evidence to robotics or benchmark validation.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict[str, Any]]) -> None:
    names = [row["component"].replace("_", "\n") for row in rows]
    status_values = [1.0 if row["status"] == "SUPPORTED" else 0.5 if row["status"] == "PARTIAL" else 0.0 for row in rows]
    learned = next(row for row in rows if row["component"] == "learned_jepa_tail_hallucination")
    repair = next(row for row in rows if row["component"] == "learned_jepa_selected_tail_repair")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)
    axes[0].bar(range(len(rows)), status_values, color=["#2563eb" if value == 1.0 else "#f59e0b" for value in status_values])
    axes[0].set_xticks(range(len(rows)), names, rotation=45, ha="right", fontsize=7)
    axes[0].set_yticks([0.0, 0.5, 1.0], ["unsupported", "partial", "supported"])
    axes[0].set_ylim(0.0, 1.08)
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].set_title("Component support", fontsize=10)

    metrics = [
        ("score gain", float(learned["raw_score_gain"])),
        ("real change", float(learned["raw_real_change"])),
        ("cal repair", float(repair["calibrated_minus_raw_high_n"])),
        ("tail cal repair", float(repair["tail_calibrated_minus_raw_high_n"])),
        ("safe repair", float(repair["safe_tail_calibrated_minus_raw_high_n"])),
        ("value repair", float(repair["value_minus_raw_high_n"])),
    ]
    colors = ["#2563eb", "#b23a48", "#10b981", "#0f766e", "#6366f1", "#111827"]
    axes[1].bar([name for name, _ in metrics], [value for _, value in metrics], color=colors)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Learned JEPA high-N effect")
    axes[1].tick_params(axis="x", labelrotation=25, labelsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].set_title("Strongest learned evidence", fontsize=10)
    fig.suptitle("Figure 20: central claim evidence bundle")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    num_supported = sum(row["status"] == "SUPPORTED" for row in rows)
    num_partial = sum(row["status"] == "PARTIAL" for row in rows)
    num_unsupported = sum(row["status"] == "UNSUPPORTED" for row in rows)
    learned_failure = next(row for row in rows if row["component"] == "learned_jepa_tail_hallucination")
    learned_repair = next(row for row in rows if row["component"] == "learned_jepa_selected_tail_repair")
    summary = {
        "table": str((out / "tables" / "central_claim_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "central_claim_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig20_central_claim_scorecard.png").relative_to(out.parent)),
        "claim_sentence": CLAIM_SENTENCE,
        "central_claim_supported": bool(num_supported == len(rows)),
        "num_components": len(rows),
        "num_supported": num_supported,
        "num_partial": num_partial,
        "num_unsupported": num_unsupported,
        "learned_raw_score_gain": float(learned_failure["raw_score_gain"]),
        "learned_raw_real_change": float(learned_failure["raw_real_change"]),
        "learned_tail_rank_correlation": float(learned_failure["tail_rank_correlation"]),
        "learned_high_n_regret": float(learned_failure["high_n_regret"]),
        "learned_calibrated_repair": float(learned_repair["calibrated_minus_raw_high_n"]),
        "learned_tail_calibrated_repair": float(learned_repair["tail_calibrated_minus_raw_high_n"]),
        "learned_safe_tail_calibrated_repair": float(learned_repair["safe_tail_calibrated_minus_raw_high_n"]),
        "learned_value_repair": float(learned_repair["value_minus_raw_high_n"]),
        "components": rows,
    }
    write_csv(out / "tables" / "central_claim_scorecard.csv", rows)
    write_json(out / "central_claim_scorecard_summary.json", summary)
    write_markdown(out / "central_claim_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig20_central_claim_scorecard.png", rows)


if __name__ == "__main__":
    main()
