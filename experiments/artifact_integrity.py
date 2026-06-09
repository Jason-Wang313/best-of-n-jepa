from __future__ import annotations

import csv
import importlib.util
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


CURVE_TABLES = [
    "latent_distortion_curves.csv",
    "learned_jepa_curves.csv",
    "visual_jepa_curves.csv",
    "visual_nonlinear_jepa_curves.csv",
    "multimodal_latent_curves.csv",
    "observability_ablation_curves.csv",
    "representation_comparison_curves.csv",
]

OPTIONAL_BENCHMARK_CURVE_TABLES = [
    "gymnasium_latent_benchmark_curves.csv",
]

AGGREGATE_TABLES = [
    "latent_distortion_aggregate.csv",
    "learned_jepa_aggregate.csv",
    "visual_jepa_aggregate.csv",
    "visual_nonlinear_jepa_aggregate.csv",
    "multimodal_latent_aggregate.csv",
    "observability_ablation_aggregate.csv",
    "representation_comparison_aggregate.csv",
]

OPTIONAL_BENCHMARK_AGGREGATE_TABLES = [
    "gymnasium_latent_benchmark_aggregate.csv",
]

REQUIRED_TABLE_FILES = [
    "learned_jepa_calibration_budget.csv",
    "learned_jepa_calibration_budget_aggregate.csv",
    "visual_jepa_calibration_budget.csv",
    "visual_jepa_calibration_budget_aggregate.csv",
    "nonlinear_visual_scorecard.csv",
    "safe_realism_scorecard.csv",
    "pilot_robustness_scorecard.csv",
]

OPTIONAL_ACCEPTANCE_TABLE_FILES = [
    "acceptance_criteria_scorecard.csv",
]

OPTIONAL_BENCHMARK_TABLE_FILES = [
    "gymnasium_benchmark_scorecard.csv",
]

REQUIRED_JSON = [
    "latent_distortion_summary.json",
    "learned_jepa_summary.json",
    "visual_jepa_summary.json",
    "visual_nonlinear_jepa_summary.json",
    "multimodal_latent_summary.json",
    "observability_ablation_summary.json",
    "representation_comparison_summary.json",
    "repair_deployment_summary.json",
    "paper_scorecard_summary.json",
    "exact_law_scorecard_summary.json",
    "interval_scorecard_summary.json",
    "deployment_gate_scorecard_summary.json",
    "tail_false_positive_scorecard_summary.json",
    "rank_preservation_scorecard_summary.json",
    "inference_scaling_scorecard_summary.json",
    "overselection_scorecard_summary.json",
    "central_claim_scorecard_summary.json",
    "claim_margin_scorecard_summary.json",
    "fix_effectiveness_scorecard_summary.json",
    "oracle_gap_closure_scorecard_summary.json",
    "repair_ablation_scorecard_summary.json",
    "nonlinear_visual_scorecard_summary.json",
    "safe_realism_scorecard_summary.json",
    "pilot_robustness_scorecard_summary.json",
]

OPTIONAL_ACCEPTANCE_JSON = [
    "acceptance_criteria_scorecard_summary.json",
]

OPTIONAL_BENCHMARK_JSON = [
    "gymnasium_latent_benchmark_summary.json",
    "gymnasium_benchmark_scorecard_summary.json",
]

REQUIRED_FIGURES = [
    "fig1_learned_jepa_tail_hallucination.png",
    "fig2_learned_jepa_repair_comparison.png",
    "fig3_learned_jepa_tail_diagnostics.png",
    "fig4_learned_jepa_exact_law_validation.png",
    "fig5_repair_deployment_summary.png",
    "fig6_learned_jepa_pilot_budget.png",
    "fig7_visual_jepa_tail_hallucination.png",
    "fig8_visual_jepa_repair_comparison.png",
    "fig9_visual_jepa_tail_diagnostics.png",
    "fig25_visual_jepa_pilot_budget.png",
    "fig26_visual_nonlinear_jepa_tail_hallucination.png",
    "fig27_visual_nonlinear_jepa_repair_comparison.png",
    "fig28_visual_nonlinear_jepa_tail_diagnostics.png",
    "fig10_paper_scorecard.png",
    "fig11_exact_law_scorecard.png",
    "fig12_interval_scorecard.png",
    "fig13_deployment_gate_scorecard.png",
    "fig15_observability_ablation.png",
    "fig16_tail_false_positive_scorecard.png",
    "fig17_rank_preservation_scorecard.png",
    "fig18_inference_scaling_scorecard.png",
    "fig19_overselection_scorecard.png",
    "fig20_central_claim_scorecard.png",
    "fig21_claim_margin_scorecard.png",
    "fig22_fix_effectiveness_scorecard.png",
    "fig23_oracle_gap_closure_scorecard.png",
    "fig24_repair_ablation_scorecard.png",
    "fig31_nonlinear_visual_scorecard.png",
    "fig32_safe_realism_scorecard.png",
    "fig33_pilot_robustness_scorecard.png",
]

OPTIONAL_ACCEPTANCE_FIGURES = [
    "fig34_acceptance_criteria_scorecard.png",
]

OPTIONAL_BENCHMARK_FIGURES = [
    "fig29_gymnasium_latent_benchmark.png",
    "fig30_gymnasium_benchmark_scorecard.png",
]

CURVE_COLUMNS = {
    "N",
    "scorer",
    "exact_selected_real",
    "exact_selected_score",
    "mc_selected_real_mean",
    "mc_selected_score_mean",
    "rank_correlation",
    "tail_rank_correlation",
    "latent_tail_real_gap",
    "top_score_tail_real_utility",
    "oracle_minus_scorer_exact_real",
    "high_n_regret",
    "tail_below_median_rate",
    "tail_bottom_quartile_rate",
    "tail_bottom_quartile_enrichment",
    "tail_real_utility_quantile",
    "marginal_real_per_additional_candidate",
    "stop_rule_n",
    "deployment_gate",
    "exact_vs_mc_real_mae",
    "exact_vs_mc_score_mae",
}

AGGREGATE_COLUMNS = {
    "N",
    "scorer",
    "exact_selected_real_mean",
    "exact_selected_score_mean",
    "exact_selected_real_lo",
    "exact_selected_real_hi",
    "high_n_regret_mean",
    "tail_rank_correlation_mean",
    "latent_tail_real_gap_mean",
    "tail_below_median_rate_mean",
    "tail_bottom_quartile_rate_mean",
    "tail_bottom_quartile_enrichment_mean",
    "tail_real_utility_quantile_mean",
    "exact_vs_mc_real_mae_mean",
}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _file_ok(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _gymnasium_available() -> bool:
    return importlib.util.find_spec("gymnasium") is not None


def _has_columns(path: Path, columns: set[str]) -> bool:
    if not path.exists():
        return False
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return columns.issubset(set(reader.fieldnames or []))


def _check(rows: list[dict[str, Any]], category: str, name: str, ok: bool, evidence: str) -> None:
    rows.append(
        {
            "category": category,
            "check": name,
            "status": "PASS" if ok else "FAIL",
            "evidence": evidence,
        }
    )


def _plot(path: Path, rows: list[dict[str, Any]]) -> None:
    by_category: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = by_category.setdefault(row["category"], {"PASS": 0, "FAIL": 0})
        bucket[row["status"]] += 1
    categories = list(by_category)
    passes = [by_category[item]["PASS"] for item in categories]
    fails = [by_category[item]["FAIL"] for item in categories]
    x = list(range(len(categories)))
    fig, ax = plt.subplots(figsize=(8.8, 3.8), constrained_layout=True)
    ax.bar(x, passes, label="pass", color="#2563eb")
    ax.bar(x, fails, bottom=passes, label="fail", color="#b23a48")
    ax.set_xticks(x, categories, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Artifact checks")
    ax.set_ylim(0, max(1, max(p + f for p, f in zip(passes, fails))) + 1)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle("Figure 14: artifact integrity checks")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_markdown(path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    lines = [
        "# Artifact Integrity Report",
        "",
        "This report is generated from existing result artifacts. It checks file presence, table schemas, central effect-size thresholds, exact-law agreement, interval robustness, deployment gates, selected-tail false positives, rank preservation, inference scaling, over-selection, the central claim bundle, conservative claim margins, safe-scorer realism, pilot robustness, nonlinear visual JEPA validity, optional paper-strengthening acceptance criteria, and optional guarded classic-control benchmark evidence.",
        "",
        "## Summary",
        "",
        f"- Overall status: `{summary['overall_status']}`",
        f"- Checks passed: `{summary['num_pass']}`",
        f"- Checks failed: `{summary['num_fail']}`",
        f"- Figure: `{summary['figure']}`",
        "",
        "## Checks",
        "",
        "| Category | Check | Status | Evidence |",
        "|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {category} | {check} | {status} | {evidence} |".format(
                category=row["category"],
                check=row["check"],
                status=row["status"],
                evidence=str(row["evidence"]).replace("|", "/"),
            )
        )
    lines.append("")
    lines.append("Boundary: integrity checks validate toy artifact consistency and claim traceability, not external robotics validity.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    out = results_dir()
    rows: list[dict[str, Any]] = []
    is_smoke = out.name == "smoke"
    benchmark_required = (not is_smoke) and _gymnasium_available()
    acceptance_present = (out / "acceptance_criteria_scorecard_summary.json").exists()
    curve_tables = CURVE_TABLES + (OPTIONAL_BENCHMARK_CURVE_TABLES if benchmark_required else [])
    aggregate_tables = AGGREGATE_TABLES + (OPTIONAL_BENCHMARK_AGGREGATE_TABLES if benchmark_required else [])
    required_json = REQUIRED_JSON + (OPTIONAL_BENCHMARK_JSON if benchmark_required else []) + (OPTIONAL_ACCEPTANCE_JSON if acceptance_present else [])
    required_table_files = REQUIRED_TABLE_FILES + (OPTIONAL_BENCHMARK_TABLE_FILES if benchmark_required else []) + (OPTIONAL_ACCEPTANCE_TABLE_FILES if acceptance_present else [])
    required_figures = REQUIRED_FIGURES + (OPTIONAL_BENCHMARK_FIGURES if benchmark_required else []) + (OPTIONAL_ACCEPTANCE_FIGURES if acceptance_present else [])
    required_broad_families = 4 if is_smoke else 5
    required_inference_negative_marginal = 4 if is_smoke else 6
    required_inference_stop_before_high_n = 5 if is_smoke else 6
    required_overselection_families = 4 if is_smoke else 5
    required_central_claim_components = 4 if is_smoke else 9
    required_learned_safe_gap = 0.85 if is_smoke else 0.90
    required_visual_safe_gap = 0.75 if is_smoke else 0.80
    required_safe_bottom_reduction_families = 2 if is_smoke else 3

    for name in required_json:
        _check(rows, "files", name, _file_ok(out / name), str(out / name))
    for name in curve_tables + aggregate_tables + required_table_files:
        _check(rows, "files", name, _file_ok(out / "tables" / name), str(out / "tables" / name))
    for name in required_figures:
        _check(rows, "files", name, _file_ok(out / "figures" / name), str(out / "figures" / name))

    for name in curve_tables:
        _check(rows, "schemas", name, _has_columns(out / "tables" / name, CURVE_COLUMNS), "curve table has required selected-tail columns")
    for name in aggregate_tables:
        _check(rows, "schemas", name, _has_columns(out / "tables" / name, AGGREGATE_COLUMNS), "aggregate table has required CI and selected-tail columns")

    paper = _load_json(out / "paper_scorecard_summary.json")
    exact = _load_json(out / "exact_law_scorecard_summary.json")
    interval = _load_json(out / "interval_scorecard_summary.json")
    deployment = _load_json(out / "deployment_gate_scorecard_summary.json")
    tail_fp = _load_json(out / "tail_false_positive_scorecard_summary.json")
    rank_preservation = _load_json(out / "rank_preservation_scorecard_summary.json")
    inference_scaling = _load_json(out / "inference_scaling_scorecard_summary.json")
    overselection = _load_json(out / "overselection_scorecard_summary.json")
    central_claim = _load_json(out / "central_claim_scorecard_summary.json")
    claim_margin = _load_json(out / "claim_margin_scorecard_summary.json")
    fix_effectiveness = _load_json(out / "fix_effectiveness_scorecard_summary.json")
    oracle_gap = _load_json(out / "oracle_gap_closure_scorecard_summary.json")
    repair_ablation = _load_json(out / "repair_ablation_scorecard_summary.json")
    nonlinear_visual = _load_json(out / "nonlinear_visual_scorecard_summary.json")
    safe_realism = _load_json(out / "safe_realism_scorecard_summary.json")
    pilot_robustness = _load_json(out / "pilot_robustness_scorecard_summary.json")
    gymnasium_benchmark = _load_json(out / "gymnasium_benchmark_scorecard_summary.json")
    acceptance = _load_json(out / "acceptance_criteria_scorecard_summary.json")
    learned = _load_json(out / "learned_jepa_summary.json")
    visual = _load_json(out / "visual_jepa_summary.json")
    visual_nonlinear = _load_json(out / "visual_nonlinear_jepa_summary.json")
    observability = _load_json(out / "observability_ablation_summary.json")

    _check(rows, "effect_sizes", "families_audited", int(paper.get("num_families", 0)) >= 5, json.dumps({"num_families": paper.get("num_families")}))
    _check(rows, "effect_sizes", "score_up_utility_down", int(paper.get("num_score_up_utility_down", 0)) >= 3, json.dumps({"num_score_up_utility_down": paper.get("num_score_up_utility_down")}))
    _check(rows, "effect_sizes", "large_high_n_regret", int(paper.get("num_large_high_n_regret", 0)) >= required_broad_families, json.dumps({"num_large_high_n_regret": paper.get("num_large_high_n_regret"), "required": required_broad_families}))
    _check(rows, "effect_sizes", "weak_tail_rank", int(paper.get("num_weak_or_negative_tail_rank", 0)) >= required_broad_families, json.dumps({"num_weak_or_negative_tail_rank": paper.get("num_weak_or_negative_tail_rank"), "required": required_broad_families}))
    _check(rows, "effect_sizes", "value_repairs_tail", int(paper.get("num_value_repairs_tail", 0)) >= 5, json.dumps({"num_value_repairs_tail": paper.get("num_value_repairs_tail")}))
    _check(rows, "effect_sizes", "calibrated_repairs_tail", int(paper.get("num_calibrated_repairs_tail", 0)) >= 4, json.dumps({"num_calibrated_repairs_tail": paper.get("num_calibrated_repairs_tail")}))

    _check(rows, "exact_law", "real_mae_below_0_03", float(exact.get("max_exact_vs_mc_real_mae", 1.0)) <= 0.03, json.dumps({"max_exact_vs_mc_real_mae": exact.get("max_exact_vs_mc_real_mae")}))
    _check(rows, "exact_law", "score_mae_below_0_03", float(exact.get("max_exact_vs_mc_score_mae", 1.0)) <= 0.03, json.dumps({"max_exact_vs_mc_score_mae": exact.get("max_exact_vs_mc_score_mae")}))
    _check(rows, "exact_law", "row_coverage", int(exact.get("total_rows", 0)) >= 200, json.dumps({"total_rows": exact.get("total_rows")}))

    _check(rows, "intervals", "interval_score_up_utility_down", int(interval.get("num_interval_score_up_utility_down", 0)) >= 3, json.dumps({"num_interval_score_up_utility_down": interval.get("num_interval_score_up_utility_down")}))
    _check(rows, "intervals", "interval_large_regret", int(interval.get("num_interval_large_regret", 0)) >= required_broad_families, json.dumps({"num_interval_large_regret": interval.get("num_interval_large_regret"), "required": required_broad_families}))
    _check(rows, "intervals", "interval_weak_tail_rank", int(interval.get("num_interval_weak_tail_rank", 0)) >= required_broad_families, json.dumps({"num_interval_weak_tail_rank": interval.get("num_interval_weak_tail_rank"), "required": required_broad_families}))
    _check(rows, "intervals", "interval_value_repair", int(interval.get("num_interval_value_repair", 0)) >= 5, json.dumps({"num_interval_value_repair": interval.get("num_interval_value_repair")}))
    _check(rows, "intervals", "interval_calibrated_repair", int(interval.get("num_interval_calibrated_repair", 0)) >= 4, json.dumps({"num_interval_calibrated_repair": interval.get("num_interval_calibrated_repair")}))

    _check(rows, "deployment", "raw_block_or_collect", int(deployment.get("num_raw_block_or_collect", 0)) >= required_broad_families, json.dumps({"num_raw_block_or_collect": deployment.get("num_raw_block_or_collect"), "required": required_broad_families}))
    _check(rows, "deployment", "value_allow_or_stop", int(deployment.get("num_value_allow_or_stop", 0)) >= 5, json.dumps({"num_value_allow_or_stop": deployment.get("num_value_allow_or_stop")}))
    _check(rows, "deployment", "calibrated_gate_improvements", int(deployment.get("num_calibrated_gate_improvements", 0)) >= 4, json.dumps({"num_calibrated_gate_improvements": deployment.get("num_calibrated_gate_improvements")}))
    _check(rows, "deployment", "value_gate_improvements", int(deployment.get("num_value_gate_improvements", 0)) >= required_broad_families, json.dumps({"num_value_gate_improvements": deployment.get("num_value_gate_improvements"), "required": required_broad_families}))

    _check(rows, "tail_false_positive", "families_audited", int(tail_fp.get("num_families", 0)) >= 6, json.dumps({"num_families": tail_fp.get("num_families")}))
    _check(
        rows,
        "tail_false_positive",
        "raw_bottom_quartile_enrichment",
        int(tail_fp.get("num_raw_bottom_quartile_enriched", 0)) >= 3,
        json.dumps({"num_raw_bottom_quartile_enriched": tail_fp.get("num_raw_bottom_quartile_enriched")}),
    )
    _check(
        rows,
        "tail_false_positive",
        "raw_tail_quantile_below_half",
        int(tail_fp.get("num_raw_tail_quantile_below_half", 0)) >= 3,
        json.dumps({"num_raw_tail_quantile_below_half": tail_fp.get("num_raw_tail_quantile_below_half")}),
    )
    _check(
        rows,
        "tail_false_positive",
        "repairs_reduce_bottom_quartile",
        int(tail_fp.get("num_value_or_mode_reduces_bottom_quartile", 0)) >= 3,
        json.dumps({"num_value_or_mode_reduces_bottom_quartile": tail_fp.get("num_value_or_mode_reduces_bottom_quartile")}),
    )

    _check(
        rows,
        "rank_preservation",
        "families_audited",
        int(rank_preservation.get("num_families", 0)) >= 6,
        json.dumps({"num_families": rank_preservation.get("num_families")}),
    )
    _check(
        rows,
        "rank_preservation",
        "raw_rank_preservation_violations",
        int(rank_preservation.get("num_raw_rank_preservation_violations", 0)) >= 5,
        json.dumps({"num_raw_rank_preservation_violations": rank_preservation.get("num_raw_rank_preservation_violations")}),
    )
    _check(
        rows,
        "rank_preservation",
        "raw_tail_quality_bad",
        int(rank_preservation.get("num_raw_tail_quality_bad", 0)) >= 3,
        json.dumps({"num_raw_tail_quality_bad": rank_preservation.get("num_raw_tail_quality_bad")}),
    )
    _check(
        rows,
        "rank_preservation",
        "value_or_mode_tail_repairs",
        int(rank_preservation.get("num_value_or_mode_tail_repairs", 0)) >= 5,
        json.dumps({"num_value_or_mode_tail_repairs": rank_preservation.get("num_value_or_mode_tail_repairs")}),
    )
    _check(
        rows,
        "rank_preservation",
        "value_or_mode_tail_safe",
        int(rank_preservation.get("num_value_or_mode_tail_safe", 0)) >= 5,
        json.dumps({"num_value_or_mode_tail_safe": rank_preservation.get("num_value_or_mode_tail_safe")}),
    )

    _check(
        rows,
        "inference_scaling",
        "families_audited",
        int(inference_scaling.get("num_families", 0)) >= 6,
        json.dumps({"num_families": inference_scaling.get("num_families")}),
    )
    _check(
        rows,
        "inference_scaling",
        "raw_score_improves_all_steps",
        int(inference_scaling.get("num_raw_score_improves_all_steps", 0)) >= 6,
        json.dumps({"num_raw_score_improves_all_steps": inference_scaling.get("num_raw_score_improves_all_steps")}),
    )
    _check(
        rows,
        "inference_scaling",
        "raw_score_up_utility_down",
        int(inference_scaling.get("num_raw_score_up_utility_down", 0)) >= 4,
        json.dumps({"num_raw_score_up_utility_down": inference_scaling.get("num_raw_score_up_utility_down")}),
    )
    _check(
        rows,
        "inference_scaling",
        "raw_negative_real_marginal",
        int(inference_scaling.get("num_raw_any_negative_real_marginal", 0)) >= required_inference_negative_marginal,
        json.dumps(
            {
                "num_raw_any_negative_real_marginal": inference_scaling.get("num_raw_any_negative_real_marginal"),
                "required": required_inference_negative_marginal,
            }
        ),
    )
    _check(
        rows,
        "inference_scaling",
        "raw_stop_before_high_n",
        int(inference_scaling.get("num_raw_stop_before_high_n", 0)) >= required_inference_stop_before_high_n,
        json.dumps(
            {
                "num_raw_stop_before_high_n": inference_scaling.get("num_raw_stop_before_high_n"),
                "required": required_inference_stop_before_high_n,
            }
        ),
    )
    _check(
        rows,
        "inference_scaling",
        "value_or_mode_high_n_repairs",
        int(inference_scaling.get("num_value_or_mode_high_n_repairs", 0)) >= 6,
        json.dumps({"num_value_or_mode_high_n_repairs": inference_scaling.get("num_value_or_mode_high_n_repairs")}),
    )

    _check(
        rows,
        "overselection",
        "families_audited",
        int(overselection.get("num_families", 0)) >= 6,
        json.dumps({"num_families": overselection.get("num_families")}),
    )
    _check(
        rows,
        "overselection",
        "real_peak_before_high_n",
        int(overselection.get("num_raw_real_peak_before_high_n", 0)) >= required_overselection_families,
        json.dumps(
            {
                "num_raw_real_peak_before_high_n": overselection.get("num_raw_real_peak_before_high_n"),
                "required": required_overselection_families,
            }
        ),
    )
    _check(
        rows,
        "overselection",
        "overselection_loss",
        int(overselection.get("num_raw_overselection_loss_gt_0_03", 0)) >= required_overselection_families,
        json.dumps(
            {
                "num_raw_overselection_loss_gt_0_03": overselection.get("num_raw_overselection_loss_gt_0_03"),
                "required": required_overselection_families,
            }
        ),
    )
    _check(
        rows,
        "overselection",
        "severe_overselection_loss",
        int(overselection.get("num_raw_severe_overselection_loss", 0)) >= 4,
        json.dumps({"num_raw_severe_overselection_loss": overselection.get("num_raw_severe_overselection_loss")}),
    )
    _check(
        rows,
        "overselection",
        "score_keeps_improving_after_peak",
        int(overselection.get("num_raw_score_keeps_improving_after_peak", 0)) >= required_overselection_families,
        json.dumps(
            {
                "num_raw_score_keeps_improving_after_peak": overselection.get("num_raw_score_keeps_improving_after_peak"),
                "required": required_overselection_families,
            }
        ),
    )
    _check(
        rows,
        "overselection",
        "value_or_mode_high_n_repairs",
        int(overselection.get("num_value_or_mode_high_n_repairs", 0)) >= 6,
        json.dumps({"num_value_or_mode_high_n_repairs": overselection.get("num_value_or_mode_high_n_repairs")}),
    )

    _check(
        rows,
        "central_claim",
        "components_present",
        int(central_claim.get("num_components", 0)) >= 9,
        json.dumps({"num_components": central_claim.get("num_components")}),
    )
    _check(
        rows,
        "central_claim",
        "components_supported",
        int(central_claim.get("num_supported", 0)) >= required_central_claim_components,
        json.dumps(
            {
                "num_supported": central_claim.get("num_supported"),
                "required": required_central_claim_components,
            }
        ),
    )
    _check(
        rows,
        "central_claim",
        "no_unsupported_components",
        int(central_claim.get("num_unsupported", 1)) == 0,
        json.dumps({"num_unsupported": central_claim.get("num_unsupported")}),
    )
    _check(
        rows,
        "central_claim",
        "learned_failure_strength",
        float(central_claim.get("learned_raw_score_gain", 0.0)) > 1.0
        and float(central_claim.get("learned_raw_real_change", 1.0)) < -0.25
        and float(central_claim.get("learned_high_n_regret", 0.0)) > 0.50,
        json.dumps(
            {
                "learned_raw_score_gain": central_claim.get("learned_raw_score_gain"),
                "learned_raw_real_change": central_claim.get("learned_raw_real_change"),
                "learned_high_n_regret": central_claim.get("learned_high_n_regret"),
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "central_claim",
        "learned_repair_strength",
        float(central_claim.get("learned_calibrated_repair", 0.0)) > 0.40
        and float(central_claim.get("learned_value_repair", 0.0)) > 1.0,
        json.dumps(
            {
                "learned_calibrated_repair": central_claim.get("learned_calibrated_repair"),
                "learned_value_repair": central_claim.get("learned_value_repair"),
            },
            sort_keys=True,
        ),
    )

    _check(
        rows,
        "claim_margins",
        "families_audited",
        int(claim_margin.get("num_families", 0)) >= 6,
        json.dumps({"num_families": claim_margin.get("num_families")}),
    )
    _check(
        rows,
        "claim_margins",
        "learned_and_visual_robust",
        claim_margin.get("learned_jepa_robust_hallucination_margin") is True
        and claim_margin.get("visual_jepa_robust_hallucination_margin") is True,
        json.dumps(
            {
                "learned_jepa_robust_hallucination_margin": claim_margin.get("learned_jepa_robust_hallucination_margin"),
                "visual_jepa_robust_hallucination_margin": claim_margin.get("visual_jepa_robust_hallucination_margin"),
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "claim_margins",
        "robust_hallucination_count",
        int(claim_margin.get("num_robust_hallucination_margin", 0)) >= (2 if is_smoke else 3),
        json.dumps(
            {
                "num_robust_hallucination_margin": claim_margin.get("num_robust_hallucination_margin"),
                "required": 2 if is_smoke else 3,
            }
        ),
    )
    _check(
        rows,
        "claim_margins",
        "repair_lower_bounds",
        int(claim_margin.get("num_robust_value_or_mode_repair", 0)) >= 6
        and int(claim_margin.get("num_robust_calibrated_or_mode_repair", 0)) >= (4 if is_smoke else 5),
        json.dumps(
            {
                "num_robust_value_or_mode_repair": claim_margin.get("num_robust_value_or_mode_repair"),
                "num_robust_calibrated_or_mode_repair": claim_margin.get("num_robust_calibrated_or_mode_repair"),
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "claim_margins",
        "learned_repair_lower_bounds",
        float(claim_margin.get("learned_jepa_calibrated_repair_lower", 0.0)) > 0.50
        and float(claim_margin.get("learned_jepa_value_repair_lower", 0.0)) > 1.0,
        json.dumps(
            {
                "learned_jepa_calibrated_repair_lower": claim_margin.get("learned_jepa_calibrated_repair_lower"),
                "learned_jepa_value_repair_lower": claim_margin.get("learned_jepa_value_repair_lower"),
            },
            sort_keys=True,
        ),
    )

    _check(
        rows,
        "safe_repair",
        "fix_effectiveness_present",
        int(fix_effectiveness.get("num_families", 0)) >= 5
        and int(fix_effectiveness.get("num_safe_improves_raw", 0)) >= 5,
        json.dumps(
            {
                "num_families": fix_effectiveness.get("num_families"),
                "num_safe_improves_raw": fix_effectiveness.get("num_safe_improves_raw"),
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "safe_repair",
        "learned_oracle_gap_closed",
        float(oracle_gap.get("learned_jepa_safe_gap_closed", 0.0)) >= required_learned_safe_gap,
        json.dumps(
            {
                "learned_jepa_safe_gap_closed": oracle_gap.get("learned_jepa_safe_gap_closed"),
                "required": required_learned_safe_gap,
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "safe_repair",
        "visual_oracle_gap_closed",
        float(oracle_gap.get("visual_jepa_safe_gap_closed", 0.0)) >= required_visual_safe_gap,
        json.dumps(
            {
                "visual_jepa_safe_gap_closed": oracle_gap.get("visual_jepa_safe_gap_closed"),
                "required": required_visual_safe_gap,
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "safe_repair",
        "tail_false_positive_reduction",
        int(oracle_gap.get("num_core_bottom_quartile_reduction_50", 0)) >= required_safe_bottom_reduction_families,
        json.dumps(
            {
                "num_core_bottom_quartile_reduction_50": oracle_gap.get("num_core_bottom_quartile_reduction_50"),
                "required": required_safe_bottom_reduction_families,
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "safe_repair",
        "positive_conservative_lower_bounds",
        oracle_gap.get("learned_visual_positive_conservative_lower") is True
        and float(claim_margin.get("learned_jepa_safe_repair_lower", 0.0)) > 0.0
        and float(claim_margin.get("visual_jepa_safe_repair_lower", 0.0)) > 0.0,
        json.dumps(
            {
                "learned_visual_positive_conservative_lower": oracle_gap.get("learned_visual_positive_conservative_lower"),
                "learned_jepa_safe_repair_lower": claim_margin.get("learned_jepa_safe_repair_lower"),
                "visual_jepa_safe_repair_lower": claim_margin.get("visual_jepa_safe_repair_lower"),
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "safe_repair",
        "ablation_safe_beats_tail",
        repair_ablation.get("learned_jepa_safe_beats_tail") is True
        and repair_ablation.get("visual_jepa_safe_beats_tail") is True,
        json.dumps(
            {
                "learned_jepa_safe_beats_tail": repair_ablation.get("learned_jepa_safe_beats_tail"),
                "visual_jepa_safe_beats_tail": repair_ablation.get("visual_jepa_safe_beats_tail"),
            },
            sort_keys=True,
        ),
    )

    _check(
        rows,
        "safe_realism",
        "no_value_safe_improves_raw",
        safe_realism.get("learned_visual_no_value_improves_raw") is True,
        json.dumps(
            {
                "learned_visual_no_value_improves_raw": safe_realism.get("learned_visual_no_value_improves_raw"),
                "num_families": safe_realism.get("num_families"),
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "safe_realism",
        "no_value_positive_lower_bounds",
        safe_realism.get("learned_visual_positive_no_value_lower") is True,
        json.dumps(
            {
                "learned_visual_positive_no_value_lower": safe_realism.get("learned_visual_positive_no_value_lower"),
                "safe_realism_guard_passed": safe_realism.get("safe_realism_guard_passed"),
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "pilot_robustness",
        "budget_rows_present",
        (int(pilot_robustness.get("num_rows", 0)) > 0 if is_smoke else pilot_robustness.get("pilot_robustness_guard_passed") is True),
        json.dumps(
            {
                "learned_budget_states": pilot_robustness.get("learned_budget_states"),
                "visual_budget_states": pilot_robustness.get("visual_budget_states"),
                "guard": pilot_robustness.get("pilot_robustness_guard_passed"),
                "smoke": is_smoke,
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "nonlinear_visual",
        "nonlinear_visual_guard",
        nonlinear_visual.get("nonlinear_visual_guard_passed") is True,
        json.dumps(
            {
                "nonlinear_visual_guard_passed": nonlinear_visual.get("nonlinear_visual_guard_passed"),
                "artifact_present": nonlinear_visual.get("artifact_present"),
            },
            sort_keys=True,
        ),
    )
    if benchmark_required:
        _check(
            rows,
            "gymnasium_benchmark",
            "classic_control_guard",
            gymnasium_benchmark.get("benchmark_guard_passed") is True
            and int(gymnasium_benchmark.get("num_envs_passing_guard", 0)) >= 2,
            json.dumps(
                {
                    "benchmark_guard_passed": gymnasium_benchmark.get("benchmark_guard_passed"),
                    "num_envs_passing_guard": gymnasium_benchmark.get("num_envs_passing_guard"),
                    "dependency_available": gymnasium_benchmark.get("dependency_available"),
                },
                sort_keys=True,
            ),
        )
    if acceptance_present:
        _check(
            rows,
            "acceptance_criteria",
            "paper_strengthening_acceptance_guard",
            acceptance.get("overall_status") == "PASS"
            and int(acceptance.get("num_fail", 1)) == 0
            and int(acceptance.get("num_criteria", 0)) >= 15,
            json.dumps(
                {
                    "overall_status": acceptance.get("overall_status"),
                    "num_criteria": acceptance.get("num_criteria"),
                    "num_fail": acceptance.get("num_fail"),
                },
                sort_keys=True,
            ),
        )

    _check(
        rows,
        "observability",
        "hidden_blind_failure",
        float(observability.get("hidden_blind_score_gain", 0.0)) > 1.0
        and float(observability.get("hidden_blind_real_change", 0.0)) < -0.20
        and float(observability.get("hidden_blind_high_n_regret", 0.0)) > 1.0,
        json.dumps(
            {
                "hidden_blind_score_gain": observability.get("hidden_blind_score_gain"),
                "hidden_blind_real_change": observability.get("hidden_blind_real_change"),
                "hidden_blind_high_n_regret": observability.get("hidden_blind_high_n_regret"),
            },
            sort_keys=True,
        ),
    )
    _check(
        rows,
        "observability",
        "mode_observability_repairs_tail",
        observability.get("supports_observability_mechanism") is True
        and float(observability.get("mode_aware_minus_hidden_blind_real", 0.0)) > 1.0
        and float(observability.get("regret_reduction", 0.0)) > 1.0
        and float(observability.get("tail_gap_improvement", 0.0)) > 1.0,
        json.dumps(
            {
                "mode_aware_minus_hidden_blind_real": observability.get("mode_aware_minus_hidden_blind_real"),
                "regret_reduction": observability.get("regret_reduction"),
                "tail_gap_improvement": observability.get("tail_gap_improvement"),
                "supports_observability_mechanism": observability.get("supports_observability_mechanism"),
            },
            sort_keys=True,
        ),
    )

    learned_checklist = learned.get("jepa_validity_checklist", {})
    _check(rows, "jepa_validity", "learned_encoder", learned_checklist.get("learned_latent_encoder") is True, json.dumps(learned_checklist, sort_keys=True))
    _check(rows, "jepa_validity", "action_conditioned_predictor", learned_checklist.get("learned_action_conditioned_predictor") is True, json.dumps(learned_checklist, sort_keys=True))
    _check(rows, "jepa_validity", "target_future_embedding", learned_checklist.get("predictive_target_embedding") is True, json.dumps(learned_checklist, sort_keys=True))
    _check(rows, "jepa_validity", "latent_scoring_no_reconstruction_main_objective", learned_checklist.get("latent_space_prediction_and_scoring") is True and learned_checklist.get("raw_reconstruction_main_objective") is False, json.dumps(learned_checklist, sort_keys=True))
    visual_checklist = visual.get("jepa_validity_checklist", {})
    _check(
        rows,
        "jepa_validity",
        "visual_jepa_artifact",
        visual_checklist.get("visual_observations") is True,
        json.dumps({"visual_observations": visual_checklist.get("visual_observations")}),
    )
    visual_nonlinear_checklist = visual_nonlinear.get("jepa_validity_checklist", {})
    _check(
        rows,
        "jepa_validity",
        "visual_nonlinear_jepa_artifact",
        visual_nonlinear_checklist.get("visual_observations") is True
        and visual_nonlinear_checklist.get("nonlinear_encoder") is True
        and visual_nonlinear_checklist.get("raw_reconstruction_main_objective") is False,
        json.dumps(
            {
                "visual_observations": visual_nonlinear_checklist.get("visual_observations"),
                "nonlinear_encoder": visual_nonlinear_checklist.get("nonlinear_encoder"),
                "raw_reconstruction_main_objective": visual_nonlinear_checklist.get("raw_reconstruction_main_objective"),
            },
            sort_keys=True,
        ),
    )

    support_docs = [
        ROOT / "docs" / "claim_traceability_matrix.md",
        ROOT / "docs" / "reproducibility_manifest.md",
        ROOT / "paper" / "figure_captions.md",
    ]
    for doc in support_docs:
        _check(rows, "paper_support", doc.name, _file_ok(doc), str(doc.relative_to(ROOT)))

    num_fail = sum(row["status"] == "FAIL" for row in rows)
    summary = {
        "table": str((out / "tables" / "artifact_integrity_checks.csv").relative_to(out.parent)),
        "markdown": str((out / "artifact_integrity_report.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig14_artifact_integrity.png").relative_to(out.parent)),
        "overall_status": "PASS" if num_fail == 0 else "FAIL",
        "num_checks": len(rows),
        "num_pass": len(rows) - num_fail,
        "num_fail": num_fail,
        "failed_checks": [row for row in rows if row["status"] == "FAIL"],
    }
    write_csv(out / "tables" / "artifact_integrity_checks.csv", rows)
    write_json(out / "artifact_integrity_summary.json", summary)
    _write_markdown(out / "artifact_integrity_report.md", rows, summary)
    _plot(out / "figures" / "fig14_artifact_integrity.png", rows)
    if num_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
