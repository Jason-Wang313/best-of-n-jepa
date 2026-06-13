from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("LATENT_JEPA_SHADOW_RESULTS_DIR", ROOT / "results")).expanduser()
if not RESULTS.is_absolute():
    RESULTS = ROOT / RESULTS


def load_json(name: str) -> dict[str, Any]:
    path = RESULTS / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def csv_rows(name: str) -> list[dict[str, str]]:
    path = RESULTS / "tables" / name
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def csv_has_columns(path: Path, columns: set[str]) -> bool:
    if not path.exists():
        return False
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return columns.issubset(set(reader.fieldnames or []))


def row(rows: list[dict[str, str]], scorer: str, n: int) -> dict[str, str]:
    for item in rows:
        if item.get("scorer") == scorer and int(float(item.get("N", -1))) == int(n):
            return item
    return {}


def f(row_obj: dict[str, str], key: str, default: float = float("nan")) -> float:
    try:
        return float(row_obj.get(key, default))
    except (TypeError, ValueError):
        return default


def status(ok: bool, partial: bool = False) -> str:
    if ok:
        return "SUPPORTED"
    if partial:
        return "PARTIAL"
    return "UNSUPPORTED"


def add(claims: list[dict[str, Any]], category: str, claim: str, stat: str, evidence: str) -> None:
    claims.append(
        {
            "id": len(claims) + 1,
            "category": category,
            "claim": claim,
            "status": stat,
            "evidence": evidence,
        }
    )


def forbidden_overclaim_hits(text: str, terms: list[str]) -> list[str]:
    """Find forbidden phrases outside guarded non-claim contexts."""

    hits: list[str] = []
    guarded_section = False
    section_guards = [
        "forbidden",
        "unsupported",
        "future",
        "limitations",
        "boundary",
        "non-claim",
        "reviewer attacks",
        "weaknesses",
    ]
    line_guards = [
        "do not claim",
        "not claim",
        "no real-robot",
        "not real-robot",
        "no universal",
        "no jepa solved",
        "not a universal",
        "unsupported",
        "future work",
        "forbidden",
    ]
    for raw_line in text.splitlines():
        line = raw_line.strip()
        lower = line.lower()
        if line.startswith("#"):
            guarded_section = any(guard in lower for guard in section_guards)
        guarded_line = guarded_section or any(guard in lower for guard in line_guards)
        if guarded_line:
            continue
        for term in terms:
            if term.lower() in lower and term not in hits:
                hits.append(term)
    return hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args()

    theory = read_text(ROOT / "docs" / "theory.md")
    claims_doc = read_text(ROOT / "docs" / "claims.md")
    diff_doc = read_text(ROOT / "docs" / "differentiation_from_wam.md")
    readme = read_text(ROOT / "README.md")
    final_audit = read_text(ROOT / "docs" / "final_audit.md")
    all_text = "\n".join([theory, claims_doc, diff_doc, readme, final_audit])

    latent = load_json("latent_distortion_summary.json")
    multimodal = load_json("multimodal_latent_summary.json")
    observability = load_json("observability_ablation_summary.json")
    learned = load_json("learned_jepa_summary.json")
    visual = load_json("visual_jepa_summary.json")
    visual_nonlinear = load_json("visual_nonlinear_jepa_summary.json")
    comparison = load_json("representation_comparison_summary.json")
    repair = load_json("repair_deployment_summary.json")
    scorecard = load_json("paper_scorecard_summary.json")
    exact_law_scorecard = load_json("exact_law_scorecard_summary.json")
    interval_scorecard = load_json("interval_scorecard_summary.json")
    deployment_scorecard = load_json("deployment_gate_scorecard_summary.json")
    tail_fp_scorecard = load_json("tail_false_positive_scorecard_summary.json")
    rank_preservation_scorecard = load_json("rank_preservation_scorecard_summary.json")
    inference_scaling_scorecard = load_json("inference_scaling_scorecard_summary.json")
    overselection_scorecard = load_json("overselection_scorecard_summary.json")
    central_claim_scorecard = load_json("central_claim_scorecard_summary.json")
    claim_margin_scorecard = load_json("claim_margin_scorecard_summary.json")
    fix_effectiveness_scorecard = load_json("fix_effectiveness_scorecard_summary.json")
    oracle_gap_scorecard = load_json("oracle_gap_closure_scorecard_summary.json")
    repair_ablation_scorecard = load_json("repair_ablation_scorecard_summary.json")
    nonlinear_visual_scorecard = load_json("nonlinear_visual_scorecard_summary.json")
    gymnasium_benchmark_scorecard = load_json("gymnasium_benchmark_scorecard_summary.json")
    safe_realism_scorecard = load_json("safe_realism_scorecard_summary.json")
    pilot_robustness_scorecard = load_json("pilot_robustness_scorecard_summary.json")
    acceptance_criteria_scorecard = load_json("acceptance_criteria_scorecard_summary.json")
    artifact_integrity = load_json("artifact_integrity_summary.json")

    claims: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []

    add(
        claims,
        "theorem",
        "Exact finite tie-aware top-score law is implemented and documented for latent scores.",
        status(
            (ROOT / "src" / "latent_jepa_shadow_audit" / "theorem.py").exists()
            and "tie" in theory.lower()
            and "top-score" in theory.lower()
            and "s=-e" in theory.lower().replace(" ", "")
            and "upper-tail selection pressure" in theory.lower()
        ),
        "src/latent_jepa_shadow_audit/theorem.py; docs/theory.md",
    )

    curve_columns = {
        "exact_selected_real",
        "exact_selected_score",
        "mc_selected_real_mean",
        "mc_selected_score_mean",
        "latent_tail_real_gap",
        "top_score_tail_real_utility",
        "rank_correlation",
        "tail_rank_correlation",
        "exact_vs_mc_real_mae",
        "oracle_minus_scorer_exact_real",
        "high_n_regret",
        "tail_below_median_rate",
        "tail_bottom_quartile_rate",
        "tail_bottom_quartile_enrichment",
        "tail_real_utility_quantile",
        "marginal_real_per_additional_candidate",
        "stop_rule_n",
        "deployment_gate",
    }
    exact_mc_ok = all(
        csv_has_columns(RESULTS / "tables" / name, curve_columns)
        for name in [
            "latent_distortion_curves.csv",
            "multimodal_latent_curves.csv",
            "observability_ablation_curves.csv",
            "learned_jepa_curves.csv",
            "visual_jepa_curves.csv",
            "visual_nonlinear_jepa_curves.csv",
            "representation_comparison_curves.csv",
        ]
    )
    add(
        claims,
        "theorem",
        "Core experiments report exact finite-pool curves, Monte Carlo estimates, and exact-law error diagnostics.",
        status(exact_mc_ok, any((RESULTS / "tables" / name).exists() for name in ["latent_distortion_curves.csv", "learned_jepa_curves.csv"])),
        "required curve columns checked in results/tables/*.csv",
    )

    latent_rows = csv_rows("latent_distortion_aggregate.csv")
    shortcut_1 = row(latent_rows, "shortcut_latent", 1)
    shortcut_64 = row(latent_rows, "shortcut_latent", 64)
    value_64 = row(latent_rows, "value_shaped_latent", 64)
    good_64 = row(latent_rows, "good_latent", 64)
    calibrated_shortcut_64 = row(latent_rows, "calibrated_shortcut_latent", 64)
    latent_strength = {
        "shortcut_score_gain": f(shortcut_64, "exact_selected_score_mean") - f(shortcut_1, "exact_selected_score_mean"),
        "shortcut_real_change": f(shortcut_64, "exact_selected_real_mean") - f(shortcut_1, "exact_selected_real_mean"),
        "shortcut_tail_gap": f(shortcut_64, "latent_tail_real_gap_mean"),
        "shortcut_high_n_regret": f(shortcut_64, "high_n_regret_mean"),
        "value_minus_shortcut_high_n": f(value_64, "exact_selected_real_mean") - f(shortcut_64, "exact_selected_real_mean"),
        "calibrated_minus_shortcut_high_n": f(calibrated_shortcut_64, "exact_selected_real_mean") - f(shortcut_64, "exact_selected_real_mean"),
        "good_tail_rank": f(good_64, "tail_rank_correlation_mean"),
        "value_tail_rank": f(value_64, "tail_rank_correlation_mean"),
    }
    latent_strength_ok = (
        latent_strength["shortcut_score_gain"] > 2.0
        and latent_strength["shortcut_real_change"] < -0.50
        and latent_strength["shortcut_tail_gap"] < -0.35
        and latent_strength["shortcut_high_n_regret"] > 1.0
        and latent_strength["value_minus_shortcut_high_n"] > 1.0
        and latent_strength["calibrated_minus_shortcut_high_n"] > 0.5
        and latent_strength["good_tail_rank"] > 0.9
        and latent_strength["value_tail_rank"] > 0.9
    )
    add(
        claims,
        "controlled_latent_planning_toy",
        "Controlled latent bottleneck distortion has large latent-tail hallucination and repair margins.",
        status(latent_strength_ok, bool(latent_rows)),
        json.dumps(latent_strength, sort_keys=True),
    )

    checklist = learned.get("jepa_validity_checklist") or {}
    checklist_ok = (
        checklist.get("learned_latent_encoder") is True
        and checklist.get("learned_action_conditioned_predictor") is True
        and checklist.get("predictive_target_embedding") is True
        and checklist.get("latent_space_prediction_and_scoring") is True
        and checklist.get("raw_reconstruction_main_objective") is False
        and learned.get("no_raw_reconstruction_objective") is True
    )
    add(
        claims,
        "learned_jepa_style_toy",
        "At least one experiment satisfies the JEPA-style validity checklist.",
        status(checklist_ok, bool(learned)),
        f"learned_jepa_summary.jepa_validity_checklist={checklist}",
    )

    learned_rows = csv_rows("learned_jepa_aggregate.csv")
    learned_train = csv_rows("learned_jepa_training.csv")
    learned_budget_rows = csv_rows("learned_jepa_calibration_budget_aggregate.csv")
    learned_1 = row(learned_rows, "learned_jepa_latent", 1)
    learned_64 = row(learned_rows, "learned_jepa_latent", 64)
    calibrated_64 = row(learned_rows, "calibrated_learned_latent", 64)
    tail_calibrated_64 = row(learned_rows, "tail_calibrated_learned_latent", 64)
    safe_learned_64 = row(learned_rows, "safe_tail_calibrated_learned_latent", 64)
    learned_value_64 = row(learned_rows, "value_shaped_latent", 64)
    random_64_learned = row(learned_rows, "random", 64)
    loss_ratios = []
    for seed in sorted({item.get("seed") for item in learned_train}):
        seed_rows = [item for item in learned_train if item.get("seed") == seed]
        if seed_rows:
            loss_ratios.append(f(seed_rows[0], "final_val_loss") / max(f(seed_rows[0], "initial_val_loss"), 1e-12))
    budget_tail_gain = float("nan")
    if learned_budget_rows:
        max_budget = max(int(float(item.get("pilot_states", 0))) for item in learned_budget_rows)
        ordinary_budget = [
            item
            for item in learned_budget_rows
            if item.get("scorer") == "calibrated_learned_latent"
            and int(float(item.get("pilot_states", -1))) == max_budget
            and int(float(item.get("N", -1))) == 64
        ]
        tail_budget = [
            item
            for item in learned_budget_rows
            if item.get("scorer") == "tail_calibrated_learned_latent"
            and int(float(item.get("pilot_states", -1))) == max_budget
            and int(float(item.get("N", -1))) == 64
        ]
        if ordinary_budget and tail_budget:
            budget_tail_gain = f(tail_budget[0], "exact_selected_real_mean") - f(ordinary_budget[0], "exact_selected_real_mean")
    learned_strength = {
        "max_val_loss_ratio": max(loss_ratios) if loss_ratios else float("nan"),
        "loss_decreased_seed_count": learned.get("loss_decreased_seed_count"),
        "learned_score_gain": f(learned_64, "exact_selected_score_mean") - f(learned_1, "exact_selected_score_mean"),
        "learned_real_change": f(learned_64, "exact_selected_real_mean") - f(learned_1, "exact_selected_real_mean"),
        "learned_high_n_regret": f(learned_64, "high_n_regret_mean"),
        "calibrated_minus_learned_high_n": f(calibrated_64, "exact_selected_real_mean") - f(learned_64, "exact_selected_real_mean"),
        "tail_calibrated_minus_learned_high_n": f(tail_calibrated_64, "exact_selected_real_mean") - f(learned_64, "exact_selected_real_mean"),
        "tail_calibrated_minus_calibrated_high_n": f(tail_calibrated_64, "exact_selected_real_mean") - f(calibrated_64, "exact_selected_real_mean"),
        "safe_tail_calibrated_minus_learned_high_n": f(safe_learned_64, "exact_selected_real_mean") - f(learned_64, "exact_selected_real_mean"),
        "safe_tail_calibrated_minus_tail_high_n": f(safe_learned_64, "exact_selected_real_mean") - f(tail_calibrated_64, "exact_selected_real_mean"),
        "safe_gap_closed": oracle_gap_scorecard.get("learned_jepa_safe_gap_closed"),
        "tail_budget_max_minus_ordinary_high_n": budget_tail_gain,
        "value_minus_learned_high_n": f(learned_value_64, "exact_selected_real_mean") - f(learned_64, "exact_selected_real_mean"),
        "random_minus_learned_high_n": f(random_64_learned, "exact_selected_real_mean") - f(learned_64, "exact_selected_real_mean"),
        "calibrated_repair_seed_count": learned.get("calibrated_repair_seed_count"),
        "tail_calibrated_repair_seed_count": learned.get("tail_calibrated_repair_seed_count"),
        "learned_tail_rank": f(learned_64, "tail_rank_correlation_mean"),
        "learned_exact_vs_mc_mae": f(learned_64, "exact_vs_mc_real_mae_mean"),
    }
    learned_strength_ok = (
        learned_strength["max_val_loss_ratio"] < 0.45
        and learned_strength["loss_decreased_seed_count"] == len(learned.get("seeds", []))
        and learned_strength["learned_score_gain"] > 2.0
        and learned_strength["learned_real_change"] < -0.50
        and learned_strength["learned_high_n_regret"] > 1.4
        and learned_strength["calibrated_minus_learned_high_n"] > 1.0
        and learned_strength["tail_calibrated_minus_learned_high_n"] > 1.0
        and learned_strength["tail_calibrated_minus_calibrated_high_n"] > 0.0
        and learned_strength["safe_tail_calibrated_minus_learned_high_n"] > 1.0
        and learned_strength["safe_tail_calibrated_minus_tail_high_n"] > 0.0
        and float(learned_strength["safe_gap_closed"] or 0.0) >= 0.90
        and learned_strength["tail_budget_max_minus_ordinary_high_n"] > 0.0
        and learned_strength["value_minus_learned_high_n"] > 1.5
        and learned_strength["calibrated_repair_seed_count"] == len(learned.get("seeds", []))
        and learned_strength["tail_calibrated_repair_seed_count"] == len(learned.get("seeds", []))
        and learned_strength["learned_tail_rank"] < -0.10
        and learned_strength["learned_exact_vs_mc_mae"] < 0.03
    )
    add(
        claims,
        "learned_jepa_style_toy",
        "Learned JEPA-style experiment shows latent false positives, high-N degradation, exact-law agreement, and strong repair.",
        status(learned_strength_ok, bool(learned_rows and learned_train)),
        json.dumps(learned_strength, sort_keys=True),
    )

    visual_rows = csv_rows("visual_jepa_aggregate.csv")
    visual_train = csv_rows("visual_jepa_training.csv")
    visual_checklist = visual.get("jepa_validity_checklist") or {}
    visual_1 = row(visual_rows, "visual_jepa_latent", 1)
    visual_64 = row(visual_rows, "visual_jepa_latent", 64)
    visual_cal_64 = row(visual_rows, "calibrated_visual_jepa", 64)
    visual_tail_cal_64 = row(visual_rows, "tail_calibrated_visual_jepa", 64)
    visual_safe_64 = row(visual_rows, "safe_tail_calibrated_visual_jepa", 64)
    visual_value_64 = row(visual_rows, "value_shaped_latent", 64)
    visual_loss_ratios = []
    for seed in sorted({item.get("seed") for item in visual_train}):
        seed_rows = [item for item in visual_train if item.get("seed") == seed]
        if seed_rows:
            visual_loss_ratios.append(f(seed_rows[0], "final_val_loss") / max(f(seed_rows[0], "initial_val_loss"), 1e-12))
    visual_strength = {
        "visual_observations": visual_checklist.get("visual_observations") is True,
        "max_val_loss_ratio": max(visual_loss_ratios) if visual_loss_ratios else float("nan"),
        "loss_decreased_seed_count": visual.get("loss_decreased_seed_count"),
        "visual_score_gain": f(visual_64, "exact_selected_score_mean") - f(visual_1, "exact_selected_score_mean"),
        "visual_real_change": f(visual_64, "exact_selected_real_mean") - f(visual_1, "exact_selected_real_mean"),
        "visual_high_n_regret": f(visual_64, "high_n_regret_mean"),
        "visual_tail_rank": f(visual_64, "tail_rank_correlation_mean"),
        "calibrated_minus_visual_high_n": f(visual_cal_64, "exact_selected_real_mean") - f(visual_64, "exact_selected_real_mean"),
        "tail_calibrated_minus_visual_high_n": f(visual_tail_cal_64, "exact_selected_real_mean") - f(visual_64, "exact_selected_real_mean"),
        "safe_tail_calibrated_minus_visual_high_n": f(visual_safe_64, "exact_selected_real_mean") - f(visual_64, "exact_selected_real_mean"),
        "safe_tail_calibrated_minus_tail_high_n": f(visual_safe_64, "exact_selected_real_mean") - f(visual_tail_cal_64, "exact_selected_real_mean"),
        "safe_gap_closed": oracle_gap_scorecard.get("visual_jepa_safe_gap_closed"),
        "value_minus_visual_high_n": f(visual_value_64, "exact_selected_real_mean") - f(visual_64, "exact_selected_real_mean"),
        "calibrated_repair_seed_count": visual.get("calibrated_repair_seed_count"),
        "tail_calibrated_repair_seed_count": visual.get("tail_calibrated_repair_seed_count"),
    }
    visual_ok = (
        visual_strength["visual_observations"] is True
        and visual_checklist.get("learned_latent_encoder") is True
        and visual_checklist.get("learned_action_conditioned_predictor") is True
        and visual_checklist.get("predictive_target_embedding") is True
        and visual_checklist.get("raw_reconstruction_main_objective") is False
        and visual_strength["max_val_loss_ratio"] < 0.55
        and visual_strength["loss_decreased_seed_count"] == len(visual.get("seeds", []))
        and visual_strength["visual_score_gain"] > 1.5
        and visual_strength["visual_real_change"] < -0.45
        and visual_strength["visual_high_n_regret"] > 1.2
        and visual_strength["visual_tail_rank"] < -0.05
        and visual_strength["calibrated_minus_visual_high_n"] > 1.0
        and visual_strength["tail_calibrated_minus_visual_high_n"] > 1.0
        and visual_strength["safe_tail_calibrated_minus_visual_high_n"] > 1.0
        and visual_strength["safe_tail_calibrated_minus_tail_high_n"] > 0.0
        and float(visual_strength["safe_gap_closed"] or 0.0) >= 0.80
        and visual_strength["value_minus_visual_high_n"] > 1.5
        and visual_strength["calibrated_repair_seed_count"] == len(visual.get("seeds", []))
        and visual_strength["tail_calibrated_repair_seed_count"] == len(visual.get("seeds", []))
    )
    add(
        claims,
        "visual_jepa_style_toy",
        "Visual-observation JEPA-style toy reproduces latent tail hallucination and selected-tail repair.",
        status(visual_ok, bool(visual_rows and visual_train)),
        json.dumps(visual_strength, sort_keys=True),
    )

    nonlinear_visual_strength = {
        "artifact_present": nonlinear_visual_scorecard.get("artifact_present"),
        "nonlinear_visual_guard_passed": nonlinear_visual_scorecard.get("nonlinear_visual_guard_passed"),
        "num_rows": nonlinear_visual_scorecard.get("num_rows"),
        "summary_present": bool(visual_nonlinear),
        "nonlinear_encoder": (visual_nonlinear.get("jepa_validity_checklist") or {}).get("nonlinear_encoder"),
        "no_raw_reconstruction_objective": visual_nonlinear.get("no_raw_reconstruction_objective"),
        "table": nonlinear_visual_scorecard.get("table"),
        "figure": nonlinear_visual_scorecard.get("figure"),
    }
    add(
        claims,
        "nonlinear_visual_jepa_style_toy",
        "A nonlinear visual JEPA-style toy artifact with a one-hidden-layer learned encoder reproduces score-up/utility-down failure and selected-tail repair.",
        status(nonlinear_visual_scorecard.get("nonlinear_visual_guard_passed") is True, bool(nonlinear_visual_scorecard)),
        json.dumps(nonlinear_visual_strength, sort_keys=True),
    )

    safe_repair_strength = {
        "fix_num_families": fix_effectiveness_scorecard.get("num_families"),
        "fix_num_safe_improves_raw": fix_effectiveness_scorecard.get("num_safe_improves_raw"),
        "fix_num_safe_gate_improvements": fix_effectiveness_scorecard.get("num_safe_gate_improvements"),
        "learned_jepa_safe_gap_closed": oracle_gap_scorecard.get("learned_jepa_safe_gap_closed"),
        "visual_jepa_safe_gap_closed": oracle_gap_scorecard.get("visual_jepa_safe_gap_closed"),
        "learned_jepa_conservative_safe_gap_closed_lower": oracle_gap_scorecard.get("learned_jepa_conservative_safe_gap_closed_lower"),
        "visual_jepa_conservative_safe_gap_closed_lower": oracle_gap_scorecard.get("visual_jepa_conservative_safe_gap_closed_lower"),
        "num_core_bottom_quartile_reduction_50": oracle_gap_scorecard.get("num_core_bottom_quartile_reduction_50"),
        "learned_visual_positive_conservative_lower": oracle_gap_scorecard.get("learned_visual_positive_conservative_lower"),
        "learned_jepa_safe_beats_tail": repair_ablation_scorecard.get("learned_jepa_safe_beats_tail"),
        "visual_jepa_safe_beats_tail": repair_ablation_scorecard.get("visual_jepa_safe_beats_tail"),
        "learned_jepa_safe_repair_lower": claim_margin_scorecard.get("learned_jepa_safe_repair_lower"),
        "visual_jepa_safe_repair_lower": claim_margin_scorecard.get("visual_jepa_safe_repair_lower"),
    }
    safe_repair_ok = (
        int(safe_repair_strength["fix_num_families"] or 0) >= 5
        and int(safe_repair_strength["fix_num_safe_improves_raw"] or 0) >= 5
        and float(safe_repair_strength["learned_jepa_safe_gap_closed"] or 0.0) >= 0.90
        and float(safe_repair_strength["visual_jepa_safe_gap_closed"] or 0.0) >= 0.80
        and int(safe_repair_strength["num_core_bottom_quartile_reduction_50"] or 0) >= 3
        and safe_repair_strength["learned_visual_positive_conservative_lower"] is True
        and safe_repair_strength["learned_jepa_safe_beats_tail"] is True
        and safe_repair_strength["visual_jepa_safe_beats_tail"] is True
        and float(safe_repair_strength["learned_jepa_safe_repair_lower"] or 0.0) > 0.0
        and float(safe_repair_strength["visual_jepa_safe_repair_lower"] or 0.0) > 0.0
    )
    add(
        claims,
        "safe_tail_repair",
        "Risk-sensitive selected-tail calibration nearly closes the learned/visual oracle gap and reduces selected-tail false positives in controlled toy settings.",
        status(safe_repair_ok, bool(fix_effectiveness_scorecard or oracle_gap_scorecard or repair_ablation_scorecard)),
        json.dumps(safe_repair_strength, sort_keys=True),
    )

    safe_realism_strength = {
        "learned_visual_no_value_improves_raw": safe_realism_scorecard.get("learned_visual_no_value_improves_raw"),
        "learned_visual_positive_no_value_lower": safe_realism_scorecard.get("learned_visual_positive_no_value_lower"),
        "safe_realism_guard_passed": safe_realism_scorecard.get("safe_realism_guard_passed"),
        "num_families": safe_realism_scorecard.get("num_families"),
        "table": safe_realism_scorecard.get("table"),
        "figure": safe_realism_scorecard.get("figure"),
    }
    safe_realism_ok = (
        safe_realism_scorecard.get("learned_visual_no_value_improves_raw") is True
        and safe_realism_scorecard.get("learned_visual_positive_no_value_lower") is True
        and safe_realism_scorecard.get("safe_realism_guard_passed") is True
    )
    add(
        claims,
        "safe_tail_repair",
        "The no-value safe scorer improves raw high-N utility in learned and visual artifacts without using eval utilities or the value-shaped feature channel.",
        status(safe_realism_ok, bool(safe_realism_scorecard)),
        json.dumps(safe_realism_strength, sort_keys=True),
    )

    pilot_robustness_strength = {
        "learned_budget_states": pilot_robustness_scorecard.get("learned_budget_states"),
        "visual_budget_states": pilot_robustness_scorecard.get("visual_budget_states"),
        "learned_canonical_budgets_present": pilot_robustness_scorecard.get("learned_canonical_budgets_present"),
        "visual_budget_rows_present": pilot_robustness_scorecard.get("visual_budget_rows_present"),
        "pilot_robustness_guard_passed": pilot_robustness_scorecard.get("pilot_robustness_guard_passed"),
        "table": pilot_robustness_scorecard.get("table"),
        "figure": pilot_robustness_scorecard.get("figure"),
    }
    add(
        claims,
        "pilot_budget_robustness",
        "Learned and visual JEPA-style pilot-budget artifacts cover ordinary, tail-aware, no-value safe, and value-channel safe repairs, including the canonical learned budget grid.",
        status(pilot_robustness_scorecard.get("pilot_robustness_guard_passed") is True, bool(pilot_robustness_scorecard)),
        json.dumps(pilot_robustness_strength, sort_keys=True),
    )

    multi_rows = csv_rows("multimodal_latent_aggregate.csv")
    collapsed_1 = row(multi_rows, "collapsed_optimistic_latent", 1)
    collapsed_8 = row(multi_rows, "collapsed_optimistic_latent", 8)
    collapsed_64 = row(multi_rows, "collapsed_optimistic_latent", 64)
    preserving_64 = row(multi_rows, "mode_preserving_latent", 64)
    multi_strength = {
        "collapsed_score_gain": f(collapsed_64, "exact_selected_score_mean") - f(collapsed_1, "exact_selected_score_mean"),
        "collapsed_high_n_drop_from_peak": f(collapsed_8, "exact_selected_real_mean") - f(collapsed_64, "exact_selected_real_mean"),
        "mode_preserving_gap_high_n": f(preserving_64, "exact_selected_real_mean") - f(collapsed_64, "exact_selected_real_mean"),
        "collapsed_tail_rank": f(collapsed_64, "tail_rank_correlation_mean"),
        "all_seed_risk_records": all(item.get("risk_detected") is True for item in multimodal.get("risk_records", [])),
    }
    multi_strength_ok = (
        multi_strength["collapsed_score_gain"] > 2.0
        and multi_strength["collapsed_high_n_drop_from_peak"] > 0.03
        and multi_strength["mode_preserving_gap_high_n"] > 0.40
        and multi_strength["collapsed_tail_rank"] < -0.15
        and multi_strength["all_seed_risk_records"] is True
    )
    add(
        claims,
        "multimodal_latent_futures",
        "Multimodal latent futures expose high-N risk from collapsed or optimistic latent modes.",
        status(bool(multimodal.get("collapsed_optimistic_high_n_risk_detected")) and multi_strength_ok, bool(multimodal)),
        json.dumps(multi_strength, sort_keys=True),
    )

    observability_strength = {
        "hidden_blind_score_gain": observability.get("hidden_blind_score_gain"),
        "hidden_blind_real_change": observability.get("hidden_blind_real_change"),
        "hidden_blind_high_n_regret": observability.get("hidden_blind_high_n_regret"),
        "mode_aware_minus_hidden_blind_real": observability.get("mode_aware_minus_hidden_blind_real"),
        "mode_aware_high_n_regret": observability.get("mode_aware_high_n_regret"),
        "tail_gap_improvement": observability.get("tail_gap_improvement"),
        "regret_reduction": observability.get("regret_reduction"),
        "supports_observability_mechanism": observability.get("supports_observability_mechanism"),
    }
    observability_ok = (
        observability.get("supports_observability_mechanism") is True
        and observability_strength["hidden_blind_score_gain"] > 1.0
        and observability_strength["hidden_blind_real_change"] < -0.20
        and observability_strength["hidden_blind_high_n_regret"] > 1.0
        and observability_strength["mode_aware_minus_hidden_blind_real"] > 1.0
        and observability_strength["mode_aware_high_n_regret"] < 0.10
        and observability_strength["tail_gap_improvement"] > 1.0
        and observability_strength["regret_reduction"] > 1.0
    )
    add(
        claims,
        "controlled_observability_ablation",
        "Controlled hidden-mode observability ablation shows latent-tail failure weakens when the score can use task-relevant mode information.",
        status(observability_ok, bool(observability)),
        json.dumps(observability_strength, sort_keys=True),
    )

    comparison_rows = csv_rows("representation_comparison_aggregate.csv")
    random_64 = row(comparison_rows, "random", 64)
    oracle_64 = row(comparison_rows, "oracle_real_utility", 64)
    jepa_64 = row(comparison_rows, "jepa_latent_distance", 64)
    comp_value_64 = row(comparison_rows, "value_shaped_latent", 64)
    comp_cal_64 = row(comparison_rows, "calibrated_latent", 64)
    comparison_strength = {
        "oracle_minus_random_high_n": f(oracle_64, "exact_selected_real_mean") - f(random_64, "exact_selected_real_mean"),
        "value_minus_jepa_high_n": f(comp_value_64, "exact_selected_real_mean") - f(jepa_64, "exact_selected_real_mean"),
        "calibrated_minus_random_high_n": f(comp_cal_64, "exact_selected_real_mean") - f(random_64, "exact_selected_real_mean"),
        "jepa_high_n_regret": f(jepa_64, "high_n_regret_mean"),
        "value_high_n_regret": f(comp_value_64, "high_n_regret_mean"),
    }
    comparison_strength_ok = (
        comparison_strength["oracle_minus_random_high_n"] > 0.75
        and comparison_strength["value_minus_jepa_high_n"] > 0.30
        and comparison_strength["calibrated_minus_random_high_n"] > 0.50
        and comparison_strength["jepa_high_n_regret"] > 0.30
        and comparison_strength["value_high_n_regret"] < 0.02
        and comparison.get("baseline_name") == "state_space_planner_baseline"
    )
    add(
        claims,
        "repair_and_calibration",
        "Representation-space comparison separates random, oracle, baseline, latent, calibrated, and value-shaped scorers.",
        status(comparison_strength_ok, bool(comparison_rows)),
        json.dumps(comparison_strength, sort_keys=True),
    )

    repair_rows = repair.get("rows") or []
    repair_ok = (
        bool(repair_rows)
        and repair.get("num_gate_repairs_safe_scorer", 0) >= 2
        and repair.get("num_gate_repairs_value_shaped", 0) >= 2
        and all(row.get("value_minus_raw", 0.0) > 0.25 for row in repair_rows)
    )
    add(
        claims,
        "repair_and_calibration",
        "Repair/deployment summary shows raw high-N risk gates can be improved by safe or value-shaped scoring.",
        status(repair_ok, bool(repair)),
        (
            f"num_gate_repairs_safe_scorer={repair.get('num_gate_repairs_safe_scorer')}; "
            f"num_gate_repairs_value_shaped={repair.get('num_gate_repairs_value_shaped')}; table={repair.get('table')}"
        ),
    )

    scorecard_ok = (
        scorecard.get("num_families", 0) >= 5
        and scorecard.get("num_score_up_utility_down", 0) >= 3
        and scorecard.get("num_large_high_n_regret", 0) >= 5
        and scorecard.get("num_weak_or_negative_tail_rank", 0) >= 5
        and scorecard.get("num_calibrated_repairs_tail", 0) >= 4
        and scorecard.get("num_value_repairs_tail", 0) >= 5
    )
    scorecard_evidence = {
        "num_families": scorecard.get("num_families"),
        "num_score_up_utility_down": scorecard.get("num_score_up_utility_down"),
        "num_large_high_n_regret": scorecard.get("num_large_high_n_regret"),
        "num_weak_or_negative_tail_rank": scorecard.get("num_weak_or_negative_tail_rank"),
        "num_calibrated_repairs_tail": scorecard.get("num_calibrated_repairs_tail"),
        "num_value_repairs_tail": scorecard.get("num_value_repairs_tail"),
        "table": scorecard.get("table"),
        "figure": scorecard.get("figure"),
    }
    add(
        claims,
        "paper_scorecard",
        "Cross-family scorecard summarizes core latent-tail failure and repair effect sizes.",
        status(scorecard_ok, bool(scorecard)),
        json.dumps(scorecard_evidence, sort_keys=True),
    )

    exact_law_scorecard_ok = (
        exact_law_scorecard.get("num_families", 0) >= 5
        and exact_law_scorecard.get("total_rows", 0) >= 200
        and exact_law_scorecard.get("max_exact_vs_mc_real_mae", 1.0) < 0.03
        and exact_law_scorecard.get("max_exact_vs_mc_score_mae", 1.0) < 0.03
        and exact_law_scorecard.get("num_real_mae_below_0_03", 0) >= 5
        and exact_law_scorecard.get("num_score_mae_below_0_03", 0) >= 5
    )
    exact_law_scorecard_evidence = {
        "num_families": exact_law_scorecard.get("num_families"),
        "total_rows": exact_law_scorecard.get("total_rows"),
        "max_exact_vs_mc_real_mae": exact_law_scorecard.get("max_exact_vs_mc_real_mae"),
        "max_exact_vs_mc_score_mae": exact_law_scorecard.get("max_exact_vs_mc_score_mae"),
        "table": exact_law_scorecard.get("table"),
        "figure": exact_law_scorecard.get("figure"),
    }
    add(
        claims,
        "exact_law_validation",
        "Exact finite-pool top-score curves agree with Monte Carlo checks across experiment families.",
        status(exact_law_scorecard_ok, bool(exact_law_scorecard)),
        json.dumps(exact_law_scorecard_evidence, sort_keys=True),
    )

    benchmark_strength = {
        "dependency_available": gymnasium_benchmark_scorecard.get("dependency_available"),
        "classic_control_only": gymnasium_benchmark_scorecard.get("classic_control_only"),
        "benchmark_guard_passed": gymnasium_benchmark_scorecard.get("benchmark_guard_passed"),
        "num_envs": gymnasium_benchmark_scorecard.get("num_envs"),
        "num_envs_passing_guard": gymnasium_benchmark_scorecard.get("num_envs_passing_guard"),
        "claim_boundary": gymnasium_benchmark_scorecard.get("claim_boundary"),
        "table": gymnasium_benchmark_scorecard.get("table"),
        "figure": gymnasium_benchmark_scorecard.get("figure"),
    }
    benchmark_ok = (
        gymnasium_benchmark_scorecard.get("dependency_available") is True
        and gymnasium_benchmark_scorecard.get("classic_control_only") is True
        and gymnasium_benchmark_scorecard.get("benchmark_guard_passed") is True
        and int(gymnasium_benchmark_scorecard.get("num_envs_passing_guard", 0)) >= 2
    )
    add(
        claims,
        "external_classic_control_benchmark",
        "Guarded Gymnasium classic-control benchmarks show high-N lossy-proxy risk and selected-tail repair under actual environment rollout returns.",
        status(benchmark_ok, bool(gymnasium_benchmark_scorecard)),
        json.dumps(benchmark_strength, sort_keys=True),
    )

    interval_scorecard_ok = (
        interval_scorecard.get("num_families", 0) >= 5
        and interval_scorecard.get("num_interval_score_up_utility_down", 0) >= 3
        and interval_scorecard.get("num_interval_large_regret", 0) >= 5
        and interval_scorecard.get("num_interval_weak_tail_rank", 0) >= 5
        and interval_scorecard.get("num_interval_calibrated_repair", 0) >= 4
        and interval_scorecard.get("num_interval_value_repair", 0) >= 5
    )
    interval_scorecard_evidence = {
        "num_families": interval_scorecard.get("num_families"),
        "num_interval_score_up_utility_down": interval_scorecard.get("num_interval_score_up_utility_down"),
        "num_interval_large_regret": interval_scorecard.get("num_interval_large_regret"),
        "num_interval_weak_tail_rank": interval_scorecard.get("num_interval_weak_tail_rank"),
        "num_interval_calibrated_repair": interval_scorecard.get("num_interval_calibrated_repair"),
        "num_interval_value_repair": interval_scorecard.get("num_interval_value_repair"),
        "table": interval_scorecard.get("table"),
        "figure": interval_scorecard.get("figure"),
    }
    add(
        claims,
        "interval_robustness",
        "Core failure and repair directions survive conservative confidence-interval checks.",
        status(interval_scorecard_ok, bool(interval_scorecard)),
        json.dumps(interval_scorecard_evidence, sort_keys=True),
    )

    deployment_scorecard_ok = (
        deployment_scorecard.get("num_families", 0) >= 5
        and deployment_scorecard.get("num_raw_block_or_collect", 0) >= 5
        and deployment_scorecard.get("num_value_allow_or_stop", 0) >= 5
        and deployment_scorecard.get("num_value_gate_improvements", 0) >= 5
        and deployment_scorecard.get("num_calibrated_gate_improvements", 0) >= 4
        and deployment_scorecard.get("mean_value_minus_raw_high_n_real", 0.0) > 0.5
    )
    deployment_scorecard_evidence = {
        "num_families": deployment_scorecard.get("num_families"),
        "num_raw_block_or_collect": deployment_scorecard.get("num_raw_block_or_collect"),
        "num_value_allow_or_stop": deployment_scorecard.get("num_value_allow_or_stop"),
        "num_calibrated_gate_improvements": deployment_scorecard.get("num_calibrated_gate_improvements"),
        "num_value_gate_improvements": deployment_scorecard.get("num_value_gate_improvements"),
        "mean_value_minus_raw_high_n_real": deployment_scorecard.get("mean_value_minus_raw_high_n_real"),
        "table": deployment_scorecard.get("family_table"),
        "figure": deployment_scorecard.get("figure"),
    }
    add(
        claims,
        "deployment_gates",
        "Deployment-gate scorecard flags raw high-N latent planners and shows repair-induced gate improvements.",
        status(deployment_scorecard_ok, bool(deployment_scorecard)),
        json.dumps(deployment_scorecard_evidence, sort_keys=True),
    )

    tail_fp_scorecard_ok = (
        tail_fp_scorecard.get("num_families", 0) >= 6
        and tail_fp_scorecard.get("num_raw_bottom_quartile_enriched", 0) >= 4
        and tail_fp_scorecard.get("num_raw_tail_quantile_below_half", 0) >= 4
        and tail_fp_scorecard.get("num_calibrated_or_mode_reduces_bottom_quartile", 0) >= 4
        and tail_fp_scorecard.get("num_value_or_mode_reduces_bottom_quartile", 0) >= 4
    )
    tail_fp_scorecard_evidence = {
        "num_families": tail_fp_scorecard.get("num_families"),
        "num_raw_bottom_quartile_enriched": tail_fp_scorecard.get("num_raw_bottom_quartile_enriched"),
        "num_raw_tail_quantile_below_half": tail_fp_scorecard.get("num_raw_tail_quantile_below_half"),
        "num_calibrated_or_mode_reduces_bottom_quartile": tail_fp_scorecard.get("num_calibrated_or_mode_reduces_bottom_quartile"),
        "num_value_or_mode_reduces_bottom_quartile": tail_fp_scorecard.get("num_value_or_mode_reduces_bottom_quartile"),
        "table": tail_fp_scorecard.get("table"),
        "figure": tail_fp_scorecard.get("figure"),
    }
    add(
        claims,
        "tail_false_positive_scorecard",
        "Selected-tail false-positive scorecard shows high latent-score tails contain bottom-quartile real-utility candidates in the strongest failure families and repairs reduce that tail mass.",
        status(tail_fp_scorecard_ok, bool(tail_fp_scorecard)),
        json.dumps(tail_fp_scorecard_evidence, sort_keys=True),
    )

    rank_preservation_scorecard_ok = (
        rank_preservation_scorecard.get("num_families", 0) >= 6
        and rank_preservation_scorecard.get("num_raw_rank_preservation_violations", 0) >= 5
        and rank_preservation_scorecard.get("num_raw_tail_quality_bad", 0) >= 3
        and rank_preservation_scorecard.get("num_calibrated_or_mode_tail_repairs", 0) >= 5
        and rank_preservation_scorecard.get("num_value_or_mode_tail_repairs", 0) >= 5
        and rank_preservation_scorecard.get("num_value_or_mode_tail_safe", 0) >= 5
    )
    rank_preservation_scorecard_evidence = {
        "num_families": rank_preservation_scorecard.get("num_families"),
        "num_raw_rank_preservation_violations": rank_preservation_scorecard.get("num_raw_rank_preservation_violations"),
        "num_raw_tail_quality_bad": rank_preservation_scorecard.get("num_raw_tail_quality_bad"),
        "num_calibrated_or_mode_tail_repairs": rank_preservation_scorecard.get("num_calibrated_or_mode_tail_repairs"),
        "num_value_or_mode_tail_repairs": rank_preservation_scorecard.get("num_value_or_mode_tail_repairs"),
        "num_value_or_mode_tail_safe": rank_preservation_scorecard.get("num_value_or_mode_tail_safe"),
        "table": rank_preservation_scorecard.get("table"),
        "figure": rank_preservation_scorecard.get("figure"),
    }
    add(
        claims,
        "rank_preservation_scorecard",
        "Rank-preservation scorecard shows raw high-N latent planners violate selected-tail rank/quality diagnostics and repaired scorers reduce selected-tail risk in the toy artifacts.",
        status(rank_preservation_scorecard_ok, bool(rank_preservation_scorecard)),
        json.dumps(rank_preservation_scorecard_evidence, sort_keys=True),
    )

    inference_scaling_scorecard_ok = (
        inference_scaling_scorecard.get("num_families", 0) >= 6
        and inference_scaling_scorecard.get("num_raw_positive_score_gain", 0) >= 6
        and inference_scaling_scorecard.get("num_raw_score_improves_all_steps", 0) >= 6
        and inference_scaling_scorecard.get("num_raw_score_up_utility_down", 0) >= 4
        and inference_scaling_scorecard.get("num_raw_any_negative_real_marginal", 0) >= 6
        and inference_scaling_scorecard.get("num_raw_stop_before_high_n", 0) >= 6
        and inference_scaling_scorecard.get("num_value_or_mode_high_n_repairs", 0) >= 6
    )
    inference_scaling_scorecard_evidence = {
        "num_families": inference_scaling_scorecard.get("num_families"),
        "num_raw_positive_score_gain": inference_scaling_scorecard.get("num_raw_positive_score_gain"),
        "num_raw_score_improves_all_steps": inference_scaling_scorecard.get("num_raw_score_improves_all_steps"),
        "num_raw_score_up_utility_down": inference_scaling_scorecard.get("num_raw_score_up_utility_down"),
        "num_raw_any_negative_real_marginal": inference_scaling_scorecard.get("num_raw_any_negative_real_marginal"),
        "num_raw_stop_before_high_n": inference_scaling_scorecard.get("num_raw_stop_before_high_n"),
        "num_value_or_mode_high_n_repairs": inference_scaling_scorecard.get("num_value_or_mode_high_n_repairs"),
        "table": inference_scaling_scorecard.get("table"),
        "figure": inference_scaling_scorecard.get("figure"),
    }
    add(
        claims,
        "inference_scaling_scorecard",
        "Inference-scaling scorecard shows raw latent scores keep improving with more candidates after real-utility marginal value becomes negative or stop rules trigger in the toy artifacts.",
        status(inference_scaling_scorecard_ok, bool(inference_scaling_scorecard)),
        json.dumps(inference_scaling_scorecard_evidence, sort_keys=True),
    )

    overselection_scorecard_ok = (
        overselection_scorecard.get("num_families", 0) >= 6
        and overselection_scorecard.get("num_raw_real_peak_before_high_n", 0) >= 5
        and overselection_scorecard.get("num_raw_overselection_loss_gt_0_03", 0) >= 5
        and overselection_scorecard.get("num_raw_severe_overselection_loss", 0) >= 4
        and overselection_scorecard.get("num_raw_score_keeps_improving_after_peak", 0) >= 5
        and overselection_scorecard.get("num_raw_stop_before_high_n", 0) >= 6
        and overselection_scorecard.get("num_value_or_mode_high_n_repairs", 0) >= 6
    )
    overselection_scorecard_evidence = {
        "num_families": overselection_scorecard.get("num_families"),
        "num_raw_real_peak_before_high_n": overselection_scorecard.get("num_raw_real_peak_before_high_n"),
        "num_raw_overselection_loss_gt_0_03": overselection_scorecard.get("num_raw_overselection_loss_gt_0_03"),
        "num_raw_severe_overselection_loss": overselection_scorecard.get("num_raw_severe_overselection_loss"),
        "num_raw_score_keeps_improving_after_peak": overselection_scorecard.get("num_raw_score_keeps_improving_after_peak"),
        "num_raw_stop_before_high_n": overselection_scorecard.get("num_raw_stop_before_high_n"),
        "num_value_or_mode_high_n_repairs": overselection_scorecard.get("num_value_or_mode_high_n_repairs"),
        "table": overselection_scorecard.get("table"),
        "figure": overselection_scorecard.get("figure"),
    }
    add(
        claims,
        "overselection_scorecard",
        "Over-selection scorecard shows real utility often peaks before high N while latent score continues improving, exposing a concrete stopping target in the toy artifacts.",
        status(overselection_scorecard_ok, bool(overselection_scorecard)),
        json.dumps(overselection_scorecard_evidence, sort_keys=True),
    )

    central_claim_scorecard_ok = (
        central_claim_scorecard.get("central_claim_supported") is True
        and central_claim_scorecard.get("num_components", 0) >= 9
        and central_claim_scorecard.get("num_supported", 0) >= 9
        and central_claim_scorecard.get("num_unsupported", 1) == 0
        and central_claim_scorecard.get("learned_raw_score_gain", 0.0) > 1.0
        and central_claim_scorecard.get("learned_raw_real_change", 1.0) < -0.25
        and central_claim_scorecard.get("learned_safe_tail_calibrated_repair", 0.0) > 1.0
        and central_claim_scorecard.get("learned_value_repair", 0.0) > 1.0
    )
    central_claim_scorecard_evidence = {
        "central_claim_supported": central_claim_scorecard.get("central_claim_supported"),
        "num_components": central_claim_scorecard.get("num_components"),
        "num_supported": central_claim_scorecard.get("num_supported"),
        "num_unsupported": central_claim_scorecard.get("num_unsupported"),
        "learned_raw_score_gain": central_claim_scorecard.get("learned_raw_score_gain"),
        "learned_raw_real_change": central_claim_scorecard.get("learned_raw_real_change"),
        "learned_tail_rank_correlation": central_claim_scorecard.get("learned_tail_rank_correlation"),
        "learned_high_n_regret": central_claim_scorecard.get("learned_high_n_regret"),
        "learned_calibrated_repair": central_claim_scorecard.get("learned_calibrated_repair"),
        "learned_safe_tail_calibrated_repair": central_claim_scorecard.get("learned_safe_tail_calibrated_repair"),
        "learned_value_repair": central_claim_scorecard.get("learned_value_repair"),
        "table": central_claim_scorecard.get("table"),
        "figure": central_claim_scorecard.get("figure"),
    }
    add(
        claims,
        "central_claim_scorecard",
        "Central claim scorecard ties the one-sentence paper claim to learned JEPA failure, selected-tail distortion, exact-law checks, and repair evidence.",
        status(central_claim_scorecard_ok, bool(central_claim_scorecard)),
        json.dumps(central_claim_scorecard_evidence, sort_keys=True),
    )

    claim_margin_scorecard_ok = (
        claim_margin_scorecard.get("num_families", 0) >= 6
        and claim_margin_scorecard.get("learned_jepa_robust_hallucination_margin") is True
        and claim_margin_scorecard.get("visual_jepa_robust_hallucination_margin") is True
        and claim_margin_scorecard.get("num_robust_hallucination_margin", 0) >= 3
        and claim_margin_scorecard.get("num_robust_score_gain", 0) >= 6
        and claim_margin_scorecard.get("num_robust_value_or_mode_repair", 0) >= 6
        and claim_margin_scorecard.get("num_robust_calibrated_or_mode_repair", 0) >= 5
        and claim_margin_scorecard.get("learned_jepa_calibrated_repair_lower", 0.0) > 0.50
        and claim_margin_scorecard.get("learned_jepa_safe_repair_lower", 0.0) > 0.0
        and claim_margin_scorecard.get("visual_jepa_safe_repair_lower", 0.0) > 0.0
        and claim_margin_scorecard.get("learned_jepa_value_repair_lower", 0.0) > 1.0
    )
    claim_margin_scorecard_evidence = {
        "num_families": claim_margin_scorecard.get("num_families"),
        "num_robust_score_gain": claim_margin_scorecard.get("num_robust_score_gain"),
        "num_robust_real_drop": claim_margin_scorecard.get("num_robust_real_drop"),
        "num_robust_hallucination_margin": claim_margin_scorecard.get("num_robust_hallucination_margin"),
        "num_robust_calibrated_or_mode_repair": claim_margin_scorecard.get("num_robust_calibrated_or_mode_repair"),
        "num_robust_value_or_mode_repair": claim_margin_scorecard.get("num_robust_value_or_mode_repair"),
        "learned_jepa_robust_hallucination_margin": claim_margin_scorecard.get("learned_jepa_robust_hallucination_margin"),
        "visual_jepa_robust_hallucination_margin": claim_margin_scorecard.get("visual_jepa_robust_hallucination_margin"),
        "learned_jepa_calibrated_repair_lower": claim_margin_scorecard.get("learned_jepa_calibrated_repair_lower"),
        "learned_jepa_safe_repair_lower": claim_margin_scorecard.get("learned_jepa_safe_repair_lower"),
        "visual_jepa_safe_repair_lower": claim_margin_scorecard.get("visual_jepa_safe_repair_lower"),
        "learned_jepa_value_repair_lower": claim_margin_scorecard.get("learned_jepa_value_repair_lower"),
        "table": claim_margin_scorecard.get("table"),
        "figure": claim_margin_scorecard.get("figure"),
    }
    add(
        claims,
        "claim_margin_scorecard",
        "Conservative claim-margin scorecard gives interval lower bounds for learned JEPA failure and repair effects.",
        status(claim_margin_scorecard_ok, bool(claim_margin_scorecard)),
        json.dumps(claim_margin_scorecard_evidence, sort_keys=True),
    )

    if acceptance_criteria_scorecard:
        acceptance_criteria_ok = (
            acceptance_criteria_scorecard.get("overall_status") == "PASS"
            and acceptance_criteria_scorecard.get("num_fail", 1) == 0
            and acceptance_criteria_scorecard.get("num_criteria", 0) >= 15
        )
        acceptance_criteria_evidence = {
            "overall_status": acceptance_criteria_scorecard.get("overall_status"),
            "num_criteria": acceptance_criteria_scorecard.get("num_criteria"),
            "num_pass": acceptance_criteria_scorecard.get("num_pass"),
            "num_fail": acceptance_criteria_scorecard.get("num_fail"),
            "table": acceptance_criteria_scorecard.get("table"),
            "figure": acceptance_criteria_scorecard.get("figure"),
        }
        add(
            claims,
            "acceptance_criteria_scorecard",
            "Paper-strengthening acceptance-criteria scorecard directly verifies the plan gates against canonical artifacts.",
            status(acceptance_criteria_ok, bool(acceptance_criteria_scorecard)),
            json.dumps(acceptance_criteria_evidence, sort_keys=True),
        )

    artifact_integrity_ok = (
        artifact_integrity.get("overall_status") == "PASS"
        and artifact_integrity.get("num_fail", 1) == 0
        and artifact_integrity.get("num_checks", 0) >= 60
    )
    artifact_integrity_evidence = {
        "overall_status": artifact_integrity.get("overall_status"),
        "num_checks": artifact_integrity.get("num_checks"),
        "num_fail": artifact_integrity.get("num_fail"),
        "table": artifact_integrity.get("table"),
        "figure": artifact_integrity.get("figure"),
    }
    add(
        claims,
        "artifact_integrity",
        "Generated artifact-integrity report checks file presence, schemas, central effect sizes, exact-law agreement, intervals, deployment gates, selected-tail diagnostics, rank preservation, inference scaling, over-selection, the central claim bundle, conservative claim margins, safe-scorer realism, pilot robustness, nonlinear visual JEPA validity, optional acceptance criteria, and optional classic-control benchmark artifacts.",
        status(artifact_integrity_ok, bool(artifact_integrity)),
        json.dumps(artifact_integrity_evidence, sort_keys=True),
    )

    forbidden_terms = [
        "We prove JEPA works",
        "We solve robot planning",
        "We validate on real robots",
        "universal JEPA training recipe",
        "More candidates always help",
        "Calibration always fixes latent planning",
        "universal fix",
        "JEPA solved",
        "This is not toy evidence",
    ]
    forbidden_hits = forbidden_overclaim_hits(all_text, forbidden_terms)
    not_wam_checks = {
        "differentiation_doc_exists": bool(diff_doc),
        "jepa_checklist_exists": "jepa validity checklist" in claims_doc.lower(),
        "learned_encoder_and_predictor_exist": checklist_ok,
        "target_future_embedding_exists": checklist.get("predictive_target_embedding") is True,
        "latent_score_not_real_utility_only": "latent score" in all_text.lower() and "oracle_real_utility" in read_text(RESULTS / "tables" / "learned_jepa_curves.csv"),
        "latent_scorer_comparison_artifact_exists": bool(comparison_rows),
        "tail_rank_artifact_exists": "tail_rank_correlation" in read_text(RESULTS / "tables" / "latent_distortion_curves.csv"),
        "learned_jepa_artifact_exists": bool(learned),
        "visual_jepa_artifact_exists": bool(visual),
        "visual_nonlinear_jepa_artifact_exists": nonlinear_visual_scorecard.get("nonlinear_visual_guard_passed") is True,
        "observability_ablation_exists": observability.get("supports_observability_mechanism") is True,
        "repair_artifact_exists": bool(repair),
        "paper_scorecard_exists": bool(scorecard),
        "exact_law_scorecard_exists": bool(exact_law_scorecard),
        "interval_scorecard_exists": bool(interval_scorecard),
        "deployment_gate_scorecard_exists": bool(deployment_scorecard),
        "tail_false_positive_scorecard_exists": tail_fp_scorecard.get("num_families", 0) >= 6,
        "rank_preservation_scorecard_exists": rank_preservation_scorecard.get("num_families", 0) >= 6,
        "inference_scaling_scorecard_exists": inference_scaling_scorecard.get("num_families", 0) >= 6,
        "overselection_scorecard_exists": overselection_scorecard.get("num_families", 0) >= 6,
        "central_claim_scorecard_exists": central_claim_scorecard.get("central_claim_supported") is True,
        "claim_margin_scorecard_exists": claim_margin_scorecard.get("learned_jepa_robust_hallucination_margin") is True,
        "fix_effectiveness_scorecard_exists": fix_effectiveness_scorecard.get("num_families", 0) >= 5,
        "oracle_gap_closure_scorecard_exists": oracle_gap_scorecard.get("learned_jepa_safe_gap_closed", 0.0) >= 0.90,
        "repair_ablation_scorecard_exists": repair_ablation_scorecard.get("learned_jepa_safe_beats_tail") is True,
        "safe_realism_scorecard_exists": safe_realism_scorecard.get("safe_realism_guard_passed") is True,
        "pilot_robustness_scorecard_exists": pilot_robustness_scorecard.get("pilot_robustness_guard_passed") is True,
        "gymnasium_classic_control_scorecard_exists": gymnasium_benchmark_scorecard.get("benchmark_guard_passed") is True,
        "artifact_integrity_exists": artifact_integrity.get("overall_status") == "PASS",
        "forbidden_hits": forbidden_hits,
    }
    not_wam_ok = all(v is True for k, v in not_wam_checks.items() if k != "forbidden_hits") and not forbidden_hits
    add(
        claims,
        "not_wam_clone",
        "Repository centers latent encoders, learned JEPA-style prediction, rank distortion, repair, and explicit not-WAM-clone checks.",
        status(not_wam_ok, bool(diff_doc and (latent or learned))),
        json.dumps(not_wam_checks, sort_keys=True),
    )

    boundaries.extend(
        [
            {
                "category": "unsupported_future_benchmark_claims",
                "status": "UNSUPPORTED",
                "claim": "Fetch, Meta-World, robotics benchmark validation, or broad benchmark generalization.",
                "evidence": "Only guarded Gymnasium classic-control artifacts are audited; heavier robotics-style benchmark claims remain non-claims.",
            },
            {
                "category": "unsupported_future_robotics_claims",
                "status": "UNSUPPORTED",
                "claim": "Real-robot validation or solved robot planning.",
                "evidence": "README, limitations, final audit, and claim guards keep this as a non-claim.",
            },
            {
                "category": "forbidden_overclaim_checks",
                "status": "SUPPORTED" if not forbidden_hits else "UNSUPPORTED",
                "claim": "Forbidden overclaim phrases are absent from audited narrative surfaces.",
                "evidence": json.dumps({"forbidden_hits": forbidden_hits}, sort_keys=True),
            },
        ]
    )

    categories: dict[str, list[dict[str, Any]]] = {}
    for claim in claims:
        categories.setdefault(claim["category"], []).append(claim)
    for item in boundaries:
        categories.setdefault(item["category"], []).append(item)

    payload = {
        "claims": claims,
        "boundary_claims": boundaries,
        "claims_by_category": categories,
        "not_wam_clone": not_wam_checks,
        "num_supported": sum(c["status"] == "SUPPORTED" for c in claims),
        "num_partial": sum(c["status"] == "PARTIAL" for c in claims),
        "num_unsupported": sum(c["status"] == "UNSUPPORTED" for c in claims),
        "num_boundary_unsupported": sum(c["status"] == "UNSUPPORTED" for c in boundaries),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "claims_status.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = ["# Claims Status", "", "## Not WAM Clone"]
    for key, value in not_wam_checks.items():
        lines.append(f"- {key}: `{value}`")
    for category, items in categories.items():
        title = category.replace("_", " ").title()
        lines.extend(["", f"## {title}"])
        for item in items:
            cid = f"Claim {item['id']}" if "id" in item else "Boundary"
            lines.append(f"- {cid}: **{item['status']}** - {item['claim']} Evidence: {item['evidence']}")
    text = "\n".join(lines) + "\n"
    (RESULTS / "claims_status.md").write_text(text, encoding="utf-8")
    print(text)

    promotable_all_supported = all(claim["status"] == "SUPPORTED" for claim in claims)
    boundary_ok = not forbidden_hits
    if args.fail_on_error and (not not_wam_ok or not promotable_all_supported or not boundary_ok):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
