from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments._common import results_dir, write_csv, write_json


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _row(category: str, criterion: str, passed: bool, evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "category": category,
        "criterion": criterion,
        "status": "PASS" if passed else "FAIL",
        "evidence": json.dumps(evidence, sort_keys=True),
    }


def scorecard_rows(out: Path) -> list[dict[str, Any]]:
    claims = _load_json(out / "claims_status.json")
    integrity = _load_json(out / "artifact_integrity_summary.json")
    oracle_gap = _load_json(out / "oracle_gap_closure_scorecard_summary.json")
    safe_realism = _load_json(out / "safe_realism_scorecard_summary.json")
    nonlinear = _load_json(out / "nonlinear_visual_scorecard_summary.json")
    gym = _load_json(out / "gymnasium_benchmark_scorecard_summary.json")
    pilot = _load_json(out / "pilot_robustness_scorecard_summary.json")
    learned = _load_json(out / "learned_jepa_summary.json")
    visual = _load_json(out / "visual_jepa_summary.json")
    visual_nonlinear = _load_json(out / "visual_nonlinear_jepa_summary.json")
    readme = _read(ROOT / "README.md").lower()
    limitations = _read(ROOT / "paper" / "limitations.md").lower()
    final_audit = _read(ROOT / "docs" / "final_audit.md").lower()
    pyproject = _read(ROOT / "pyproject.toml").lower()

    rows: list[dict[str, Any]] = []
    rows.append(
        _row(
            "claim_gates",
            "strict claim audit has zero partial and zero unsupported promotable claims",
            claims.get("num_partial") == 0 and claims.get("num_unsupported") == 0 and claims.get("num_supported", 0) >= 27,
            {
                "num_supported": claims.get("num_supported"),
                "num_partial": claims.get("num_partial"),
                "num_unsupported": claims.get("num_unsupported"),
            },
        )
    )
    rows.append(
        _row(
            "claim_gates",
            "artifact integrity passes all canonical checks",
            integrity.get("overall_status") == "PASS" and integrity.get("num_fail") == 0 and integrity.get("num_checks", 0) >= 169,
            {
                "overall_status": integrity.get("overall_status"),
                "num_checks": integrity.get("num_checks"),
                "num_fail": integrity.get("num_fail"),
            },
        )
    )
    rows.append(
        _row(
            "safe_repair",
            "learned full safe scorer closes at least 90 percent of high-N oracle gap",
            float(oracle_gap.get("learned_jepa_safe_gap_closed", 0.0)) >= 0.90,
            {"learned_jepa_safe_gap_closed": oracle_gap.get("learned_jepa_safe_gap_closed"), "threshold": 0.90},
        )
    )
    rows.append(
        _row(
            "safe_repair",
            "visual full safe scorer closes at least 80 percent of high-N oracle gap",
            float(oracle_gap.get("visual_jepa_safe_gap_closed", 0.0)) >= 0.80,
            {"visual_jepa_safe_gap_closed": oracle_gap.get("visual_jepa_safe_gap_closed"), "threshold": 0.80},
        )
    )
    rows.append(
        _row(
            "safe_repair",
            "safe scorer reduces selected-tail bottom-quartile mass in at least three core failure families",
            int(oracle_gap.get("num_core_bottom_quartile_reduction_50", 0)) >= 3,
            {
                "num_core_bottom_quartile_reduction_50": oracle_gap.get("num_core_bottom_quartile_reduction_50"),
                "threshold": 3,
            },
        )
    )
    rows.append(
        _row(
            "safe_realism",
            "no-value safe scorer improves raw high-N utility in learned and visual artifacts",
            safe_realism.get("learned_visual_no_value_improves_raw") is True,
            {
                "learned_visual_no_value_improves_raw": safe_realism.get("learned_visual_no_value_improves_raw"),
                "num_families": safe_realism.get("num_families"),
            },
        )
    )
    rows.append(
        _row(
            "safe_realism",
            "no-value safe scorer has positive conservative lower-bound repair",
            safe_realism.get("learned_visual_positive_no_value_lower") is True,
            {
                "learned_visual_positive_no_value_lower": safe_realism.get("learned_visual_positive_no_value_lower"),
                "safe_realism_guard_passed": safe_realism.get("safe_realism_guard_passed"),
            },
        )
    )
    rows.append(
        _row(
            "nonlinear_visual",
            "nonlinear visual JEPA passes representation, loss, failure, and repair guard",
            nonlinear.get("nonlinear_visual_guard_passed") is True,
            {
                "nonlinear_visual_guard_passed": nonlinear.get("nonlinear_visual_guard_passed"),
                "artifact_present": nonlinear.get("artifact_present"),
                "num_rows": nonlinear.get("num_rows"),
            },
        )
    )
    rows.append(
        _row(
            "nonlinear_visual",
            "nonlinear visual summary records JEPA checklist with no raw reconstruction objective",
            (
                (visual_nonlinear.get("jepa_validity_checklist") or {}).get("nonlinear_encoder") is True
                and (visual_nonlinear.get("jepa_validity_checklist") or {}).get("raw_reconstruction_main_objective") is False
            ),
            visual_nonlinear.get("jepa_validity_checklist") or {},
        )
    )
    rows.append(
        _row(
            "benchmark",
            "Gymnasium classic-control benchmark guard passes in both audited environments",
            gym.get("benchmark_guard_passed") is True and int(gym.get("num_envs_passing_guard", 0)) >= 2,
            {
                "dependency_available": gym.get("dependency_available"),
                "benchmark_guard_passed": gym.get("benchmark_guard_passed"),
                "num_envs": gym.get("num_envs"),
                "num_envs_passing_guard": gym.get("num_envs_passing_guard"),
            },
        )
    )
    rows.append(
        _row(
            "benchmark",
            "benchmark optional dependency is guarded rather than core",
            'benchmark = ["gymnasium[classic-control]>=1.2"]' in pyproject and "gymnasium[classic-control]" not in pyproject.split("[project.optional-dependencies]")[0],
            {"optional_dependency_present": 'benchmark = ["gymnasium[classic-control]>=1.2"]' in pyproject},
        )
    )
    learned_budgets = set(int(item) for item in pilot.get("learned_budget_states") or [])
    visual_budgets = set(int(item) for item in pilot.get("visual_budget_states") or [])
    rows.append(
        _row(
            "pilot_robustness",
            "learned and visual pilot-budget grids cover ordinary, tail, no-value safe, and full safe repairs",
            pilot.get("pilot_robustness_guard_passed") is True
            and {1, 2, 4, 6, 8, 12}.issubset(learned_budgets)
            and {1, 2, 4, 6, 8, 12}.issubset(visual_budgets),
            {
                "pilot_robustness_guard_passed": pilot.get("pilot_robustness_guard_passed"),
                "learned_budget_states": pilot.get("learned_budget_states"),
                "visual_budget_states": pilot.get("visual_budget_states"),
            },
        )
    )
    rows.append(
        _row(
            "jepa_validity",
            "learned and visual JEPA artifacts use learned encoders, action-conditioned predictors, and target embeddings",
            all(
                (summary.get("jepa_validity_checklist") or {}).get(key) is True
                for summary in [learned, visual, visual_nonlinear]
                for key in ["learned_latent_encoder", "learned_action_conditioned_predictor", "predictive_target_embedding"]
            ),
            {
                "learned": learned.get("jepa_validity_checklist"),
                "visual": visual.get("jepa_validity_checklist"),
                "visual_nonlinear": visual_nonlinear.get("jepa_validity_checklist"),
            },
        )
    )
    boundary_text = "\n".join([readme, limitations, final_audit])
    rows.append(
        _row(
            "claim_boundaries",
            "paper docs state Gymnasium evidence is classic-control only and not robotics validation",
            "classic-control" in boundary_text
            and "robotics" in boundary_text
            and "real-robot" in boundary_text
            and ("non-claim" in boundary_text or "non-claims" in boundary_text),
            {
                "classic_control_mentions": boundary_text.count("classic-control"),
                "robotics_mentions": boundary_text.count("robotics"),
                "real_robot_mentions": boundary_text.count("real-robot"),
            },
        )
    )
    rows.append(
        _row(
            "claim_boundaries",
            "forbidden overclaim audit has no hits",
            ((claims.get("not_wam_clone") or {}).get("forbidden_hits") == []) or (
                (claims.get("claims_by_category") or {})
                .get("forbidden_overclaim_checks", [{}])[0]
                .get("status")
                == "SUPPORTED"
            ),
            {"forbidden_hits": (claims.get("not_wam_clone") or {}).get("forbidden_hits")},
        )
    )
    return rows


def write_markdown(path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    lines = [
        "# Acceptance Criteria Scorecard",
        "",
        "This generated scorecard audits the paper-strengthening acceptance criteria against current canonical artifacts.",
        "",
        "## Summary",
        "",
        f"- Overall status: `{summary['overall_status']}`",
        f"- Criteria passed: `{summary['num_pass']}`",
        f"- Criteria failed: `{summary['num_fail']}`",
        "",
        "## Criteria",
        "",
        "| Category | Criterion | Status | Evidence |",
        "|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {category} | {criterion} | {status} | {evidence} |".format(
                category=row["category"],
                criterion=row["criterion"],
                status=row["status"],
                evidence=str(row["evidence"]).replace("|", "/"),
            )
        )
    lines.append("")
    lines.append("Boundary: this scorecard proves the stated canonical artifact gates, not broad robotics or universal-repair claims.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_scorecard(path: Path, rows: list[dict[str, Any]]) -> None:
    categories = sorted({row["category"] for row in rows})
    passes = [sum(row["category"] == category and row["status"] == "PASS" for row in rows) for category in categories]
    fails = [sum(row["category"] == category and row["status"] == "FAIL" for row in rows) for category in categories]
    x = list(range(len(categories)))
    fig, ax = plt.subplots(figsize=(9.2, 3.8), constrained_layout=True)
    ax.bar(x, passes, label="pass", color="#1f7a4d")
    ax.bar(x, fails, bottom=passes, label="fail", color="#b23a48")
    ax.set_xticks(x, categories, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Acceptance criteria")
    ax.set_ylim(0, max(1, max(p + f for p, f in zip(passes, fails))) + 1)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle("Figure 34: paper-strengthening acceptance criteria")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    out = results_dir()
    rows = scorecard_rows(out)
    num_fail = sum(row["status"] == "FAIL" for row in rows)
    summary = {
        "table": str((out / "tables" / "acceptance_criteria_scorecard.csv").relative_to(out.parent)),
        "markdown": str((out / "acceptance_criteria_scorecard.md").relative_to(out.parent)),
        "figure": str((out / "figures" / "fig34_acceptance_criteria_scorecard.png").relative_to(out.parent)),
        "overall_status": "PASS" if num_fail == 0 else "FAIL",
        "num_criteria": len(rows),
        "num_pass": len(rows) - num_fail,
        "num_fail": num_fail,
        "failed_criteria": [row for row in rows if row["status"] == "FAIL"],
    }
    write_csv(out / "tables" / "acceptance_criteria_scorecard.csv", rows)
    write_json(out / "acceptance_criteria_scorecard_summary.json", summary)
    write_markdown(out / "acceptance_criteria_scorecard.md", rows, summary)
    plot_scorecard(out / "figures" / "fig34_acceptance_criteria_scorecard.png", rows)
    if num_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
