from __future__ import annotations

import gc
import runpy
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


COMMANDS: list[tuple[str, list[str]]] = [
    (
        "experiments/latent_distortion.py",
        ["--seeds", "1", "2", "3", "--states", "16", "--candidates", "96", "--mc-trials", "500"],
    ),
    (
        "experiments/multimodal_latent.py",
        ["--seeds", "1", "2", "3", "--states", "16", "--candidates", "96", "--mc-trials", "500"],
    ),
    (
        "experiments/observability_ablation.py",
        ["--seeds", "1", "2", "3", "--states", "16", "--candidates", "96", "--mc-trials", "500"],
    ),
    (
        "experiments/learned_jepa.py",
        [
            "--seeds",
            "1",
            "2",
            "3",
            "--train-states",
            "30",
            "--train-candidates",
            "80",
            "--val-states",
            "10",
            "--eval-states",
            "16",
            "--eval-candidates",
            "96",
            "--pilot-states",
            "12",
            "--pilot-candidates",
            "80",
            "--pilot-budget-states",
            "1",
            "2",
            "4",
            "6",
            "8",
            "12",
            "--epochs",
            "100",
            "--mc-trials",
            "500",
        ],
    ),
    (
        "experiments/visual_jepa.py",
        [
            "--seeds",
            "1",
            "2",
            "3",
            "--train-states",
            "24",
            "--train-candidates",
            "64",
            "--val-states",
            "8",
            "--eval-states",
            "14",
            "--eval-candidates",
            "80",
            "--pilot-states",
            "12",
            "--pilot-candidates",
            "64",
            "--pilot-budget-states",
            "1",
            "2",
            "4",
            "6",
            "8",
            "12",
            "--epochs",
            "80",
            "--mc-trials",
            "400",
        ],
    ),
    (
        "experiments/visual_nonlinear_jepa.py",
        [
            "--seeds",
            "1",
            "2",
            "3",
            "--train-states",
            "24",
            "--train-candidates",
            "64",
            "--val-states",
            "8",
            "--eval-states",
            "14",
            "--eval-candidates",
            "80",
            "--pilot-states",
            "6",
            "--pilot-candidates",
            "64",
            "--epochs",
            "80",
            "--mc-trials",
            "400",
        ],
    ),
    (
            "experiments/gymnasium_latent_benchmark.py",
        [
            "--seeds",
            "1",
            "--states",
            "8",
            "--candidates",
            "64",
            "--pilot-states",
            "4",
            "--pilot-candidates",
            "64",
            "--mc-trials",
            "120",
            "--require-gymnasium",
        ],
    ),
    (
        "experiments/representation_comparison.py",
        ["--seeds", "1", "2", "3", "--states", "8", "--candidates", "64", "--pilot-states", "4", "--pilot-candidates", "64", "--mc-trials", "120"],
    ),
    ("experiments/repair_deployment_summary.py", []),
    ("experiments/paper_scorecard.py", []),
    ("experiments/exact_law_scorecard.py", []),
    ("experiments/interval_scorecard.py", []),
    ("experiments/deployment_gate_scorecard.py", []),
    ("experiments/tail_false_positive_scorecard.py", []),
    ("experiments/rank_preservation_scorecard.py", []),
    ("experiments/inference_scaling_scorecard.py", []),
    ("experiments/overselection_scorecard.py", []),
    ("experiments/central_claim_scorecard.py", []),
    ("experiments/claim_margin_scorecard.py", []),
    ("experiments/fix_effectiveness_scorecard.py", []),
    ("experiments/oracle_gap_closure_scorecard.py", []),
    ("experiments/repair_ablation_scorecard.py", []),
    ("experiments/nonlinear_visual_scorecard.py", []),
    ("experiments/gymnasium_benchmark_scorecard.py", []),
    ("experiments/safe_realism_scorecard.py", []),
    ("experiments/pilot_robustness_scorecard.py", []),
    ("experiments/artifact_integrity.py", []),
    ("scripts/claim_audit.py", ["--fail-on-error"]),
    ("experiments/acceptance_criteria_scorecard.py", []),
    ("experiments/artifact_integrity.py", []),
    ("scripts/claim_audit.py", ["--fail-on-error"]),
]


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    src = ROOT / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    total_start = time.perf_counter()
    original_argv = sys.argv[:]
    try:
        for script, args in COMMANDS:
            start = time.perf_counter()
            path = ROOT / script
            sys.argv = [str(path), *args]
            print(f"[run_all] {script} {' '.join(args)}".rstrip(), flush=True)
            try:
                runpy.run_path(str(path), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (0, None):
                    raise
            gc.collect()
            elapsed = time.perf_counter() - start
            print(f"[run_all] done {script} in {elapsed:.2f}s", flush=True)
    finally:
        sys.argv = original_argv
    print(f"[run_all] profile complete in {time.perf_counter() - total_start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
