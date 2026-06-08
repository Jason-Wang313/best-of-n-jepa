from __future__ import annotations

import runpy
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


COMMANDS: list[tuple[str, list[str]]] = [
    (
        "experiments/latent_distortion.py",
        ["--seeds", "1", "--states", "8", "--candidates", "64", "--mc-trials", "120"],
    ),
    (
        "experiments/multimodal_latent.py",
        ["--seeds", "1", "--states", "8", "--candidates", "64", "--mc-trials", "120"],
    ),
    (
        "experiments/observability_ablation.py",
        ["--seeds", "1", "--states", "8", "--candidates", "64", "--mc-trials", "120"],
    ),
    (
        "experiments/learned_jepa.py",
        [
            "--seeds",
            "1",
            "--train-states",
            "16",
            "--train-candidates",
            "64",
            "--val-states",
            "6",
            "--eval-states",
            "8",
            "--eval-candidates",
            "64",
            "--pilot-states",
            "4",
            "--pilot-candidates",
            "64",
            "--pilot-budget-states",
            "4",
            "--epochs",
            "40",
            "--mc-trials",
            "120",
        ],
    ),
    (
        "experiments/visual_jepa.py",
        [
            "--seeds",
            "1",
            "--train-states",
            "14",
            "--train-candidates",
            "48",
            "--val-states",
            "5",
            "--eval-states",
            "8",
            "--eval-candidates",
            "64",
            "--pilot-states",
            "3",
            "--pilot-candidates",
            "48",
            "--epochs",
            "35",
            "--mc-trials",
            "120",
        ],
    ),
    (
        "experiments/representation_comparison.py",
        ["--seeds", "1", "--states", "8", "--candidates", "64", "--pilot-states", "4", "--pilot-candidates", "64", "--mc-trials", "120"],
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
    ("experiments/artifact_integrity.py", []),
    ("scripts/claim_audit.py", []),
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
            print(f"[smoke] {script} {' '.join(args)}".rstrip(), flush=True)
            try:
                runpy.run_path(str(path), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (0, None):
                    raise
            elapsed = time.perf_counter() - start
            print(f"[smoke] done {script} in {elapsed:.2f}s", flush=True)
    finally:
        sys.argv = original_argv
    print(f"[smoke] profile complete in {time.perf_counter() - total_start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
