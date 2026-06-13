from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_latent_distortion_tiny_run_is_byte_stable(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    cmd = [
        sys.executable,
        "experiments/latent_distortion.py",
        "--seeds",
        "9",
        "--states",
        "3",
        "--candidates",
        "18",
        "--mc-trials",
        "40",
    ]
    env["LATENT_JEPA_SHADOW_RESULTS_DIR"] = str(out1)
    subprocess.run(cmd, cwd=root, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    env["LATENT_JEPA_SHADOW_RESULTS_DIR"] = str(out2)
    subprocess.run(cmd, cwd=root, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    csv1 = (out1 / "tables" / "latent_distortion_curves.csv").read_bytes()
    csv2 = (out2 / "tables" / "latent_distortion_curves.csv").read_bytes()
    assert csv1 == csv2
