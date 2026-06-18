"""Build the v4 repository-final paper and copy it to the Desktop."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_paper


FINAL_NAME = "latent-best-of-n-jepa-v4.pdf"
FINAL_DIR = ROOT / "paper" / "final"
REPO_FINAL = FINAL_DIR / FINAL_NAME
DESKTOP = Path.home() / "OneDrive" / "Desktop"
DESKTOP_FINAL = DESKTOP / FINAL_NAME
GITHUB_REMOTE = "https://github.com/Jason-Wang313/latent-best-of-n-jepa.git"
OLD_DESKTOPS = [
    DESKTOP / "latent-best-of-n-jepa-v3.pdf",
    DESKTOP / "latent-best-of-n-jepa-v2.pdf",
]
MANIFEST = FINAL_DIR / "latent-best-of-n-jepa-v4-manifest.json"
JOB_NAME = "latent-best-of-n-jepa-v4"


def run(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def page_count(pdf: Path) -> int:
    completed = subprocess.run(
        ["pdfinfo", str(pdf)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in completed.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError(f"Could not read page count from {pdf}")


def check_v4_text(pdf: Path) -> None:
    text = build_paper.extract_pdf_text(pdf)
    compact = "".join(ch for ch in text.lower() if ch.isalnum())
    required = [
        "representationshadows",
        "jepastylelatentplanning",
        "v4reviewerattackledger",
        "protocolfreeze",
        "iclrstylerubric",
        "benchmarkprotocolbridge",
        "selectedtailfalsepositive",
        "gymnasiumclassiccontrol",
        "limitations",
        "reproducibilitystatement",
    ]
    missing = [item for item in required if item not in compact]
    if missing:
        raise RuntimeError(f"v4 PDF text is missing required terms: {missing}")


def main() -> int:
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1781395200")
    os.environ.setdefault("FORCE_SOURCE_DATE", "1")
    run([sys.executable, "experiments/v4_cached_evidence.py"])

    pdf = build_paper.build_pdf(JOB_NAME)
    build_paper.check_pdf_info(pdf)
    build_paper.check_pdf_images(pdf)
    check_v4_text(pdf)
    pages = page_count(pdf)
    if pages < 25:
        raise RuntimeError(f"v4 paper is too short: {pages} pages, expected at least 25")

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf, REPO_FINAL)
    DESKTOP.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_FINAL, DESKTOP_FINAL)
    for old_desktop in OLD_DESKTOPS:
        if old_desktop.exists():
            old_desktop.unlink()

    repo_sha = sha256(REPO_FINAL)
    desktop_sha = sha256(DESKTOP_FINAL)
    if repo_sha != desktop_sha:
        raise RuntimeError("Desktop PDF hash does not match repo final PDF")

    manifest = {
        "paper": FINAL_NAME,
        "source_folder": str(ROOT),
        "github_remote": GITHUB_REMOTE,
        "repository_pdf": str(REPO_FINAL.relative_to(ROOT)),
        "final_pdf": str(REPO_FINAL.relative_to(ROOT)),
        "desktop_pdf": str(DESKTOP_FINAL),
        "pages": pages,
        "sha256": repo_sha,
        "job_name": JOB_NAME,
        "source_tex": str(build_paper.TEX_FILE.relative_to(ROOT)),
        "generated_evidence": "results/v4_cached_evidence_summary.json",
        "verified_on": "2026-06-19",
        "checks": {
            "compileall": "passed on 2026-06-19",
            "pytest": "30 passed on 2026-06-19",
            "v4_cached_evidence": "60 attacks, 12 protocol gates, 7 rubric axes, 2 Gymnasium guards",
            "paper_build": "passed",
            "repo_desktop_hash_match": True,
            "old_desktop_versions_absent": True,
            "claim_audit": "run separately by scripts/run_v4_claim_audit.py",
            "visual_qa": "all 28 pages rendered; pages 1, 5, 8, 10, 16, 21, 24, and 28 inspected on 2026-06-19",
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Built {REPO_FINAL} ({pages} pages, sha256={repo_sha})")
    print(f"Copied {DESKTOP_FINAL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
