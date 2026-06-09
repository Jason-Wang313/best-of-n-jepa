"""Build the ICLR-style paper PDF and optionally export it to Downloads."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEX_FILE = ROOT / "paper" / "main.tex"
BUILD_DIR = ROOT / "build" / "paper"
JOB_NAME = "best-of-n-jepa"
PDF_NAME = f"{JOB_NAME}.pdf"


def run(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def clean_build_dir() -> None:
    build_root = (ROOT / "build").resolve()
    resolved = BUILD_DIR.resolve()
    if resolved != build_root and build_root not in resolved.parents:
        raise RuntimeError(f"Refusing to clean outside build root: {resolved}")
    shutil.rmtree(resolved, ignore_errors=True)
    resolved.mkdir(parents=True, exist_ok=True)


def check_latex_log() -> None:
    log_path = BUILD_DIR / f"{JOB_NAME}.log"
    if not log_path.exists():
        raise RuntimeError(f"LaTeX log was not produced: {log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    forbidden = [
        "LaTeX Warning: Citation",
        "LaTeX Warning: Reference",
        "There were undefined references",
        "undefined citations",
    ]
    hits = [pattern for pattern in forbidden if pattern in text]
    if hits:
        raise RuntimeError(f"Unresolved LaTeX references or citations: {hits}")


def build_pdf() -> Path:
    clean_build_dir()
    pdflatex = [
        "pdflatex",
        "-file-line-error",
        "-halt-on-error",
        "-interaction=nonstopmode",
        f"-jobname={JOB_NAME}",
        f"-output-directory={BUILD_DIR}",
        str(TEX_FILE),
    ]
    bib_target = str((BUILD_DIR / JOB_NAME).relative_to(ROOT))
    run(pdflatex)
    run(["bibtex", bib_target])
    run(pdflatex)
    run(pdflatex)
    check_latex_log()

    pdf = BUILD_DIR / PDF_NAME
    if not pdf.exists() or pdf.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty PDF was not produced: {pdf}")
    return pdf


def export_to_downloads(pdf: Path) -> Path:
    downloads = Path.home() / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    target = downloads / PDF_NAME
    shutil.copy2(pdf, target)
    if not target.exists() or target.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty exported PDF was not produced: {target}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-export-downloads",
        action="store_true",
        help="Build only; do not copy the final PDF to the user's Downloads directory.",
    )
    args = parser.parse_args()

    pdf = build_pdf()
    print(f"Built {pdf}")
    if not args.no_export_downloads:
        exported = export_to_downloads(pdf)
        print(f"Exported {exported}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
