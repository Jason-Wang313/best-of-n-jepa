"""Build and verify the anonymous ICLR submission package."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEX_FILE = ROOT / "paper" / "main.tex"
BUILD_ROOT = ROOT / "build"
PAPER_BUILD_DIR = BUILD_ROOT / "paper"
SUPPLEMENT_BUILD_DIR = BUILD_ROOT / "supplement"

SUBMISSION_JOB = "jepa-representation-shadows-iclr-submission"
SUBMISSION_PDF_NAME = f"{SUBMISSION_JOB}.pdf"
SUPPLEMENT_ZIP_NAME = "jepa-representation-shadows-anonymous-supplement.zip"
DRAFT_JOB = "jepa-representation-shadows-draft"

TEXT_SUFFIXES = {
    ".bib",
    ".bst",
    ".cfg",
    ".csv",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".sty",
    ".tex",
    ".toml",
    ".txt",
    ".yml",
}

LATEX_INTERMEDIATE_SUFFIXES = {
    ".aux",
    ".bbl",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".log",
    ".out",
    ".synctex.gz",
    ".toc",
}

SUPPLEMENT_INCLUDE_PATHS = [
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    "src",
    "experiments",
    "scripts",
    "tests",
    "docs",
    "paper",
    "results",
]

SUPPLEMENT_EXCLUDE_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
}

LOCAL_USER = "wang" + "z"
LOCAL_HOME_WIN = "C:" + "\\" + "Users" + "\\" + LOCAL_USER
LOCAL_HOME_POSIX = "C:/" + "Users" + "/" + LOCAL_USER
GENERIC_WINDOWS_HOME_PREFIXES = [
    "C:" + "\\" + "Users",
    "C:/" + "Users",
]
GIT_REMOTE_MARKERS = [
    "." + "git" + "/config",
    "remote " + "\"origin\"",
]

FORBIDDEN_IDENTITY_STRINGS = [
    "Jason Wang",
    "Jason-Wang313",
    LOCAL_HOME_WIN,
    LOCAL_HOME_POSIX,
    "\\" + "Users" + "\\" + LOCAL_USER,
    "/" + "Users" + "/" + LOCAL_USER,
    "github.com/Jason-Wang313",
    "git@github.com:Jason-Wang313",
]


def run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str] | None:
    print("+ " + " ".join(command), flush=True)
    env = os.environ.copy()
    tex_paths = [str(ROOT / "paper"), str(ROOT)]
    for name in ("TEXINPUTS", "BIBINPUTS", "BSTINPUTS"):
        existing = env.get(name, "")
        env[name] = os.pathsep.join(tex_paths + ([existing] if existing else [""]))
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        env=env,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed if capture else None


def clean_dir(path: Path) -> None:
    build_root = BUILD_ROOT.resolve()
    resolved = path.resolve()
    if resolved != build_root and build_root not in resolved.parents:
        raise RuntimeError(f"Refusing to clean outside build root: {resolved}")
    shutil.rmtree(resolved, ignore_errors=True)
    resolved.mkdir(parents=True, exist_ok=True)


def check_latex_log(job_name: str) -> None:
    log_path = PAPER_BUILD_DIR / f"{job_name}.log"
    if not log_path.exists():
        raise RuntimeError(f"LaTeX log was not produced: {log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    forbidden = [
        "LaTeX Warning: Citation",
        "LaTeX Warning: Reference",
        "There were undefined references",
        "undefined citations",
        "I couldn't open database file",
        "I couldn't open style file",
    ]
    hits = [pattern for pattern in forbidden if pattern in text]
    if hits:
        raise RuntimeError(f"Unresolved LaTeX references or citations: {hits}")


def build_pdf(job_name: str) -> Path:
    clean_dir(PAPER_BUILD_DIR)
    pdflatex = [
        "pdflatex",
        "-file-line-error",
        "-halt-on-error",
        "-interaction=nonstopmode",
        f"-jobname={job_name}",
        f"-output-directory={PAPER_BUILD_DIR}",
        str(TEX_FILE),
    ]
    bib_target = str((PAPER_BUILD_DIR / job_name).relative_to(ROOT))
    run(pdflatex)
    run(["bibtex", bib_target])
    run(pdflatex)
    run(pdflatex)
    run(pdflatex)
    check_latex_log(job_name)

    pdf = PAPER_BUILD_DIR / f"{job_name}.pdf"
    if not pdf.exists() or pdf.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty PDF was not produced: {pdf}")
    return pdf


def extract_pdf_text(pdf: Path) -> str:
    text_path = pdf.with_suffix(".txt")
    run(["pdftotext", "-layout", str(pdf), str(text_path)])
    if not text_path.exists():
        raise RuntimeError(f"pdftotext did not produce expected output: {text_path}")
    return text_path.read_text(encoding="utf-8", errors="replace")


def check_pdf_info(pdf: Path) -> None:
    completed = run(["pdfinfo", str(pdf)], capture=True)
    assert completed is not None
    info = completed.stdout
    pages_match = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
    if not pages_match:
        raise RuntimeError("Could not read PDF page count from pdfinfo.")
    pages = int(pages_match.group(1))
    if pages <= 0:
        raise RuntimeError("PDF has no pages.")

    size_match = re.search(r"^Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts", info, re.MULTILINE)
    if not size_match:
        raise RuntimeError("Could not read PDF page size from pdfinfo.")
    width, height = float(size_match.group(1)), float(size_match.group(2))
    if abs(width - 612.0) > 2.0 or abs(height - 792.0) > 2.0:
        raise RuntimeError(f"PDF is not US Letter size: {width} x {height} pts")


def check_pdf_text(pdf: Path, *, enforce_main_page_limit: bool = False) -> None:
    text = extract_pdf_text(pdf)
    lower_text = text.lower()
    compact_text = re.sub(r"[^a-z0-9]+", "", lower_text)
    required = [
        "representationshadowproblem",
        "whenmorelatentimaginationhurts",
        "abstract",
        "limitations",
        "ethicsstatement",
        "reproducibilitystatement",
        "llmusagestatement",
        "references",
    ]
    missing = [item for item in required if item not in compact_text]
    if missing:
        raise RuntimeError(f"PDF text is missing required sections/terms: {missing}")

    pages = [page for page in text.split("\f") if page.strip()]
    marker_page = None
    for index, page in enumerate(pages):
        compact_page = re.sub(r"[^a-z0-9]+", "", page.lower())
        if "ethicsstatement" in compact_page:
            marker_page = index + 1
            break
    if marker_page is None:
        raise RuntimeError("Could not find Ethics Statement marker for main-text page count.")
    main_pages_before_statements = marker_page - 1
    if enforce_main_page_limit and main_pages_before_statements > 9:
        raise RuntimeError(
            "Main text exceeds ICLR initial-submission limit: "
            f"{main_pages_before_statements} pages before Ethics Statement."
        )


def check_pdf_images(pdf: Path) -> None:
    completed = run(["pdfimages", "-list", str(pdf)], capture=True)
    assert completed is not None
    image_rows = [
        line
        for line in completed.stdout.splitlines()
        if re.match(r"^\s*\d+\s+\d+\s+", line)
    ]
    if not image_rows:
        raise RuntimeError("pdfimages did not find any rendered image assets in the PDF.")


def check_anonymous_text(label: str, text: str) -> None:
    hits = [item for item in FORBIDDEN_IDENTITY_STRINGS if item in text]
    if hits:
        raise RuntimeError(f"{label} contains identifying strings: {hits}")


def check_anonymous_pdf(pdf: Path) -> None:
    check_anonymous_text("PDF text", extract_pdf_text(pdf))
    raw = pdf.read_bytes()
    byte_hits = [
        item
        for item in FORBIDDEN_IDENTITY_STRINGS
        if item.encode("utf-8", errors="ignore") in raw
    ]
    if byte_hits:
        raise RuntimeError(f"PDF bytes contain identifying strings: {byte_hits}")


def sanitize_text(text: str) -> str:
    root_win = str(ROOT)
    root_posix = root_win.replace("\\", "/")
    home_win = str(Path.home())
    home_posix = home_win.replace("\\", "/")
    replacements = [
        (root_win, "<ANONYMIZED_REPO_ROOT>"),
        (root_posix, "<ANONYMIZED_REPO_ROOT>"),
        (home_win, "<ANONYMIZED_HOME>"),
        (home_posix, "<ANONYMIZED_HOME>"),
        ("Jason Wang", "Anonymous Author"),
        ("Jason-Wang313", "anonymous-user"),
        (LOCAL_USER, "anonymous-user"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    text = re.sub(r"https://github\.com/[^\s)>\"]+", "<removed-public-repository-url>", text)
    text = re.sub(r"git@github\.com:[^\s)>\"]+", "<removed-public-repository-url>", text)
    return text


def is_text_path(path: Path) -> bool:
    if path.name in {"README", "LICENSE"}:
        return True
    suffixes = "".join(path.suffixes[-2:]).lower()
    if suffixes in LATEX_INTERMEDIATE_SUFFIXES:
        return False
    return path.suffix.lower() in TEXT_SUFFIXES


def should_include_supplement_file(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    parts = rel.parts
    if any(part in SUPPLEMENT_EXCLUDE_DIRS for part in parts):
        return False
    if any(part.startswith("gym_debug") for part in parts):
        return False
    if len(parts) >= 2 and parts[0] == "results" and parts[1] == "smoke":
        return False
    if path.name.startswith("."):
        return False
    suffix_combo = "".join(path.suffixes[-2:]).lower()
    if suffix_combo in LATEX_INTERMEDIATE_SUFFIXES or path.suffix.lower() in LATEX_INTERMEDIATE_SUFFIXES:
        return False
    if path.suffix.lower() in {".pdf", ".zip", ".pyc", ".pyo"}:
        return False
    return True


def iter_supplement_files() -> list[Path]:
    files: list[Path] = []
    for relative in SUPPLEMENT_INCLUDE_PATHS:
        path = ROOT / relative
        if path.is_file() and should_include_supplement_file(path):
            files.append(path)
        elif path.is_dir():
            for child in path.rglob("*"):
                if child.is_file() and should_include_supplement_file(child):
                    files.append(child)
    return sorted(files, key=lambda item: item.relative_to(ROOT).as_posix())


def supplement_readme() -> str:
    return """# Anonymous Supplement

This supplement contains source code, experiment scripts, tests, generated paper-critical result artifacts, and reproduction notes for the ICLR initial submission.

Recommended verification commands:

```bash
python -m compileall src experiments scripts tests -q
python -m pytest -q
python experiments/acceptance_criteria_scorecard.py
python experiments/artifact_integrity.py
python scripts/claim_audit.py --fail-on-error
python experiments/v4_cached_evidence.py
python scripts/build_v4_paper.py
python scripts/run_v4_claim_audit.py
```

The experiments are CPU-oriented and deterministic for the configured seeds. The optional external benchmark is limited to Gymnasium classic-control environments. The supplement intentionally omits Git metadata, public repository URLs, local machine paths, build caches, Downloads exports, and LaTeX build intermediates.
"""


def build_supplement_zip() -> Path:
    clean_dir(SUPPLEMENT_BUILD_DIR)
    zip_path = SUPPLEMENT_BUILD_DIR / SUPPLEMENT_ZIP_NAME
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("ANONYMOUS_SUPPLEMENT_README.md", supplement_readme())
        for source in iter_supplement_files():
            arcname = source.relative_to(ROOT).as_posix()
            if is_text_path(source):
                text = source.read_text(encoding="utf-8", errors="replace")
                archive.writestr(arcname, sanitize_text(text).encode("utf-8"))
            else:
                archive.write(source, arcname)
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty supplement zip was not produced: {zip_path}")
    return zip_path


def check_anonymous_supplement(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        forbidden_name_hits = [
            name
            for name in names
            if any(part == ".git" for part in Path(name).parts)
            or "Downloads" in name
            or "Jason-Wang313" in name
            or "wangz" in name
        ]
        if forbidden_name_hits:
            raise RuntimeError(f"Supplement zip contains identifying or forbidden paths: {forbidden_name_hits[:10]}")
        for name in names:
            data = archive.read(name)
            for forbidden in FORBIDDEN_IDENTITY_STRINGS + GENERIC_WINDOWS_HOME_PREFIXES:
                if forbidden.encode("utf-8", errors="ignore") in data:
                    raise RuntimeError(f"Supplement entry {name} contains identifying string: {forbidden}")
            for marker in GIT_REMOTE_MARKERS:
                if marker.encode("utf-8") in data:
                    raise RuntimeError(f"Supplement entry {name} appears to contain Git remote metadata.")


def run_submission_checks(
    pdf: Path,
    supplement_zip: Path | None = None,
    *,
    enforce_main_page_limit: bool = False,
) -> None:
    check_pdf_info(pdf)
    check_pdf_text(pdf, enforce_main_page_limit=enforce_main_page_limit)
    check_pdf_images(pdf)
    check_anonymous_pdf(pdf)
    if supplement_zip is not None:
        check_anonymous_supplement(supplement_zip)


def export_submission(pdf: Path, supplement_zip: Path) -> tuple[Path, Path]:
    downloads = Path.home() / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    pdf_target = downloads / SUBMISSION_PDF_NAME
    zip_target = downloads / SUPPLEMENT_ZIP_NAME
    for source, target in ((pdf, pdf_target), (supplement_zip, zip_target)):
        shutil.copy2(source, target)
        if not target.exists() or target.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty exported artifact was not produced: {target}")
    return pdf_target, zip_target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=["iclr-submission", "draft"],
        default="iclr-submission",
        help="Build the anonymous ICLR submission package or a local draft PDF.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run build and submission-readiness checks without exporting to Downloads.",
    )
    parser.add_argument(
        "--no-export-downloads",
        action="store_true",
        help="Build only; do not copy final submission artifacts to Downloads.",
    )
    parser.add_argument(
        "--enforce-initial-page-limit",
        action="store_true",
        help="Also enforce the old <=9-page main-text limit for initial short submissions.",
    )
    args = parser.parse_args()

    if args.target == "draft":
        pdf = build_pdf(DRAFT_JOB)
        check_pdf_info(pdf)
        print(f"Built draft PDF: {pdf}")
        return 0

    pdf = build_pdf(SUBMISSION_JOB)
    supplement_zip = build_supplement_zip()
    run_submission_checks(pdf, supplement_zip, enforce_main_page_limit=args.enforce_initial_page_limit)
    print(f"Built submission PDF: {pdf}")
    print(f"Built anonymous supplement: {supplement_zip}")
    if not args.check_only and not args.no_export_downloads:
        pdf_target, zip_target = export_submission(pdf, supplement_zip)
        print(f"Exported {pdf_target}")
        print(f"Exported {zip_target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
