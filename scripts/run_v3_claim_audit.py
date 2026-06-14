"""Audit the v3 final paper, source map, and cached evidence gates."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = Path.home() / "OneDrive" / "Desktop"
SOURCE_MAP = DESKTOP / "PAPER_SOURCE_MAP.md"
FINAL_NAME = "latent-best-of-n-jepa-v3.pdf"
REPO_FINAL = ROOT / "paper" / "final" / FINAL_NAME
DESKTOP_FINAL = DESKTOP / FINAL_NAME
OLD_DESKTOP = DESKTOP / "latent-best-of-n-jepa-v2.pdf"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pdf_pages(path: Path) -> int:
    completed = subprocess.run(
        ["pdfinfo", str(path)],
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
    raise RuntimeError(f"Could not read page count from {path}")


def pdf_text(path: Path) -> str:
    text_path = ROOT / "build" / "paper" / "v3-final-audit.txt"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdftotext", "-layout", str(path), str(text_path)], cwd=ROOT, check=True)
    return text_path.read_text(encoding="utf-8", errors="replace")


def check(rows: list[dict[str, Any]], name: str, ok: bool, evidence: Any) -> None:
    rows.append({"check": name, "status": "PASS" if ok else "FAIL", "evidence": evidence})


def main() -> int:
    subprocess.run([sys.executable, "experiments/v3_cached_evidence.py"], cwd=ROOT, check=True)
    summary = load_json(ROOT / "results" / "v3_cached_evidence_summary.json")
    claims = load_json(ROOT / "results" / "claims_status.json")
    artifact = load_json(ROOT / "results" / "artifact_integrity_summary.json")
    acceptance = load_json(ROOT / "results" / "acceptance_criteria_scorecard_summary.json")
    manifest_path = ROOT / "paper" / "final" / "latent-best-of-n-jepa-v3-manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}

    rows: list[dict[str, Any]] = []
    check(rows, "repo_final_pdf_exists", REPO_FINAL.exists() and REPO_FINAL.stat().st_size > 0, str(REPO_FINAL))
    check(rows, "desktop_final_pdf_exists", DESKTOP_FINAL.exists() and DESKTOP_FINAL.stat().st_size > 0, str(DESKTOP_FINAL))
    if REPO_FINAL.exists() and DESKTOP_FINAL.exists():
        repo_sha = sha256(REPO_FINAL)
        desktop_sha = sha256(DESKTOP_FINAL)
        check(rows, "repo_desktop_sha_match", repo_sha == desktop_sha, {"repo": repo_sha, "desktop": desktop_sha})
    else:
        repo_sha = ""
        desktop_sha = ""
        check(rows, "repo_desktop_sha_match", False, "missing final PDFs")

    pages = pdf_pages(REPO_FINAL) if REPO_FINAL.exists() else 0
    check(rows, "page_count_at_least_25", pages >= 25, pages)
    text = pdf_text(REPO_FINAL) if REPO_FINAL.exists() else ""
    compact = "".join(ch for ch in text.lower() if ch.isalnum())
    for marker in [
        "representationshadows",
        "v3reviewerattackledger",
        "sourceidentityfirewall",
        "gymnasiumclassiccontrol",
        "selectedtailfalsepositive",
    ]:
        check(rows, f"pdf_marker_{marker}", marker in compact, marker)

    forbidden_exact = [
        "we validate on real robots",
        "we solve robot planning",
        "this is a universal jepa training recipe",
        "we provide a universal jepa training recipe",
        "jepa solved",
        "we validate on fetch",
        "we validate on meta-world",
    ]
    lower_text = text.lower()
    hits = [phrase for phrase in forbidden_exact if phrase in lower_text]
    check(rows, "forbidden_exact_overclaims_absent", not hits, hits)

    check(rows, "v3_families", int(summary.get("num_v3_families", 0)) >= 7, summary.get("num_v3_families"))
    check(rows, "v3_score_up_utility_down", int(summary.get("num_v3_score_up_utility_down", 0)) >= 4, summary.get("num_v3_score_up_utility_down"))
    check(rows, "v3_large_regret", int(summary.get("num_v3_large_regret", 0)) >= 7, summary.get("num_v3_large_regret"))
    check(rows, "v3_repairs_positive", int(summary.get("num_v3_repair_positive", 0)) >= 7, summary.get("num_v3_repair_positive"))
    check(rows, "v3_attack_rounds_50_pass", int(summary.get("num_attack_rounds", 0)) >= 50 and summary.get("num_attack_rounds") == summary.get("num_attack_rounds_passed"), {"rounds": summary.get("num_attack_rounds"), "passed": summary.get("num_attack_rounds_passed")})
    check(rows, "strict_claim_audit_clean", int(claims.get("num_unsupported", 1)) == 0 and int(claims.get("num_supported", 0)) >= 28, {"supported": claims.get("num_supported"), "unsupported": claims.get("num_unsupported")})
    check(rows, "artifact_integrity_clean", artifact.get("overall_status") == "PASS" and int(artifact.get("num_fail", 1)) == 0, {"checks": artifact.get("num_checks"), "fail": artifact.get("num_fail")})
    check(rows, "acceptance_clean", acceptance.get("overall_status") == "PASS" and int(acceptance.get("num_fail", 1)) == 0, {"criteria": acceptance.get("num_criteria"), "fail": acceptance.get("num_fail")})
    check(rows, "manifest_matches_pdf", manifest.get("sha256") == repo_sha and int(manifest.get("pages", 0)) == pages, manifest)
    check(rows, "old_v2_desktop_absent", not OLD_DESKTOP.exists(), str(OLD_DESKTOP))

    source_map_text = SOURCE_MAP.read_text(encoding="utf-8", errors="replace") if SOURCE_MAP.exists() else ""
    expected_row = f"| `{FINAL_NAME}` | `{ROOT}` | `Jason-Wang313/latent-best-of-n-jepa` |"
    stale_row = "| `latent-best-of-n-jepa-v2.pdf` | `C:\\Users\\wangz\\latent-best-of-n-jepa` | `Jason-Wang313/latent-best-of-n-jepa` |"
    check(rows, "source_map_v3_row_present", expected_row in source_map_text, expected_row)
    check(rows, "source_map_stale_v2_row_absent", stale_row not in source_map_text, stale_row)

    num_fail = sum(row["status"] == "FAIL" for row in rows)
    audit = {
        "overall_status": "PASS" if num_fail == 0 else "FAIL",
        "num_checks": len(rows),
        "num_pass": len(rows) - num_fail,
        "num_fail": num_fail,
        "failed_checks": [row for row in rows if row["status"] == "FAIL"],
        "pages": pages,
        "repo_sha256": repo_sha,
        "desktop_sha256": desktop_sha,
    }
    out = ROOT / "results" / "v3_claim_audit_summary.json"
    out.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0 if num_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
