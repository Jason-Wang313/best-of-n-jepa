# V3 Execution Plan

This paper is being finalized as a repository-final v3 manuscript, not as the old eight-page anonymous check artifact.

## Goal

Produce `latent-best-of-n-jepa-v3.pdf` as a 25+ page, submission-ready paper on the Desktop and in `paper/final/`, with the GitHub repository pushed after validation.

## Claim

The v3 paper remains a narrowly scoped mechanism paper: JEPA-style latent planners can chase representation shadows when high candidate budgets select the upper latent-score tail, while selected-tail calibration, uncertainty, false-positive penalties, and task-aware representation signals can repair the controlled toy tails audited here.

## Gaps From The Current Paper

- The current PDF is 8 pages, so the evidence is compressed below the requested submission-ready threshold.
- The existing manuscript underuses the generated scorecards, pilot-budget artifacts, nonlinear visual evidence, Gymnasium scorecard, and attack ledger.
- The old ICLR builder enforces a nine-page main-text check, so v3 needs a separate final builder and audit gate.
- The source map still points at `latent-best-of-n-jepa-v2.pdf`.

## Work Plan

1. Add a cached evidence synthesizer that reads existing canonical JSON/CSV artifacts, writes v3 tables/macros/figures, and avoids heavy reruns.
2. Expand the manuscript with JEPA-specific mechanism, experiment, repair, false-positive, rank-preservation, inference-scaling, over-selection, benchmark, attack-ledger, source-firewall, limitation, and reproducibility sections.
3. Add a v3 final builder that compiles the expanded paper, requires at least 25 pages, copies the final PDF to `paper/final/` and the Desktop, and removes the old Desktop v2 PDF if present.
4. Add a v3 claim audit that checks page count, hashes, source-map row, old-v2 absence, attack rounds, artifact gates, and forbidden overclaims.
5. Run RAM-light validation first from cached artifacts, then run the heavier existing tests and audits before commit and push.

## RAM-Light Strategy

The existing canonical experiments already generated the heavy artifacts. V3 synthesis reads CSV/JSON files sequentially with pandas, writes compact derived tables, and produces small deterministic figures. No new full-profile experiment is launched unless a downstream audit fails.

## Acceptance Checklist

- Final PDF has at least 25 pages.
- Final PDF exists in `paper/final/` and on the Desktop with matching SHA-256.
- Desktop/source-map name is `latent-best-of-n-jepa-v3.pdf`.
- V3 cached evidence reports at least seven audited families, 50 passed attack rounds, clean claim support, and clean artifact integrity.
- Existing claim audit, artifact integrity, acceptance scorecard, pytest, and py_compile pass.
- GitHub remote contains the final commit.
