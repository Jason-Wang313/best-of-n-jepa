# V4 Execution Plan

This paper is being finalized as a repository-final v4 manuscript with an explicit benchmark/protocol upgrade.

## Goal

Produce `latent-best-of-n-jepa-v4.pdf` as a 25+ page, submission-ready paper on the Desktop and in `paper/final/`, with the GitHub repository pushed after validation.

## Claim

The v4 paper remains a narrowly scoped mechanism paper: JEPA-style latent planners can chase representation shadows when high candidate budgets select the upper latent-score tail. Selected-tail calibration, uncertainty penalties, false-positive penalties, and task-aware representation signals repair the audited toy tails only when they change the ordering of candidates that high-N selection will execute.

## V4 Upgrade

- Keep the JEPA representation-shadow identity and avoid generic best-of-N wrapper framing.
- Add a v4 cached evidence layer with 60 harsh-reviewer attack checks.
- Add a benchmark protocol bridge for the guarded Gymnasium classic-control tasks.
- Add protocol-freeze gates for code, seeds, tasks, metrics, baselines, stress tests, thresholds, claim gates, and final reporting.
- Add an ICLR-style rubric map for novelty, rigor, benchmark discipline, baselines, statistical caution, reproducibility, and scope control.
- Keep all robotics, Fetch, Meta-World, broad benchmark, universal JEPA, and universal repair claims as non-claims.

## RAM-Light Strategy

The existing canonical experiments already generated the heavy artifacts. V4 synthesis reads CSV/JSON files sequentially, writes compact derived tables, and produces deterministic figures. No new full-profile experiment is launched unless a downstream audit fails.

## Acceptance Checklist

- Final PDF has at least 25 pages.
- Final PDF exists in `paper/final/` and on the Desktop with matching SHA-256.
- Desktop/source-map name is `latent-best-of-n-jepa-v4.pdf`.
- V4 cached evidence reports seven audited families, 60 passed attack rounds, 12/12 protocol-freeze gates, 7/7 rubric axes, 2/2 benchmark gates, clean claim support, and clean artifact integrity.
- Existing claim audit, artifact integrity, acceptance scorecard, pytest, and py_compile pass.
- GitHub remote contains the final commit.
