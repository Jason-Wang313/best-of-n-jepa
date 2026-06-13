"""Finite top-score laws for latent-world-model planning.

The theorem is intentionally representation-agnostic. In this repository the
score ``S`` is a latent compatibility score, latent value score, or ``S=-E``
where ``E`` is a latent energy. The selected real utility is still determined
exactly by the finite joint pool of ``(S, R)`` pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class TieGroup:
    """A score tie group in ascending score order."""

    score: float
    start: int
    stop: int
    r_min: int
    r_max: int

    @property
    def size(self) -> int:
        return self.stop - self.start


def _as_1d_float(values: Iterable[float], name: str) -> np.ndarray:
    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _as_n_values(n_values: Iterable[int]) -> list[int]:
    out = [int(n) for n in n_values]
    if not out:
        raise ValueError("n_values must be non-empty")
    if any(n < 1 for n in out):
        raise ValueError("all N values must be >= 1")
    return out


def _sorted_groups(scores: np.ndarray) -> tuple[np.ndarray, list[TieGroup]]:
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    groups: list[TieGroup] = []
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        groups.append(TieGroup(float(sorted_scores[i]), i, j, i + 1, j))
        i = j
    return order, groups


def energy_to_score(energy: Iterable[float] | np.ndarray) -> np.ndarray:
    """Convert latent energy to a maximized score by the convention ``S=-E``."""

    return -_as_1d_float(energy, "energy")


def utility_top_score_finite(
    scores: Iterable[float],
    utilities: Iterable[float],
    n_values: Iterable[int],
) -> dict[int, float]:
    """Expected selected utility under finite-pool top-score selection.

    Candidates are sampled i.i.d. with replacement from the finite pool. The
    candidate with maximum score is selected; if the maximum score is tied, the
    selected candidate is uniform over the tied top-score samples. The exact
    expectation is the sum over score tie groups ``g``:

    ``mean_R_g * [(r_max_g / m)^N - ((r_min_g - 1) / m)^N]``.
    """

    scores_arr = _as_1d_float(scores, "scores")
    utilities_arr = _as_1d_float(utilities, "utilities")
    if scores_arr.shape != utilities_arr.shape:
        raise ValueError("scores and utilities must have the same length")
    ns = _as_n_values(n_values)

    m = len(scores_arr)
    order, groups = _sorted_groups(scores_arr)
    sorted_utilities = utilities_arr[order]
    out: dict[int, float] = {}
    for N in ns:
        val = 0.0
        for group in groups:
            mass = (group.r_max / m) ** N - ((group.r_min - 1) / m) ** N
            val += float(np.mean(sorted_utilities[group.start : group.stop])) * mass
        out[N] = float(val)
    return out


def binary_top_score_finite(
    scores: Iterable[float],
    success: Iterable[bool | int | float],
    n_values: Iterable[int],
) -> dict[int, float]:
    """Exact finite selected success probability."""

    success_arr = _as_1d_float(success, "success")
    if not np.all((success_arr == 0.0) | (success_arr == 1.0)):
        raise ValueError("success must be binary")
    return utility_top_score_finite(scores, success_arr, n_values)


def selected_score_top_score_finite(
    scores: Iterable[float],
    n_values: Iterable[int],
) -> dict[int, float]:
    """Exact expected selected latent score."""

    scores_arr = _as_1d_float(scores, "scores")
    return utility_top_score_finite(scores_arr, scores_arr, n_values)


def simulate_top_score_selection(
    scores: Iterable[float],
    values: Iterable[float],
    N: int,
    n_trials: int = 10_000,
    seed: int | None = None,
) -> np.ndarray:
    """Monte Carlo selected values for top-score with random tie handling."""

    scores_arr = _as_1d_float(scores, "scores")
    values_arr = _as_1d_float(values, "values")
    if scores_arr.shape != values_arr.shape:
        raise ValueError("scores and values must have the same length")
    if int(N) < 1:
        raise ValueError("N must be >= 1")
    if int(n_trials) < 1:
        raise ValueError("n_trials must be >= 1")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scores_arr), size=(int(n_trials), int(N)))
    sampled_scores = scores_arr[idx]
    if np.unique(scores_arr).size == scores_arr.size:
        best = np.argmax(sampled_scores, axis=1)
        return values_arr[idx[np.arange(int(n_trials)), best]]
    max_scores = np.max(sampled_scores, axis=1)
    selected = np.empty(int(n_trials), dtype=int)
    for row in range(int(n_trials)):
        ties = np.flatnonzero(sampled_scores[row] == max_scores[row])
        pos = int(rng.choice(ties))
        selected[row] = idx[row, pos]
    return values_arr[selected]


def tie_rate(scores: Iterable[float]) -> float:
    """Fraction of unordered score pairs that are exact ties."""

    scores_arr = _as_1d_float(scores, "scores")
    n = len(scores_arr)
    if n < 2:
        return 0.0
    _, counts = np.unique(scores_arr, return_counts=True)
    tied_pairs = sum(int(c) * (int(c) - 1) / 2 for c in counts if c > 1)
    return float(tied_pairs / (n * (n - 1) / 2))


def exact_law_prediction_error(
    exact: dict[int, float],
    estimates: dict[int, float],
) -> dict[str, float]:
    """Return MAE and max absolute error between exact and estimated curves."""

    keys = sorted(set(exact) & set(estimates))
    if not keys:
        raise ValueError("curves must share at least one N value")
    errors = np.array([abs(float(exact[k]) - float(estimates[k])) for k in keys], dtype=float)
    return {"mae": float(np.mean(errors)), "max_abs": float(np.max(errors))}


def upper_tail_selection_probability(
    scores: Iterable[float],
    n_values: Iterable[int],
    tail_fraction: float = 0.2,
) -> dict[int, float]:
    """Probability that top-score selects from the upper score tail.

    This diagnostic makes the selection-pressure corollary concrete. For a
    finite pool with ``m`` candidates and an upper tail containing ``k``
    highest-score candidates, selection falls in that tail unless all ``N``
    samples came from the remaining ``m-k`` candidates.
    """

    scores_arr = _as_1d_float(scores, "scores")
    ns = _as_n_values(n_values)
    if not 0.0 < float(tail_fraction) <= 1.0:
        raise ValueError("tail_fraction must be in (0, 1]")
    m = len(scores_arr)
    k = max(1, int(np.ceil(m * float(tail_fraction))))
    return {N: float(1.0 - ((m - k) / m) ** int(N)) for N in ns}
