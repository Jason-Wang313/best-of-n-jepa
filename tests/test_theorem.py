from __future__ import annotations

import numpy as np
import pytest

from latent_jepa_shadow_audit.theorem import (
    binary_top_score_finite,
    energy_to_score,
    selected_score_top_score_finite,
    upper_tail_selection_probability,
    utility_top_score_finite,
)


def test_tie_group_uses_group_mean_utility():
    scores = np.array([0.0, 1.0, 1.0])
    utility = np.array([0.0, 1.0, 3.0])
    out = utility_top_score_finite(scores, utility, [1, 2])
    assert out[1] == pytest.approx(np.mean(utility))
    assert out[2] == pytest.approx(2.0 * (1.0 - (1.0 / 3.0) ** 2))


def test_binary_utility_matches_binary_law():
    scores = [0.0, 0.5, 0.5, 1.0]
    success = [0, 1, 0, 1]
    assert utility_top_score_finite(scores, success, [1, 2, 8]) == binary_top_score_finite(scores, success, [1, 2, 8])


def test_constant_utility_returns_constant_for_all_n():
    curve = utility_top_score_finite([0, 1, 2, 3], [7.0, 7.0, 7.0, 7.0], [1, 4, 16])
    assert all(v == pytest.approx(7.0) for v in curve.values())


def test_oracle_score_improves_selected_utility():
    utility = np.array([-2.0, -0.5, 0.0, 1.5, 3.0])
    curve = utility_top_score_finite(utility, utility, [1, 2, 4, 8])
    vals = [curve[n] for n in [1, 2, 4, 8]]
    assert vals == sorted(vals)
    assert vals[-1] > vals[0]


def test_anti_aligned_score_can_degrade_high_n_real_utility():
    utility = np.array([3.0, 2.0, 1.0, 0.0, -1.0])
    scores = -utility
    curve = utility_top_score_finite(scores, utility, [1, 64])
    score_curve = selected_score_top_score_finite(scores, [1, 64])
    assert score_curve[64] > score_curve[1]
    assert curve[64] < curve[1]


def test_energy_convention_matches_min_energy_selection():
    energy = np.array([4.0, 2.0, 0.5])
    values = np.array([0.0, 1.0, 5.0])
    score_curve = utility_top_score_finite(energy_to_score(energy), values, [32])
    assert score_curve[32] > 4.9


def test_upper_tail_selection_pressure_increases_with_n():
    probs = upper_tail_selection_probability(np.arange(20), [1, 2, 4, 8, 16], tail_fraction=0.2)
    vals = [probs[n] for n in [1, 2, 4, 8, 16]]
    assert vals == sorted(vals)
    assert vals[0] == pytest.approx(0.2)
    assert vals[-1] > 0.97


def test_input_validation():
    with pytest.raises(ValueError):
        utility_top_score_finite([], [], [1])
    with pytest.raises(ValueError):
        utility_top_score_finite([1.0], [1.0, 2.0], [1])
    with pytest.raises(ValueError):
        utility_top_score_finite([1.0], [1.0], [0])
    with pytest.raises(ValueError):
        utility_top_score_finite([float("nan")], [1.0], [1])
