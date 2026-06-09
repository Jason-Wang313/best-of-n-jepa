from __future__ import annotations

import numpy as np
import pytest

from experiments import gymnasium_latent_benchmark as bench


def test_gymnasium_dependency_probe_is_well_formed():
    probe = bench.probe_gymnasium()
    assert "available" in probe
    assert "env_ids" in probe
    assert "MountainCarContinuous-v0" in probe["env_ids"]
    assert "Pendulum-v1" in probe["env_ids"]


def test_gymnasium_rollout_return_is_deterministic_when_available():
    if not bench.gymnasium_available():
        pytest.skip("Gymnasium optional benchmark extra is not installed")
    state = np.array([-0.50, 0.0], dtype=float)
    actions = np.zeros((5, 1), dtype=float)
    first = bench.deterministic_rollout_return("MountainCarContinuous-v0", state, actions, seed=123)
    second = bench.deterministic_rollout_return("MountainCarContinuous-v0", state, actions, seed=123)
    assert first == pytest.approx(second)
