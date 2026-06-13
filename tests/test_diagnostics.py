from __future__ import annotations

import numpy as np

from latent_jepa_shadow_audit.diagnostics import (
    deployment_gate,
    latent_tail_hallucination,
    rank_correlation,
    tail_false_positive_diagnostics,
    tail_rank_correlation,
)
from latent_jepa_shadow_audit.envs import LatentPointEnv
from latent_jepa_shadow_audit.latent_models import LinearJEPAModel, NonlinearMLPJEPAModel, action_features
from latent_jepa_shadow_audit.scorers import (
    safe_calibration_features,
    safe_calibration_features_no_value,
    fit_weighted_calibrated_linear_score,
    tail_aware_sample_weights,
)


def test_rank_correlations_have_expected_signs():
    scores = np.arange(20, dtype=float)
    aligned = np.arange(20, dtype=float)
    anti = -aligned
    assert rank_correlation(scores, aligned) > 0.99
    assert rank_correlation(scores, anti) < -0.99
    assert tail_rank_correlation(scores, aligned, tail_fraction=0.4) > 0.99


def test_latent_tail_hallucination_detected():
    scores = np.arange(10, dtype=float)
    utility = -scores
    out = latent_tail_hallucination(scores, utility, tail_fraction=0.3)
    assert out["hallucination"] is True
    assert out["latent_tail_score_gap"] > 0.0
    assert out["latent_tail_real_gap"] < 0.0


def test_tail_false_positive_diagnostics_detect_bad_high_score_tail():
    scores = np.arange(20, dtype=float)
    utilities = -scores
    out = tail_false_positive_diagnostics(scores, utilities, tail_fraction=0.25)
    assert out["tail_below_median_rate"] > out["population_below_median_rate"]
    assert out["tail_bottom_quartile_enrichment"] > 3.0
    assert out["tail_real_utility_quantile_mean"] < 0.20


def test_tail_false_positive_diagnostics_accept_aligned_tail():
    scores = np.arange(20, dtype=float)
    utilities = scores.copy()
    out = tail_false_positive_diagnostics(scores, utilities, tail_fraction=0.25)
    assert out["tail_below_median_rate"] == 0.0
    assert out["tail_bottom_quartile_rate"] == 0.0
    assert out["tail_real_utility_quantile_mean"] > 0.80


def test_deployment_gate_blocks_hallucinated_tail():
    scores = np.arange(10, dtype=float)
    utility = -scores
    curve = {1: float(np.mean(utility)), 64: float(utility[-1])}
    assert deployment_gate(scores, utility, curve) == "block_high_n"


def test_tiny_learned_jepa_loss_decreases():
    env = LatentPointEnv(horizon=4)
    obs, actions, future, _ = env.make_dataset(states=8, candidates=16, seed=123)
    model = LinearJEPAModel(obs_dim=obs.shape[1], action_feat_dim=action_features(actions[:1]).shape[1], seed=5)
    before = model.loss(obs, actions, future)
    model.train(obs, actions, future, epochs=50, lr=0.012, batch_size=64, seed=6)
    after = model.loss(obs, actions, future)
    assert after < before
    pred = model.predict_latent(obs[:3], actions[:3])
    assert pred.shape == (3, model.latent_dim)
    assert model.metadata.reconstructs_raw_state is False


def test_tiny_nonlinear_jepa_is_deterministic_and_loss_decreases():
    env = LatentPointEnv(horizon=4)
    obs, actions, future, _ = env.make_dataset(states=6, candidates=14, seed=321)
    action_dim = action_features(actions[:1]).shape[1]
    first = NonlinearMLPJEPAModel(obs_dim=obs.shape[1], action_feat_dim=action_dim, hidden_dim=10, seed=8)
    second = NonlinearMLPJEPAModel(obs_dim=obs.shape[1], action_feat_dim=action_dim, hidden_dim=10, seed=8)
    np.testing.assert_allclose(first.w_hidden, second.w_hidden)
    before = first.loss(obs, actions, future)
    first.train(obs, actions, future, epochs=60, lr=0.01, batch_size=48, seed=9)
    after = first.loss(obs, actions, future)
    assert after < before
    pred = first.predict_latent(obs[:4], actions[:4])
    assert pred.shape == (4, first.latent_dim)
    assert first.metadata.nonlinear_encoder is True
    assert first.metadata.reconstructs_raw_state is False


def test_safe_no_value_feature_shape_omits_value_channel():
    env = LatentPointEnv(horizon=4)
    state = env.sample_states(1, seed=12)[0]
    actions = env.sample_action_sequences(state, candidates=12, seed=13)
    latent = np.linspace(-1.0, 1.0, actions.shape[0])
    value = np.linspace(0.5, 1.5, actions.shape[0])
    no_value = safe_calibration_features_no_value(env, state, actions, latent)
    with_value = safe_calibration_features(env, state, actions, latent, value_scores=value)
    assert no_value.shape[0] == actions.shape[0]
    assert with_value.shape[0] == actions.shape[0]
    assert no_value.shape[1] < with_value.shape[1]


def test_learned_jepa_accepts_explicit_target_projection():
    projection = np.zeros((5, 3), dtype=float)
    projection[0, 0] = 1.0
    model = LinearJEPAModel(obs_dim=5, action_feat_dim=3, latent_dim=3, seed=7, target_projection=projection)
    obs = np.ones((2, 5), dtype=float)
    target = model.phi_target(obs)
    assert target.shape == (2, 3)
    np.testing.assert_allclose(target[:, 0], 1.0)


def test_learned_jepa_rejects_bad_target_projection_shape():
    bad_projection = np.zeros((4, 3), dtype=float)
    try:
        LinearJEPAModel(obs_dim=5, action_feat_dim=3, latent_dim=3, target_projection=bad_projection)
    except ValueError as exc:
        assert "target_projection" in str(exc)
    else:
        raise AssertionError("bad target projection shape should fail")


def test_tail_aware_calibration_weights_emphasize_false_positive_tail():
    scores = np.arange(8, dtype=float)
    utilities = np.array([0.0, 0.1, 0.2, 0.3, 1.0, 0.9, -1.0, -0.8])
    weights = tail_aware_sample_weights(scores, utilities, tail_fraction=0.25)
    assert weights[-1] > weights[0]
    assert weights[-2] > weights[-3]


def test_weighted_calibrator_matches_unweighted_when_weights_are_uniform():
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    utilities = np.array([1.0, 3.0, 5.0, 7.0])
    weighted = fit_weighted_calibrated_linear_score(features, utilities, np.ones(4), ridge=1e-8)
    unweighted = fit_weighted_calibrated_linear_score(features, utilities, None, ridge=1e-8)
    np.testing.assert_allclose(weighted, unweighted, atol=1e-8)
