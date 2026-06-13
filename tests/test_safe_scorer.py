from __future__ import annotations

import numpy as np

from latent_jepa_shadow_audit.scorers import (
    BootstrapCalibratedEnsemble,
    FalsePositiveRiskModel,
    RiskSensitiveTailScorer,
    apply_bootstrap_calibrated_ensemble,
    apply_risk_sensitive_tail_score,
    false_positive_risk,
    fit_bootstrap_calibrated_ensemble,
    fit_false_positive_risk_model,
    fit_risk_sensitive_tail_scorer,
)


def _inactive_risk_model(feature_dim: int) -> FalsePositiveRiskModel:
    return FalsePositiveRiskModel(
        feature_mean=np.zeros(feature_dim, dtype=float),
        feature_scale=np.ones(feature_dim, dtype=float),
        false_positive_center=np.zeros(feature_dim, dtype=float),
        safe_center=np.zeros(feature_dim, dtype=float),
        score_tail_threshold=0.0,
        score_scale=1.0,
        bandwidth=1.0,
        active=False,
    )


def test_bootstrap_ensemble_shapes_and_seed_determinism():
    features = np.array([[0.0, 1.0], [1.0, 0.5], [2.0, 0.25], [3.0, 0.0]])
    utilities = np.array([0.0, 1.0, 1.5, 2.0])
    first = fit_bootstrap_calibrated_ensemble(features, utilities, ensemble_size=5, seed=17, ridge=1e-3)
    second = fit_bootstrap_calibrated_ensemble(features, utilities, ensemble_size=5, seed=17, ridge=1e-3)
    assert first.weights.shape == (5, features.shape[1] + 1)
    np.testing.assert_allclose(first.weights, second.weights)
    mu, sigma = apply_bootstrap_calibrated_ensemble(features, first)
    assert mu.shape == (features.shape[0],)
    assert sigma.shape == (features.shape[0],)
    assert np.all(sigma >= 0.0)


def test_uncertainty_penalty_lowers_high_variance_candidates():
    features = np.array([[1.0], [2.0]])
    ensemble = BootstrapCalibratedEnsemble(weights=np.array([[0.0, 1.0], [0.0, 3.0]], dtype=float))
    scorer = RiskSensitiveTailScorer(ensemble=ensemble, risk_model=_inactive_risk_model(feature_dim=1), beta=1.0, gamma=0.0)
    no_penalty = apply_risk_sensitive_tail_score(features, scorer, beta=0.0, gamma=0.0)
    penalized = apply_risk_sensitive_tail_score(features, scorer, beta=1.0, gamma=0.0)
    assert np.all(penalized < no_penalty)
    assert penalized[1] < no_penalty[1] - (no_penalty[0] - penalized[0])


def test_false_positive_risk_targets_high_score_low_utility_examples():
    pilot_features = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.2],
            [3.0, 0.2],
            [8.0, 2.0],
            [9.0, 2.1],
        ],
        dtype=float,
    )
    latent_scores = pilot_features[:, 0]
    utilities = np.array([0.7, 0.8, 0.9, 1.0, -1.0, -0.8])
    model = fit_false_positive_risk_model(pilot_features, latent_scores, utilities, tail_fraction=0.34)
    eval_features = np.array([[9.0, 2.1], [9.0, -1.5], [1.0, 0.0]], dtype=float)
    risk = false_positive_risk(eval_features, model)
    assert risk[0] > risk[1]
    assert risk[0] > risk[2]


def test_safe_scorer_apply_does_not_take_eval_utilities():
    pilot_features = np.array([[0.0], [1.0], [2.0], [8.0], [9.0]], dtype=float)
    pilot_utilities = np.array([0.0, 0.4, 0.7, -1.0, -0.8])
    latent_scores = pilot_features[:, 0]
    scorer = fit_risk_sensitive_tail_scorer(
        pilot_features,
        pilot_utilities,
        latent_scores,
        ensemble_size=4,
        seed=3,
        ridge=1e-2,
    )
    eval_features = np.array([[1.5], [9.0]], dtype=float)
    fake_eval_utilities = np.array([100.0, -100.0])
    before = apply_risk_sensitive_tail_score(eval_features, scorer)
    fake_eval_utilities *= -1.0
    after = apply_risk_sensitive_tail_score(eval_features, scorer)
    np.testing.assert_allclose(before, after)
