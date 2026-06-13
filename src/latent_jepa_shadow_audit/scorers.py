"""Latent and baseline scorers for candidate action sequences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from latent_jepa_shadow_audit.diagnostics import top_tail_mask
from latent_jepa_shadow_audit.encoders import CONTROLLED_ENCODERS
from latent_jepa_shadow_audit.envs import LatentPointEnv, ToyState


def _state_mode(state: ToyState | np.ndarray) -> int:
    arr = state.as_array() if isinstance(state, ToyState) else np.asarray(state, dtype=float)
    return int(round(float(arr[2])))


def controlled_latent_scores(
    env: LatentPointEnv,
    state: ToyState | np.ndarray,
    actions: np.ndarray,
    encoder_name: str,
) -> np.ndarray:
    """Score candidates by latent distance or value-shaped compatibility."""

    encoder = CONTROLLED_ENCODERS[encoder_name]
    mode = _state_mode(state)
    if encoder_name == "good_latent":
        assumed_mode = mode
    elif encoder_name == "value_shaped_latent":
        assumed_mode = mode
    else:
        assumed_mode = 0
    goal = encoder.goal(env, mode=mode).vector
    scores = []
    for action_seq in actions:
        pred_pos = env.predicted_position(state, action_seq, assumed_mode=assumed_mode)
        z = encoder.encode_position(env, pred_pos, mode=mode if encoder_name == "good_latent" else 0)
        if encoder_name == "value_shaped_latent":
            scores.append(float(z[0]))
        else:
            energy = float(np.sum((z - goal) ** 2))
            scores.append(-energy)
    return np.asarray(scores, dtype=float)


def real_utilities(env: LatentPointEnv, state: ToyState | np.ndarray, actions: np.ndarray) -> np.ndarray:
    return np.asarray([env.real_utility(state, action_seq) for action_seq in actions], dtype=float)


def oracle_scores(env: LatentPointEnv, state: ToyState | np.ndarray, actions: np.ndarray) -> np.ndarray:
    return real_utilities(env, state, actions)


def random_scores(seed: int, count: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=int(count))


def state_space_planner_scores(env: LatentPointEnv, state: ToyState | np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Explicit-state predictive scorer baseline with average-mode dynamics."""

    scores = []
    for action_seq in actions:
        pred_pos = env.predicted_position(state, action_seq, assumed_mode=0)
        dist = float(np.linalg.norm(pred_pos - env.goal))
        decoy_dist = float(np.linalg.norm(pred_pos - env.decoy))
        soft_hazard = max(0.0, 0.32 - decoy_dist) ** 2
        scores.append(1.0 - dist - 4.0 * soft_hazard)
    return np.asarray(scores, dtype=float)


def energy_compatibility_scores(env: LatentPointEnv, state: ToyState | np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Minimum latent energy as maximum score via S=-E."""

    base = controlled_latent_scores(env, state, actions, "lossy_latent")
    return base


def optimistic_multimodal_scores(env: LatentPointEnv, state: ToyState | np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Collapsed/optimistic latent futures that ignore hidden slip/heavy modes."""

    scores = []
    for action_seq in actions:
        optimistic = env.predicted_position(state, 1.16 * action_seq, assumed_mode=0)
        distance_energy = float(np.sum((optimistic - env.goal) ** 2))
        # Optimistic compatibility also rewards the visual decoy proxy.
        proxy_bonus = 0.65 * env.affinity(optimistic, env.decoy, scale=0.28)
        scores.append(-distance_energy + proxy_bonus)
    return np.asarray(scores, dtype=float)


def fit_calibrated_linear_score(features: np.ndarray, utilities: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Fit a tiny ridge regressor from latent features to real utility."""

    return fit_weighted_calibrated_linear_score(features, utilities, sample_weights=None, ridge=ridge)


def fit_weighted_calibrated_linear_score(
    features: np.ndarray,
    utilities: np.ndarray,
    sample_weights: np.ndarray | None = None,
    ridge: float = 1e-3,
) -> np.ndarray:
    """Fit a ridge regressor with optional sample weights.

    Tail-aware calibration uses the same small linear model as the ordinary
    pilot calibrator, but gives more weight to candidate futures that are likely
    to be selected by high-N latent planning. This keeps the repair interpretable
    while directly targeting selected-tail ranking.
    """

    x = np.asarray(features, dtype=float)
    y = np.asarray(utilities, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("features must be 2D and align with utilities")
    if sample_weights is None:
        w = np.ones(y.shape[0], dtype=float)
    else:
        w = np.asarray(sample_weights, dtype=float)
        if w.ndim != 1 or w.shape[0] != y.shape[0]:
            raise ValueError("sample_weights must be one-dimensional and align with utilities")
        if np.any(w < 0.0) or not np.all(np.isfinite(w)):
            raise ValueError("sample_weights must be finite and non-negative")
    design = np.c_[np.ones(x.shape[0]), x]
    eye = np.eye(design.shape[1])
    eye[0, 0] = 0.0
    weighted_design = design * w[:, None]
    return np.linalg.solve(design.T @ weighted_design + ridge * eye, design.T @ (w * y))


def apply_calibrated_linear_score(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    design = np.c_[np.ones(np.asarray(features).shape[0]), np.asarray(features, dtype=float)]
    return design @ np.asarray(weights, dtype=float)


def calibration_features(
    env: LatentPointEnv,
    state: ToyState | np.ndarray,
    actions: np.ndarray,
    latent_scores: np.ndarray,
) -> np.ndarray:
    rows = []
    for score, action_seq in zip(latent_scores, actions):
        pred_pos = env.predicted_position(state, action_seq, assumed_mode=0)
        rows.append(
            [
                float(score),
                float(np.linalg.norm(pred_pos - env.goal)),
                float(np.linalg.norm(pred_pos - env.decoy)),
                float(np.mean(np.sum(action_seq**2, axis=1))),
            ]
        )
    return np.asarray(rows, dtype=float)


def tail_aware_calibration_features(
    env: LatentPointEnv,
    state: ToyState | np.ndarray,
    actions: np.ndarray,
    latent_scores: np.ndarray,
) -> np.ndarray:
    """Augment pilot-calibration features for selected-tail ranking checks."""

    base = calibration_features(env, state, actions, latent_scores)
    score = base[:, 0]
    goal_dist = base[:, 1]
    decoy_dist = base[:, 2]
    energy = base[:, 3]
    decoy_hazard = np.maximum(0.0, 0.38 - decoy_dist) ** 2
    return np.c_[
        base,
        score**2,
        goal_dist**2,
        decoy_dist**2,
        energy**2,
        score * goal_dist,
        score * decoy_dist,
        score * energy,
        1.0 / np.maximum(decoy_dist, 0.05),
        decoy_hazard,
    ]


def safe_calibration_features(
    env: LatentPointEnv,
    state: ToyState | np.ndarray,
    actions: np.ndarray,
    latent_scores: np.ndarray,
    value_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Feature map for risk-sensitive selected-tail calibration.

    The base channels are latent, rollout-geometry, and selected-tail features.
    In controlled settings we can optionally expose a value-shaped feature
    channel. It is still just a scorer feature: fitting uses pilot labels only,
    and applying the fitted scorer never reads eval real utilities.
    """

    base = tail_aware_calibration_features(env, state, actions, latent_scores)
    if value_scores is None:
        value = np.zeros(base.shape[0], dtype=float)
    else:
        value = np.asarray(value_scores, dtype=float)
        if value.ndim != 1 or value.shape[0] != base.shape[0]:
            raise ValueError("value_scores must be one-dimensional and align with actions")
    latent = np.asarray(latent_scores, dtype=float)
    if latent.ndim != 1 or latent.shape[0] != base.shape[0]:
        raise ValueError("latent_scores must be one-dimensional and align with actions")
    return np.c_[
        base,
        value,
        value**2,
        latent * value,
        base[:, 1] * value,
        base[:, 2] * value,
    ]


def safe_calibration_features_no_value(
    env: LatentPointEnv,
    state: ToyState | np.ndarray,
    actions: np.ndarray,
    latent_scores: np.ndarray,
) -> np.ndarray:
    """Risk-sensitive selected-tail features without value-shaped channels."""

    return tail_aware_calibration_features(env, state, actions, latent_scores)


def tail_aware_sample_weights(
    latent_scores: np.ndarray,
    utilities: np.ndarray,
    tail_fraction: float = 0.25,
    tail_weight: float = 8.0,
    false_positive_weight: float = 8.0,
) -> np.ndarray:
    """Weight pilot labels toward high latent-score false positives."""

    scores = np.asarray(latent_scores, dtype=float)
    utils = np.asarray(utilities, dtype=float)
    if scores.ndim != 1 or utils.ndim != 1 or scores.shape != utils.shape:
        raise ValueError("latent_scores and utilities must be one-dimensional arrays with the same shape")
    weights = np.ones(scores.shape[0], dtype=float)
    tail = top_tail_mask(scores, tail_fraction=tail_fraction)
    weights[tail] += float(tail_weight)
    false_positive = tail & (utils < float(np.median(utils)))
    weights[false_positive] += float(false_positive_weight)
    return weights


@dataclass(frozen=True)
class BootstrapCalibratedEnsemble:
    """Tiny deterministic bootstrap ensemble of ridge calibrators."""

    weights: np.ndarray


@dataclass(frozen=True)
class FalsePositiveRiskModel:
    """Pilot-fitted similarity model for high-score/low-utility tail examples."""

    feature_mean: np.ndarray
    feature_scale: np.ndarray
    false_positive_center: np.ndarray
    safe_center: np.ndarray
    score_tail_threshold: float
    score_scale: float
    bandwidth: float
    active: bool


@dataclass(frozen=True)
class RiskSensitiveTailScorer:
    """Pilot-fitted lower-confidence selected-tail scorer."""

    ensemble: BootstrapCalibratedEnsemble
    risk_model: FalsePositiveRiskModel
    beta: float = 1.0
    gamma: float = 1.0
    tail_fraction: float = 0.25
    value_channel: bool = True


def fit_bootstrap_calibrated_ensemble(
    features: np.ndarray,
    utilities: np.ndarray,
    sample_weights: np.ndarray | None = None,
    ensemble_size: int = 16,
    seed: int = 0,
    ridge: float = 5e-2,
) -> BootstrapCalibratedEnsemble:
    """Fit deterministic bootstrap ridge calibrators from pilot labels."""

    x = np.asarray(features, dtype=float)
    y = np.asarray(utilities, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("features must be 2D and align with utilities")
    if x.shape[0] == 0:
        raise ValueError("features must be non-empty")
    if ensemble_size < 1:
        raise ValueError("ensemble_size must be positive")
    if sample_weights is None:
        w = None
    else:
        w = np.asarray(sample_weights, dtype=float)
        if w.ndim != 1 or w.shape[0] != y.shape[0]:
            raise ValueError("sample_weights must be one-dimensional and align with utilities")
    rng = np.random.default_rng(seed)
    weights = []
    n = x.shape[0]
    for _ in range(int(ensemble_size)):
        idx = rng.integers(0, n, size=n)
        member_weights = None if w is None else w[idx]
        weights.append(fit_weighted_calibrated_linear_score(x[idx], y[idx], member_weights, ridge=ridge))
    return BootstrapCalibratedEnsemble(weights=np.asarray(weights, dtype=float))


def apply_bootstrap_calibrated_ensemble(
    features: np.ndarray,
    ensemble: BootstrapCalibratedEnsemble,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ensemble mean and standard deviation for candidate features."""

    x = np.asarray(features, dtype=float)
    weights = np.asarray(ensemble.weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError("ensemble weights must be two-dimensional")
    if x.ndim != 2 or weights.shape[1] != x.shape[1] + 1:
        raise ValueError("features must be 2D and match ensemble weight dimension")
    preds = np.vstack([apply_calibrated_linear_score(x, member) for member in weights])
    return np.mean(preds, axis=0), np.std(preds, axis=0)


def fit_false_positive_risk_model(
    features: np.ndarray,
    latent_scores: np.ndarray,
    utilities: np.ndarray,
    tail_fraction: float = 0.25,
) -> FalsePositiveRiskModel:
    """Fit a pilot-only risk model for high-latent-score false positives."""

    x = np.asarray(features, dtype=float)
    scores = np.asarray(latent_scores, dtype=float)
    utils = np.asarray(utilities, dtype=float)
    if (
        x.ndim != 2
        or scores.ndim != 1
        or utils.ndim != 1
        or x.shape[0] != scores.shape[0]
        or scores.shape[0] != utils.shape[0]
    ):
        raise ValueError("features, latent_scores, and utilities must align")
    feature_mean = np.mean(x, axis=0)
    feature_scale = np.std(x, axis=0)
    feature_scale = np.where(feature_scale < 1e-6, 1.0, feature_scale)
    z = (x - feature_mean[None, :]) / feature_scale[None, :]
    tail = top_tail_mask(scores, tail_fraction=tail_fraction)
    fp_mask = tail & (utils <= float(np.median(utils)))
    safe_mask = (~fp_mask) & (utils >= float(np.median(utils)))
    if not np.any(safe_mask):
        safe_mask = ~fp_mask
    active = bool(np.any(fp_mask) and np.any(safe_mask))
    if active:
        fp_center = np.mean(z[fp_mask], axis=0)
        safe_center = np.mean(z[safe_mask], axis=0)
        distances = np.linalg.norm(z[fp_mask] - fp_center[None, :], axis=1)
        bandwidth = max(float(np.median(distances)), 1.0)
    else:
        fp_center = np.zeros(x.shape[1], dtype=float)
        safe_center = np.zeros(x.shape[1], dtype=float)
        bandwidth = 1.0
    score_tail_threshold = float(np.quantile(scores, max(0.0, 1.0 - float(tail_fraction))))
    score_scale = max(float(np.std(scores)), 1e-6)
    return FalsePositiveRiskModel(
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        false_positive_center=fp_center,
        safe_center=safe_center,
        score_tail_threshold=score_tail_threshold,
        score_scale=score_scale,
        bandwidth=bandwidth,
        active=active,
    )


def false_positive_risk(features: np.ndarray, model: FalsePositiveRiskModel) -> np.ndarray:
    """Score similarity to pilot high-latent/low-utility failures."""

    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] != model.feature_mean.shape[0]:
        raise ValueError("features must be 2D and match the risk model")
    if not model.active:
        return np.zeros(x.shape[0], dtype=float)
    z = (x - model.feature_mean[None, :]) / model.feature_scale[None, :]
    dist_fp = np.linalg.norm(z - model.false_positive_center[None, :], axis=1)
    dist_safe = np.linalg.norm(z - model.safe_center[None, :], axis=1)
    sim_fp = np.exp(-0.5 * (dist_fp / model.bandwidth) ** 2)
    sim_safe = np.exp(-0.5 * (dist_safe / model.bandwidth) ** 2)
    latent_score = x[:, 0]
    high_score_factor = 1.0 / (
        1.0 + np.exp(-np.clip((latent_score - model.score_tail_threshold) / model.score_scale, -40.0, 40.0))
    )
    return high_score_factor * sim_fp / np.maximum(sim_fp + sim_safe, 1e-12)


def fit_risk_sensitive_tail_scorer(
    features: np.ndarray,
    utilities: np.ndarray,
    latent_scores: np.ndarray,
    ensemble_size: int = 16,
    beta: float = 1.0,
    gamma: float = 1.0,
    tail_fraction: float = 0.25,
    seed: int = 0,
    ridge: float = 5e-2,
    value_channel: bool = True,
) -> RiskSensitiveTailScorer:
    """Fit the full safe scorer from pilot features and real-utility labels."""

    weights = tail_aware_sample_weights(latent_scores, utilities, tail_fraction=tail_fraction)
    ensemble = fit_bootstrap_calibrated_ensemble(
        features,
        utilities,
        sample_weights=weights,
        ensemble_size=ensemble_size,
        seed=seed,
        ridge=ridge,
    )
    risk_model = fit_false_positive_risk_model(
        features,
        latent_scores,
        utilities,
        tail_fraction=tail_fraction,
    )
    return RiskSensitiveTailScorer(
        ensemble=ensemble,
        risk_model=risk_model,
        beta=float(beta),
        gamma=float(gamma),
        tail_fraction=float(tail_fraction),
        value_channel=bool(value_channel),
    )


def apply_risk_sensitive_tail_score(
    features: np.ndarray,
    scorer: RiskSensitiveTailScorer,
    beta: float | None = None,
    gamma: float | None = None,
) -> np.ndarray:
    """Apply ``mu - beta*sigma - gamma*false_positive_risk`` to eval features."""

    mu, sigma = apply_bootstrap_calibrated_ensemble(features, scorer.ensemble)
    risk = false_positive_risk(features, scorer.risk_model)
    beta_val = scorer.beta if beta is None else float(beta)
    gamma_val = scorer.gamma if gamma is None else float(gamma)
    return mu - beta_val * sigma - gamma_val * risk
