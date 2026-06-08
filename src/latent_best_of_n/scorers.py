"""Latent and baseline scorers for candidate action sequences."""

from __future__ import annotations

import numpy as np

from latent_best_of_n.diagnostics import top_tail_mask
from latent_best_of_n.encoders import CONTROLLED_ENCODERS
from latent_best_of_n.envs import LatentPointEnv, ToyState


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
