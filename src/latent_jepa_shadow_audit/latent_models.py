"""Small learned JEPA-style latent encoder and predictor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def action_features(actions: np.ndarray) -> np.ndarray:
    arr = np.asarray(actions, dtype=float)
    flat = arr.reshape(arr.shape[0], -1)
    total = np.sum(arr, axis=1)
    energy = np.mean(np.sum(arr**2, axis=2), axis=1, keepdims=True)
    return np.c_[flat, total, energy]


@dataclass
class LearnedJEPAMetadata:
    model_family: str = "JEPA-style"
    objective: str = "joint_embedding_prediction"
    reconstructs_raw_state: bool = False
    main_score: str = "negative_target_embedding_energy"
    target_encoder: str = "fixed_predictive_target_embedding"
    nonlinear_encoder: bool = False


class LinearJEPAModel:
    """A tiny NumPy joint-embedding predictive model.

    The model learns an online encoder ``phi(o_t)`` and action-conditioned
    predictor ``P(phi(o_t), a_1:H)`` to match a target future embedding
    ``phi_target(o_{t+H})``. It never reconstructs raw observations or states.
    """

    def __init__(
        self,
        obs_dim: int,
        action_feat_dim: int,
        latent_dim: int = 4,
        seed: int = 0,
        target_projection: np.ndarray | None = None,
    ):
        rng = np.random.default_rng(seed)
        self.obs_dim = int(obs_dim)
        self.action_feat_dim = int(action_feat_dim)
        self.latent_dim = int(latent_dim)
        self.w_phi = rng.normal(0.0, 0.12, size=(self.obs_dim, self.latent_dim))
        self.b_phi = np.zeros(self.latent_dim, dtype=float)
        self.w_pred = rng.normal(0.0, 0.10, size=(self.latent_dim + self.action_feat_dim, self.latent_dim))
        self.b_pred = np.zeros(self.latent_dim, dtype=float)
        if target_projection is None:
            self.w_target = np.zeros((self.obs_dim, self.latent_dim), dtype=float)
            if self.obs_dim >= 1 and self.latent_dim >= 1:
                self.w_target[0, 0] = 1.0
            if self.obs_dim >= 2 and self.latent_dim >= 2:
                self.w_target[1, 1] = 0.8
            if self.obs_dim >= 3 and self.latent_dim >= 3:
                self.w_target[2, 2] = 2.0
            if self.obs_dim >= 4 and self.latent_dim >= 4:
                self.w_target[3, 3] = 0.25
        else:
            projection = np.asarray(target_projection, dtype=float)
            if projection.shape != (self.obs_dim, self.latent_dim):
                raise ValueError("target_projection must have shape (obs_dim, latent_dim)")
            self.w_target = projection.copy()
        self.b_target = np.zeros(self.latent_dim, dtype=float)
        self.metadata = LearnedJEPAMetadata()

    def phi(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=float) @ self.w_phi + self.b_phi

    def phi_target(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=float) @ self.w_target + self.b_target

    def predict_latent(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        z = self.phi(obs)
        a_feat = action_features(actions)
        design = np.c_[z, a_feat]
        return design @ self.w_pred + self.b_pred

    def loss(self, obs: np.ndarray, actions: np.ndarray, future_obs: np.ndarray) -> float:
        pred = self.predict_latent(obs, actions)
        target = self.phi_target(future_obs)
        return float(np.mean((pred - target) ** 2))

    def train(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        future_obs: np.ndarray,
        epochs: int = 120,
        lr: float = 0.03,
        batch_size: int = 128,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        rng = np.random.default_rng(seed)
        x = np.asarray(obs, dtype=float)
        a = np.asarray(actions, dtype=float)
        y = self.phi_target(future_obs)
        a_feat_full = action_features(a)
        n = x.shape[0]
        history: list[dict[str, float]] = []
        for epoch in range(int(epochs) + 1):
            if epoch % max(1, int(epochs) // 12) == 0 or epoch == int(epochs):
                history.append({"epoch": float(epoch), "loss": self.loss(x, a, future_obs)})
            if epoch == int(epochs):
                break
            order = rng.permutation(n)
            for start in range(0, n, int(batch_size)):
                idx = order[start : start + int(batch_size)]
                xb = x[idx]
                ab = a_feat_full[idx]
                target = y[idx]

                z = xb @ self.w_phi + self.b_phi
                design = np.c_[z, ab]
                pred = design @ self.w_pred + self.b_pred
                err = (pred - target) * (2.0 / max(1, idx.size))

                grad_w_pred = design.T @ err
                grad_b_pred = np.sum(err, axis=0)
                grad_design = err @ self.w_pred.T
                grad_z = grad_design[:, : self.latent_dim]
                grad_w_phi = xb.T @ grad_z
                grad_b_phi = np.sum(grad_z, axis=0)

                self.w_pred -= lr * grad_w_pred
                self.b_pred -= lr * grad_b_pred
                self.w_phi -= lr * grad_w_phi
                self.b_phi -= lr * grad_b_phi
        return history

    def latent_scores(self, obs: np.ndarray, actions: np.ndarray, goal_obs: np.ndarray) -> np.ndarray:
        pred = self.predict_latent(obs, actions)
        goal = self.phi_target(np.asarray(goal_obs, dtype=float).reshape(1, -1))[0]
        energy = np.sum((pred - goal[None, :]) ** 2, axis=1)
        return -energy


class NonlinearMLPJEPAModel:
    """A small NumPy MLP joint-embedding predictive model.

    The online encoder has one tanh hidden layer. The target encoder is fixed,
    and the objective is purely latent prediction of the target future
    embedding, with no raw observation reconstruction loss.
    """

    def __init__(
        self,
        obs_dim: int,
        action_feat_dim: int,
        latent_dim: int = 4,
        hidden_dim: int = 16,
        seed: int = 0,
        target_projection: np.ndarray | None = None,
    ):
        rng = np.random.default_rng(seed)
        self.obs_dim = int(obs_dim)
        self.action_feat_dim = int(action_feat_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.w_hidden = rng.normal(0.0, 0.10, size=(self.obs_dim, self.hidden_dim))
        self.b_hidden = np.zeros(self.hidden_dim, dtype=float)
        self.w_phi = rng.normal(0.0, 0.12, size=(self.hidden_dim, self.latent_dim))
        self.b_phi = np.zeros(self.latent_dim, dtype=float)
        self.w_pred = rng.normal(0.0, 0.10, size=(self.latent_dim + self.action_feat_dim, self.latent_dim))
        self.b_pred = np.zeros(self.latent_dim, dtype=float)
        if target_projection is None:
            self.w_target = np.zeros((self.obs_dim, self.latent_dim), dtype=float)
            for idx in range(min(self.obs_dim, self.latent_dim)):
                self.w_target[idx, idx] = 1.0
        else:
            projection = np.asarray(target_projection, dtype=float)
            if projection.shape != (self.obs_dim, self.latent_dim):
                raise ValueError("target_projection must have shape (obs_dim, latent_dim)")
            self.w_target = projection.copy()
        self.b_target = np.zeros(self.latent_dim, dtype=float)
        self.metadata = LearnedJEPAMetadata(model_family="MLP JEPA-style", nonlinear_encoder=True)

    def _hidden(self, obs: np.ndarray) -> np.ndarray:
        return np.tanh(np.asarray(obs, dtype=float) @ self.w_hidden + self.b_hidden)

    def phi(self, obs: np.ndarray) -> np.ndarray:
        return self._hidden(obs) @ self.w_phi + self.b_phi

    def phi_target(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=float) @ self.w_target + self.b_target

    def predict_latent(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        z = self.phi(obs)
        a_feat = action_features(actions)
        design = np.c_[z, a_feat]
        return design @ self.w_pred + self.b_pred

    def loss(self, obs: np.ndarray, actions: np.ndarray, future_obs: np.ndarray) -> float:
        pred = self.predict_latent(obs, actions)
        target = self.phi_target(future_obs)
        return float(np.mean((pred - target) ** 2))

    def train(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        future_obs: np.ndarray,
        epochs: int = 120,
        lr: float = 0.02,
        batch_size: int = 128,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        rng = np.random.default_rng(seed)
        x = np.asarray(obs, dtype=float)
        a = np.asarray(actions, dtype=float)
        y = self.phi_target(future_obs)
        a_feat_full = action_features(a)
        n = x.shape[0]
        history: list[dict[str, float]] = []
        for epoch in range(int(epochs) + 1):
            if epoch % max(1, int(epochs) // 12) == 0 or epoch == int(epochs):
                history.append({"epoch": float(epoch), "loss": self.loss(x, a, future_obs)})
            if epoch == int(epochs):
                break
            order = rng.permutation(n)
            for start in range(0, n, int(batch_size)):
                idx = order[start : start + int(batch_size)]
                xb = x[idx]
                ab = a_feat_full[idx]
                target = y[idx]

                hidden = np.tanh(xb @ self.w_hidden + self.b_hidden)
                z = hidden @ self.w_phi + self.b_phi
                design = np.c_[z, ab]
                pred = design @ self.w_pred + self.b_pred
                err = np.clip((pred - target) * (2.0 / max(1, idx.size)), -5.0, 5.0)

                grad_w_pred = design.T @ err
                grad_b_pred = np.sum(err, axis=0)
                grad_design = err @ self.w_pred.T
                grad_z = grad_design[:, : self.latent_dim]
                grad_w_phi = hidden.T @ grad_z
                grad_b_phi = np.sum(grad_z, axis=0)
                grad_hidden = grad_z @ self.w_phi.T
                grad_pre_hidden = grad_hidden * (1.0 - hidden**2)
                grad_w_hidden = xb.T @ grad_pre_hidden
                grad_b_hidden = np.sum(grad_pre_hidden, axis=0)

                self.w_pred -= lr * grad_w_pred
                self.b_pred -= lr * grad_b_pred
                self.w_phi -= lr * grad_w_phi
                self.b_phi -= lr * grad_b_phi
                self.w_hidden -= lr * grad_w_hidden
                self.b_hidden -= lr * grad_b_hidden
        return history

    def latent_scores(self, obs: np.ndarray, actions: np.ndarray, goal_obs: np.ndarray) -> np.ndarray:
        pred = self.predict_latent(obs, actions)
        goal = self.phi_target(np.asarray(goal_obs, dtype=float).reshape(1, -1))[0]
        energy = np.sum((pred - goal[None, :]) ** 2, axis=1)
        return -energy
