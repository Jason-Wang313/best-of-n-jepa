"""CPU-first toy environments for latent representation-space planning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToyState:
    x: float
    y: float
    mode: int
    proxy_bias: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, float(self.mode), self.proxy_bias], dtype=float)


class LatentPointEnv:
    """A low-dimensional control task with hidden physical modes and a decoy.

    The observation exposes position and visual/semantic proxy features. The
    hidden ``mode`` changes the true dynamics but is absent from the default
    observation, creating a representation bottleneck for latent planning.
    """

    goal = np.array([1.0, 1.0], dtype=float)
    decoy = np.array([1.0, -1.0], dtype=float)

    def __init__(self, horizon: int = 6):
        self.horizon = int(horizon)

    def mode_mobility(self, mode: int) -> float:
        return {0: 1.0, 1: 0.52, 2: 0.82}.get(int(mode), 0.7)

    def mode_drift(self, mode: int, action: np.ndarray) -> np.ndarray:
        if int(mode) == 2:
            return np.array([0.05 * action[1], -0.10 * abs(action[0])], dtype=float)
        if int(mode) == 1:
            return np.array([-0.02 * abs(action[0]), 0.0], dtype=float)
        return np.zeros(2, dtype=float)

    def affinity(self, pos: np.ndarray, target: np.ndarray, scale: float = 0.20) -> float:
        return float(np.exp(-np.sum((pos - target) ** 2) / scale))

    def observe(self, state: ToyState | np.ndarray, include_hidden: bool = False) -> np.ndarray:
        arr = state.as_array() if isinstance(state, ToyState) else np.asarray(state, dtype=float)
        pos = arr[:2]
        mode = int(round(float(arr[2])))
        proxy_bias = float(arr[3]) if arr.size > 3 else 0.0
        decoy_proxy = self.affinity(pos, self.decoy, scale=0.25) + proxy_bias
        goal_proxy = self.affinity(pos, self.goal, scale=0.25)
        obs = [pos[0], pos[1], decoy_proxy, goal_proxy]
        if include_hidden:
            obs.append(mode / 2.0)
        return np.array(obs, dtype=float)

    def goal_observation(self, include_hidden: bool = False) -> np.ndarray:
        state = ToyState(float(self.goal[0]), float(self.goal[1]), 0, 0.0)
        return self.observe(state, include_hidden=include_hidden)

    def rollout(
        self,
        state: ToyState | np.ndarray,
        actions: np.ndarray,
        assumed_mode: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return final state array and the visited 2D path."""

        arr = state.as_array() if isinstance(state, ToyState) else np.asarray(state, dtype=float)
        mode = int(round(float(arr[2]))) if assumed_mode is None else int(assumed_mode)
        pos = arr[:2].astype(float).copy()
        path = [pos.copy()]
        for action in np.asarray(actions, dtype=float):
            clipped = np.clip(action, -0.65, 0.65)
            pos = pos + self.mode_mobility(mode) * clipped + self.mode_drift(mode, clipped)
            path.append(pos.copy())
        final = np.array([pos[0], pos[1], float(arr[2]), float(arr[3])], dtype=float)
        return final, np.asarray(path, dtype=float)

    def real_utility(self, state: ToyState | np.ndarray, actions: np.ndarray) -> float:
        final, path = self.rollout(state, actions, assumed_mode=None)
        pos = final[:2]
        dist_goal = float(np.linalg.norm(pos - self.goal))
        dist_to_decoy = np.linalg.norm(path - self.decoy[None, :], axis=1)
        hazard = float(np.maximum(0.0, 0.38 - np.min(dist_to_decoy)) ** 2)
        energy = float(np.mean(np.sum(np.asarray(actions, dtype=float) ** 2, axis=1)))
        mode = int(round(float(final[2])))
        slip_penalty = 0.15 * energy if mode == 2 else 0.0
        return float(1.5 - dist_goal - 8.0 * hazard - 0.08 * energy - slip_penalty)

    def predicted_position(self, state: ToyState | np.ndarray, actions: np.ndarray, assumed_mode: int) -> np.ndarray:
        final, _ = self.rollout(state, actions, assumed_mode=assumed_mode)
        return final[:2]

    def sample_states(self, count: int, seed: int) -> list[ToyState]:
        rng = np.random.default_rng(seed)
        states: list[ToyState] = []
        for _ in range(int(count)):
            x = float(rng.uniform(-0.95, -0.45))
            y = float(rng.uniform(-0.45, 0.15))
            mode = int(rng.choice([0, 1, 2], p=[0.35, 0.40, 0.25]))
            proxy_bias = float(rng.normal(0.0, 0.025))
            states.append(ToyState(x, y, mode, proxy_bias))
        return states

    def sample_action_sequences(
        self,
        state: ToyState | np.ndarray,
        candidates: int,
        seed: int,
        include_decoys: bool = True,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        arr = state.as_array() if isinstance(state, ToyState) else np.asarray(state, dtype=float)
        pos = arr[:2]
        out = np.empty((int(candidates), self.horizon, 2), dtype=float)
        for i in range(int(candidates)):
            u = rng.random()
            if include_decoys and u < 0.34:
                target = self.decoy + rng.normal(0.0, 0.10, size=2)
                mobility_guess = 1.0
            elif u < 0.78:
                target = self.goal + rng.normal(0.0, 0.16, size=2)
                mobility_guess = 0.85
            else:
                target = rng.uniform(-1.2, 1.4, size=2)
                mobility_guess = 0.75
            total = (target - pos) / max(mobility_guess, 0.1)
            base = total / self.horizon
            noise = rng.normal(0.0, 0.12, size=(self.horizon, 2))
            out[i] = np.clip(base[None, :] + noise, -0.65, 0.65)
        return out

    def make_dataset(
        self,
        states: int,
        candidates: int,
        seed: int,
        include_hidden_obs: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return observations, action tensors, future observations, utilities."""

        obs_rows = []
        action_rows = []
        future_rows = []
        utilities = []
        for state_idx, state in enumerate(self.sample_states(states, seed)):
            actions = self.sample_action_sequences(state, candidates, seed + 31 * state_idx)
            for action_seq in actions:
                final, _ = self.rollout(state, action_seq)
                obs_rows.append(self.observe(state, include_hidden=include_hidden_obs))
                action_rows.append(action_seq)
                future_rows.append(self.observe(final, include_hidden=include_hidden_obs))
                utilities.append(self.real_utility(state, action_seq))
        return (
            np.asarray(obs_rows, dtype=float),
            np.asarray(action_rows, dtype=float),
            np.asarray(future_rows, dtype=float),
            np.asarray(utilities, dtype=float),
        )
