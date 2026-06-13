"""Controlled latent encoders for representation-distortion ablations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from latent_jepa_shadow_audit.envs import LatentPointEnv, ToyState


@dataclass(frozen=True)
class EncodedGoal:
    vector: np.ndarray


class ControlledEncoder:
    label = "controlled"

    def encode_position(self, env: LatentPointEnv, pos: np.ndarray, mode: int = 0) -> np.ndarray:
        raise NotImplementedError

    def goal(self, env: LatentPointEnv, mode: int = 0) -> EncodedGoal:
        return EncodedGoal(self.encode_position(env, env.goal, mode=mode))


class GoodLatentEncoder(ControlledEncoder):
    label = "good_latent"

    def encode_position(self, env: LatentPointEnv, pos: np.ndarray, mode: int = 0) -> np.ndarray:
        return np.array([pos[0], pos[1], mode / 2.0], dtype=float)


class LossyLatentEncoder(ControlledEncoder):
    label = "lossy_latent"

    def encode_position(self, env: LatentPointEnv, pos: np.ndarray, mode: int = 0) -> np.ndarray:
        return np.array([pos[0], pos[1]], dtype=float)


class ShortcutLatentEncoder(ControlledEncoder):
    label = "shortcut_latent"

    def encode_position(self, env: LatentPointEnv, pos: np.ndarray, mode: int = 0) -> np.ndarray:
        decoy_proxy = env.affinity(pos, env.decoy, scale=0.35)
        return np.array([pos[0], 1.8 * decoy_proxy], dtype=float)

    def goal(self, env: LatentPointEnv, mode: int = 0) -> EncodedGoal:
        # The shortcut latent treats a decoy-like proxy as goal-compatible.
        return EncodedGoal(np.array([env.goal[0], 1.8], dtype=float))


class ValueShapedLatentEncoder(ControlledEncoder):
    label = "value_shaped_latent"

    def encode_position(self, env: LatentPointEnv, pos: np.ndarray, mode: int = 0) -> np.ndarray:
        dist = np.linalg.norm(pos - env.goal)
        decoy = env.affinity(pos, env.decoy, scale=0.15)
        return np.array([-dist - 2.0 * decoy], dtype=float)

    def goal(self, env: LatentPointEnv, mode: int = 0) -> EncodedGoal:
        return EncodedGoal(np.array([0.0], dtype=float))


CONTROLLED_ENCODERS = {
    "good_latent": GoodLatentEncoder(),
    "lossy_latent": LossyLatentEncoder(),
    "shortcut_latent": ShortcutLatentEncoder(),
    "value_shaped_latent": ValueShapedLatentEncoder(),
}


def encode_state_position(env: LatentPointEnv, encoder_name: str, state: ToyState | np.ndarray) -> np.ndarray:
    encoder = CONTROLLED_ENCODERS[encoder_name]
    arr = state.as_array() if isinstance(state, ToyState) else np.asarray(state, dtype=float)
    return encoder.encode_position(env, arr[:2], mode=int(round(float(arr[2]))))
