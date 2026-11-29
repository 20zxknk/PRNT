"""Clean Python wrapper around the Rust zero-copy `prnt._fast` vectorized environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prnt import _fast

HAND_WINDOW: int = _fast.HAND_WINDOW
NUM_SUBSETS: int = _fast.NUM_SUBSETS
ACTION_DIM: int = _fast.ACTION_DIM
MAX_TOKENS: int = _fast.MAX_TOKENS
D_GLOBAL: int = _fast.D_GLOBAL
D_TOKEN: int = _fast.D_TOKEN
D_PREVIEW: int = _fast.D_PREVIEW
D_CONTENT: int = _fast.D_CONTENT
CONTENT_ROWS: int = _fast.CONTENT_ROWS


def load_content_table() -> np.ndarray:
    """Return static center content table of shape `(CONTENT_ROWS, D_CONTENT)` float32."""
    flat, rows, cols = _fast.get_content_table()
    return np.asarray(flat, dtype=np.float32).reshape(rows, cols)


def load_subset_table() -> tuple[np.ndarray, np.ndarray]:
    """Return `(membership, lengths)` of shapes `(637, 10)` float32 and `(637,)` uint8."""
    flat, lens = _fast.get_subset_table()
    mat = np.asarray(flat, dtype=np.float32).reshape(NUM_SUBSETS, HAND_WINDOW)
    return mat, np.frombuffer(lens, dtype=np.uint8).copy()


@dataclass(frozen=True)
class StepBatch:
    """Zero-copy views over the current batch buffers written directly by Rust."""

    global_feats: np.ndarray  # (N, D_GLOBAL) float32
    tok_valid: np.ndarray  # (N, 54) bool
    tok_kind: np.ndarray  # (N, 54) int16
    tok_center: np.ndarray  # (N, 54) int16
    tok_slot: np.ndarray  # (N, 54) int16
    tok_feats: np.ndarray  # (N, 54, 32) float32
    play_previews: np.ndarray  # (N, 637, 16) float32
    action_mask: np.ndarray  # (N, 1377) bool
    is_macro: np.ndarray  # (N,) bool
    rewards: np.ndarray  # (N,) float32
    terminated: np.ndarray  # (N,) bool
    truncated: np.ndarray  # (N,) bool
    ep_won: np.ndarray  # (N,) bool
    ep_ante: np.ndarray  # (N,) float32
    ep_rounds: np.ndarray  # (N,) float32


class FastBalatroVecEnv:
    """Pre-allocated zero-copy vectorized Balatro environment backed by Rust (`jackdaw-core`)."""

    def __init__(
        self,
        num_envs: int,
        *,
        back_keys: list[str] | None = None,
        stakes: list[int] | None = None,
        seed: int = 0,
        num_threads: int = 4,
        max_steps: int = 2500,
        max_free_moves: int = 6,
        reward_mode: str = "milestone",
        zero_previews: bool = False,
        auto_reset: bool = True,
        endless: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self._env = _fast.FastVecEnv(
            num_envs,
            back_keys=back_keys,
            stakes=stakes,
            seed=seed,
            num_threads=num_threads,
            max_steps=max_steps,
            max_free_moves=max_free_moves,
            reward_mode=reward_mode,
            zero_previews=zero_previews,
            auto_reset=auto_reset,
            endless=endless,
        )

        # Pre-allocate contiguous buffers once; Rust writes directly into these memory blocks.
        self.global_feats = np.zeros((num_envs, D_GLOBAL), dtype=np.float32)
        self.tok_valid = np.zeros((num_envs, MAX_TOKENS), dtype=np.bool_)
        self.tok_kind = np.zeros((num_envs, MAX_TOKENS), dtype=np.int16)
        self.tok_center = np.zeros((num_envs, MAX_TOKENS), dtype=np.int16)
        self.tok_slot = np.full((num_envs, MAX_TOKENS), -1, dtype=np.int16)
        self.tok_feats = np.zeros((num_envs, MAX_TOKENS, D_TOKEN), dtype=np.float32)
        self.play_previews = np.zeros((num_envs, NUM_SUBSETS, D_PREVIEW), dtype=np.float32)
        self.action_mask = np.zeros((num_envs, ACTION_DIM), dtype=np.bool_)
        self.is_macro = np.zeros((num_envs,), dtype=np.bool_)

        self.rewards = np.zeros((num_envs,), dtype=np.float32)
        self.terminated = np.zeros((num_envs,), dtype=np.bool_)
        self.truncated = np.zeros((num_envs,), dtype=np.bool_)
        self.ep_won = np.zeros((num_envs,), dtype=np.bool_)
        self.ep_ante = np.zeros((num_envs,), dtype=np.float32)
        self.ep_rounds = np.zeros((num_envs,), dtype=np.float32)

        self._batch = StepBatch(
            global_feats=self.global_feats,
            tok_valid=self.tok_valid,
            tok_kind=self.tok_kind,
            tok_center=self.tok_center,
            tok_slot=self.tok_slot,
            tok_feats=self.tok_feats,
            play_previews=self.play_previews,
            action_mask=self.action_mask,
            is_macro=self.is_macro,
            rewards=self.rewards,
            terminated=self.terminated,
            truncated=self.truncated,
            ep_won=self.ep_won,
            ep_ante=self.ep_ante,
            ep_rounds=self.ep_rounds,
        )

    def reset(self, seeds: list[str] | None = None) -> StepBatch:
        self.rewards.fill(0.0)
        self.terminated.fill(False)
        self.truncated.fill(False)
        self.ep_won.fill(False)
        self.ep_ante.fill(1.0)
        self.ep_rounds.fill(0.0)
        self._env.reset_into(
            self.global_feats,
            self.tok_valid.view(np.uint8),
            self.tok_kind,
            self.tok_center,
            self.tok_slot,
            self.tok_feats,
            self.play_previews,
            self.action_mask.view(np.uint8),
            self.is_macro.view(np.uint8),
            seeds,
        )
        return self._batch

    def step(self, actions: np.ndarray) -> StepBatch:
        act_arr = np.ascontiguousarray(actions, dtype=np.int64)
        self._env.step_into(
            act_arr,
            self.global_feats,
            self.tok_valid.view(np.uint8),
            self.tok_kind,
            self.tok_center,
            self.tok_slot,
            self.tok_feats,
            self.play_previews,
            self.action_mask.view(np.uint8),
            self.is_macro.view(np.uint8),
            self.rewards,
            self.terminated.view(np.uint8),
            self.truncated.view(np.uint8),
            self.ep_won.view(np.uint8),
            self.ep_ante,
            self.ep_rounds,
        )
        return self._batch

    def set_zero_previews(self, zero: bool) -> None:
        self._env.set_zero_previews(zero)

    def set_reward_mode(self, mode: str) -> None:
        self._env.set_reward_mode(mode)

    def snapshot_env(self, idx: int) -> str:
        return self._env.snapshot_env(idx)

    def restore_env(self, idx: int, snapshot_json: str, resample_seed: int | None = None) -> None:
        self._env.restore_env(idx, snapshot_json, resample_seed)

    def restore_and_encode(self, idx: int, snapshot_json: str, resample_seed: int) -> None:
        """Restore env `idx` from JSON, resample hidden state, and update batch buffers in place."""
        self._env.restore_env(idx, snapshot_json, None)
        obs = self.resample_and_encode(idx, resample_seed)
        self.global_feats[idx] = obs["global_feats"]
        self.tok_valid[idx] = obs["tok_valid"]
        self.tok_kind[idx] = obs["tok_kind"]
        self.tok_center[idx] = obs["tok_center"]
        self.tok_slot[idx] = obs["tok_slot"]
        self.tok_feats[idx] = obs["tok_feats"]
        self.play_previews[idx] = obs["play_previews"]
        self.action_mask[idx] = obs["action_mask"]
        # global_feats[7] is is_tactical (1.0 in SelectingHand, 0.0 in macro phases).
        self.is_macro[idx] = bool(obs["global_feats"][7] < 0.5)

    def state_hash(self, idx: int) -> str:
        return self._env.state_hash(idx)

    def resample_and_encode(self, idx: int, seed: int) -> dict[str, np.ndarray]:
        """Resample hidden state of env `idx` in place and return a fresh observation copy."""
        g = np.zeros((D_GLOBAL,), dtype=np.float32)
        tv = np.zeros((MAX_TOKENS,), dtype=np.bool_)
        tk = np.zeros((MAX_TOKENS,), dtype=np.int16)
        tc = np.zeros((MAX_TOKENS,), dtype=np.int16)
        ts = np.full((MAX_TOKENS,), -1, dtype=np.int16)
        tf = np.zeros((MAX_TOKENS, D_TOKEN), dtype=np.float32)
        pr = np.zeros((NUM_SUBSETS, D_PREVIEW), dtype=np.float32)
        mk = np.zeros((ACTION_DIM,), dtype=np.bool_)
        self._env.resample_env_into(
            idx,
            seed,
            g,
            tv.view(np.uint8),
            tk,
            tc,
            ts,
            tf,
            pr,
            mk.view(np.uint8),
        )
        return {
            "global_feats": g,
            "tok_valid": tv,
            "tok_kind": tk,
            "tok_center": tc,
            "tok_slot": ts,
            "tok_feats": tf,
            "play_previews": pr,
            "action_mask": mk,
        }
