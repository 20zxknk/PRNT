"""AlphaDefect-inspired Saved-State Late-Ante Boss Practice buffer (`[p(1-p)]^3` priority).

Captures late-ante (Antes 5–8) blind-start and shop-start game snapshots during full-run
rollouts and replays them with freshly resampled hidden deck order & future RNG (`resample_seed`)
so the agent drills high-leverage endgame decisions without memorization or information leaks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SavedState:
    """One saved late-ante state with online Beta win-rate tracking."""

    state_id: int
    snapshot_json: str
    ante: int
    is_boss: bool
    is_shop: bool
    alpha: float  # Beta posterior successes (initialized from critic value proxy)
    beta: float  # Beta posterior failures
    replays: int = 0

    @property
    def win_prob(self) -> float:
        return self.alpha / max(1e-6, self.alpha + self.beta)

    @property
    def priority(self) -> float:
        p = self.win_prob
        # AlphaDefect Section 2.4: [p(1-p)]^3 focuses practice on 50/50 frontier fights.
        return float((p * (1.0 - p)) ** 3) + 1e-4


def value_to_win_prob(v_hat: float, *, reward_mode: str = "milestone") -> float:
    """Convert critic expected return into an initial win-probability proxy in [0.05, 0.95]."""
    if reward_mode == "win_only":
        return float(np.clip(v_hat, 0.05, 0.95))
    # Under Milestone rewards from Antes 5–8, terminal losses sit near ~0.0–0.8 while
    # winning trajectories earn ~4.2–5.5 remaining return (+4.0 win + remaining blinds).
    return float(np.clip((v_hat - 0.5) / 4.2, 0.05, 0.95))


class BossPracticeBuffer:
    """Priority replay buffer of late-ante snapshots weighted by `[p(1-p)]^3`."""

    def __init__(
        self,
        *,
        capacity: int = 4096,
        min_ante: int = 5,
        max_replays: int = 12,
        prior_strength: float = 2.0,
        boss_boost: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.min_ante = int(min_ante)
        self.max_replays = max(1, int(max_replays))
        self.prior_strength = float(prior_strength)
        self.boss_boost = float(boss_boost)
        self._rng = np.random.default_rng(seed)

        self._entries: list[SavedState] = []
        self._id_to_idx: dict[int, int] = {}
        self._next_id: int = 1
        self._total_added: int = 0
        self._total_sampled: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def total_added(self) -> int:
        return self._total_added

    @property
    def total_sampled(self) -> int:
        return self._total_sampled

    def add(
        self,
        snapshot_json: str,
        *,
        ante: int,
        is_boss: bool,
        is_shop: bool,
        p_init: float,
    ) -> int:
        """Insert a late-ante snapshot, evicting the oldest entry if full."""
        p = float(np.clip(p_init, 0.05, 0.95))
        sid = self._next_id
        self._next_id += 1
        entry = SavedState(
            state_id=sid,
            snapshot_json=snapshot_json,
            ante=int(ante),
            is_boss=bool(is_boss),
            is_shop=bool(is_shop),
            alpha=self.prior_strength * p,
            beta=self.prior_strength * (1.0 - p),
        )

        if len(self._entries) >= self.capacity:
            # Evict oldest entry (index 0) so the buffer always tracks the current policy.
            evicted = self._entries.pop(0)
            self._id_to_idx.pop(evicted.state_id, None)
            # Rebuild index map cleanly after pop(0) — capacity <= 4096 is fast.
            self._id_to_idx = {e.state_id: i for i, e in enumerate(self._entries)}

        self._id_to_idx[sid] = len(self._entries)
        self._entries.append(entry)
        self._total_added += 1
        return sid

    def sample(self) -> SavedState | None:
        """Sample a saved state proportional to `[p(1-p)]^3` (with mild Boss Blind boost)."""
        if not self._entries:
            return None
        weights = np.empty(len(self._entries), dtype=np.float64)
        for i, e in enumerate(self._entries):
            w = e.priority
            if e.is_boss and not e.is_shop:
                w *= self.boss_boost
            weights[i] = w
        total = float(weights.sum())
        if total <= 0.0 or not np.isfinite(total):
            idx = int(self._rng.integers(0, len(self._entries)))
        else:
            probs = weights / total
            idx = int(self._rng.choice(len(self._entries), p=probs))
        self._total_sampled += 1
        return self._entries[idx]

    def record_outcome(self, state_id: int, won: bool) -> None:
        """Update empirical win probability of `state_id` and retire stale over-replayed states."""
        idx = self._id_to_idx.get(state_id)
        if idx is None:
            return
        entry = self._entries[idx]
        if won:
            entry.alpha += 1.0
        else:
            entry.beta += 1.0
        entry.replays += 1
        if entry.replays >= self.max_replays:
            self._remove_at(idx)

    def _remove_at(self, idx: int) -> None:
        last_idx = len(self._entries) - 1
        removed = self._entries[idx]
        self._id_to_idx.pop(removed.state_id, None)
        if idx != last_idx:
            moved = self._entries[last_idx]
            self._entries[idx] = moved
            self._id_to_idx[moved.state_id] = idx
        self._entries.pop()

    def stats(self) -> dict[str, float]:
        if not self._entries:
            return {
                "bp_size": 0.0,
                "bp_mean_ante": 0.0,
                "bp_mean_p": 0.0,
            }
        return {
            "bp_size": float(len(self._entries)),
            "bp_mean_ante": float(np.mean([e.ante for e in self._entries])),
            "bp_mean_p": float(np.mean([e.win_prob for e in self._entries])),
        }
