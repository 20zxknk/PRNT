"""Sanity checks on the upstream jackdaw engine that PRNT relies on.

Covers seed determinism, side-effect-free score previews (the basis of leak-free
`play_previews`), action-mask legality, and the free-move anti-loop cap.
"""

from __future__ import annotations

import numpy as np
from jackdaw.core import Game
from jackdaw.engine.actions import PlayHand, SelectBlind
from jackdaw.env import (
    ActionType,
    BalatroEnvironment,
    BalatroVectorEnv,
    DirectAdapter,
    FactoredAction,
)

from prnt.seeds import DEV_500


def test_deterministic_seed_replay() -> None:
    """Two runs with the same seed and action sequence must produce identical states & scores."""
    seed = DEV_500[0]
    g1 = Game.new("b_red", stake=1, seed=seed)
    g2 = Game.new("b_red", stake=1, seed=seed)

    g1.step(SelectBlind())
    g2.step(SelectBlind())

    assert [(c.front, c.suit, c.rank) for c in g1.hand] == [
        (c.front, c.suit, c.rank) for c in g2.hand
    ]

    play = PlayHand(card_indices=(0, 1, 2, 3, 4))
    g1.step(play)
    g2.step(play)

    assert g1.chips == g2.chips
    assert g1.hands_left == g2.hands_left
    assert g1.state_hash() == g2.state_hash()


def test_preview_play_bounds_do_not_mutate_state() -> None:
    """preview_play with rolls='low'/'high' must leave RNG & state hash completely untouched."""
    seed = DEV_500[1]
    g = Game.new("b_red", stake=1, seed=seed)
    g.step(SelectBlind())

    before_hash = g.state_hash()
    low = g.preview_play((0, 1, 2, 3, 4), rolls="low")
    high = g.preview_play((0, 1, 2, 3, 4), rolls="high")
    after_hash = g.state_hash()

    assert before_hash == after_hash
    assert 0 <= low.total <= high.total

    # Playing the exact same cards must land within [low.total, high.total]
    g.step(PlayHand(card_indices=(0, 1, 2, 3, 4)))
    assert g.last_score is not None
    assert low.total <= g.last_score.total <= high.total


def test_balatro_environment_random_rollout() -> None:
    """Smoke test BalatroEnvironment entity obs + factored action masks through a full episode."""
    rng = np.random.default_rng(42)
    env = BalatroEnvironment(adapter_factory=DirectAdapter)
    obs, mask, info = env.reset(seed=DEV_500[2])

    assert obs.global_context.shape == (235,)
    assert obs.global_context.dtype == np.float32
    assert mask.type_mask.shape == (23,)
    assert bool(mask.type_mask.any())

    steps = 0
    terminated = False
    truncated = False
    while not (terminated or truncated) and steps < 500:
        legal_types = np.flatnonzero(mask.type_mask)
        act_type = int(rng.choice(legal_types))

        card_target = None
        entity_target = None

        if act_type in (0, 1):  # PlayHand / Discard
            legal_cards = np.flatnonzero(mask.card_mask)
            lo = max(1, int(mask.min_card_select))
            hi = min(len(legal_cards), max(lo, int(mask.max_card_select)))
            k = int(rng.integers(lo, hi + 1))
            chosen = list(rng.choice(legal_cards, size=k, replace=False))
            if mask.forced_card is not None and mask.forced_card not in chosen:
                chosen[0] = int(mask.forced_card)
            card_target = tuple(sorted(int(c) for c in chosen))
        elif act_type in mask.entity_masks:
            ent_mask = mask.entity_masks[act_type]
            legal_ents = np.flatnonzero(ent_mask)
            if len(legal_ents) > 0:
                entity_target = int(rng.choice(legal_ents))

        action = FactoredAction(
            action_type=act_type,
            card_target=card_target,
            entity_target=entity_target,
        )
        obs, terminated, truncated, mask, info = env.step(action)
        steps += 1

    assert steps > 0


def test_vector_env_steps_cleanly() -> None:
    """Verify Rust BalatroVectorEnv resets and steps with valid action masks."""
    rng = np.random.default_rng(123)
    vec = BalatroVectorEnv(
        num_envs=8,
        back_keys=["b_red"],
        stakes=[1],
        num_threads=2,
        copy=False,
        max_free_moves=4,
    )
    try:
        obs, info = vec.reset(seed=0)
        assert obs["global"].shape == (8, 235)
        assert obs["hand_card"].shape[0] == 8
        assert obs["joker"].shape[0] == 8
        done = np.zeros(8, dtype=bool)
        for _ in range(50):
            masks = vec.action_masks()
            assert masks.shape[0] == 8
            # Active (non-done) envs must have legal moves; done envs autoreset on step.
            assert bool(masks[~done].any(axis=1).all())
            scores = rng.random(masks.shape, dtype=np.float32)
            scores[~masks] = -1.0
            actions = np.argmax(scores, axis=1)
            obs, rewards, terminated, truncated, info = vec.step(actions)
            done = terminated | truncated
            assert obs["global"].shape == (8, 235)
            assert rewards.shape == (8,)
    finally:
        vec.close()


def test_free_move_anti_loop_cap() -> None:
    """Free actions (Sort/Swap) must mask out once max_free_moves is exhausted."""
    env = BalatroEnvironment(
        adapter_factory=DirectAdapter,
        back_keys=["b_red"],
        stakes=[1],
        max_free_moves=2,
    )
    obs, mask, _ = env.reset(seed=DEV_500[3])
    # Enter Blind 1
    obs, _, _, mask, _ = env.step(FactoredAction(action_type=ActionType.SelectBlind))
    assert mask.type_mask[ActionType.SortHandSuit]

    # Exhaust the 2 allowed free moves
    obs, _, _, mask, _ = env.step(FactoredAction(action_type=ActionType.SortHandSuit))
    obs, _, _, mask, _ = env.step(FactoredAction(action_type=ActionType.SortHandRank))
    assert not mask.type_mask[ActionType.SortHandSuit]
    assert not mask.type_mask[ActionType.SortHandRank]
    assert not mask.type_mask[ActionType.SwapHandLeft]
    assert not mask.type_mask[ActionType.SwapJokersLeft]
