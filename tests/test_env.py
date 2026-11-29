"""Tests for the Rust zero-copy vectorized environment (`prnt.env.FastBalatroVecEnv`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind

from prnt.env import (
    ACTION_DIM,
    CONTENT_ROWS,
    D_CONTENT,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
    FastBalatroVecEnv,
    load_content_table,
    load_subset_table,
)
from prnt.seeds import DEV_500

ACT_SELECT_BLIND = 1274
ACT_CASH_OUT = 1277
ACT_OPEN_BOOSTER_START = 1299
ACT_PICK_PACK_START = 1303
ACT_SWAP_HAND_RIGHT_0 = 1344
ACT_TARGET_CARD_START = 1359
ACT_CONFIRM_TARGET = 1375
ACT_CANCEL_TARGET = 1376

ALL_15_BACKS = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
]


def test_content_and_subset_tables() -> None:
    content = load_content_table()
    assert content.shape == (CONTENT_ROWS, D_CONTENT)
    assert np.all(content[0] == 0.0)
    assert np.all(np.isfinite(content))
    assert np.any(content[1:] != 0.0)

    membership, lens = load_subset_table()
    assert membership.shape == (NUM_SUBSETS, 10)
    assert lens.shape == (NUM_SUBSETS,)
    assert np.array_equal(membership.sum(axis=1).astype(np.uint8), lens)
    assert int((lens == 1).sum()) == 10
    assert int((lens == 2).sum()) == 45
    assert int((lens == 3).sum()) == 120
    assert int((lens == 4).sum()) == 210
    assert int((lens == 5).sum()) == 252


def test_exact_play_preview_matches_jackdaw_and_zero_toggle() -> None:
    seed = DEV_500[0]
    env = FastBalatroVecEnv(num_envs=1, num_threads=1, max_free_moves=6)
    batch = env.reset(seeds=[seed])
    assert bool(batch.is_macro[0])
    assert bool(batch.action_mask[0, ACT_SELECT_BLIND])

    # Enter Blind 1
    batch = env.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))
    assert not bool(batch.is_macro[0])

    # Compare subset previews directly against jackdaw.core.Game.preview_play(rolls='low')
    ref = Game.new("b_red", stake=1, seed=seed)
    ref.step(SelectBlind())
    membership, _ = load_subset_table()

    play_mask = batch.action_mask[0, :NUM_SUBSETS]
    assert int(play_mask.sum()) == 218  # C(8,1..5) for 8-card Red Deck hand

    checked = 0
    for s_idx in np.flatnonzero(play_mask)[:40]:
        cards = tuple(int(c) for c in np.flatnonzero(membership[s_idx]))
        ref_low = ref.preview_play(cards, rolls="low")
        expected_log = math.log1p(max(0.0, ref_low.total)) / 15.0
        got_log = float(batch.play_previews[0, s_idx, 0])
        assert abs(got_log - expected_log) < 1e-5, (
            f"subset {cards}: expected {expected_log}, got {got_log}"
        )
        checked += 1
    assert checked == 40

    # Toggling zero_previews=True must zero all preview floats on subsequent steps.
    env.set_zero_previews(True)
    batch2 = env.step(np.array([ACT_SWAP_HAND_RIGHT_0], dtype=np.int64))
    assert np.all(batch2.play_previews == 0.0)


def test_resample_hidden_zero_leak_invariant() -> None:
    """obs(s) == obs(resample_hidden(s)) byte-for-byte in BlindSelect and SelectingHand."""
    seed = DEV_500[4]
    env = FastBalatroVecEnv(num_envs=1, num_threads=1)
    batch = env.reset(seeds=[seed])

    # Enter Blind 1 so deck + hand are active.
    batch = env.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))
    before = {
        "global_feats": batch.global_feats[0].copy(),
        "tok_valid": batch.tok_valid[0].copy(),
        "tok_kind": batch.tok_kind[0].copy(),
        "tok_center": batch.tok_center[0].copy(),
        "tok_slot": batch.tok_slot[0].copy(),
        "tok_feats": batch.tok_feats[0].copy(),
        "play_previews": batch.play_previews[0].copy(),
        "action_mask": batch.action_mask[0].copy(),
    }
    hash_before = env.state_hash(0)

    after = env.resample_and_encode(0, seed=999_999)
    hash_after = env.state_hash(0)

    # Hidden state actually changed (shuffled deck + fresh RNG), while public obs is IDENTICAL.
    assert hash_before != hash_after
    for k in before:
        assert np.array_equal(before[k], after[k]), f"Leak detected in {k}!"


def test_anti_loop_visited_order_and_free_move_cap() -> None:
    """Swapping hand cards 0<->1 immediately masks swapping 0<->1 back (no 2-cycle oscillation)."""
    env = FastBalatroVecEnv(num_envs=1, num_threads=1, max_free_moves=3)
    env.reset(seeds=[DEV_500[5]])
    batch = env.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))

    assert bool(batch.action_mask[0, ACT_SWAP_HAND_RIGHT_0])
    # Swap slot 0 <-> 1
    batch = env.step(np.array([ACT_SWAP_HAND_RIGHT_0], dtype=np.int64))
    # Swapping 0 <-> 1 again would revisit the initial order -> must be masked out
    assert not bool(batch.action_mask[0, ACT_SWAP_HAND_RIGHT_0])
    # Other swaps (e.g. 1 <-> 2) remain legal until max_free_moves is reached.
    assert bool(batch.action_mask[0, ACT_SWAP_HAND_RIGHT_0 + 1])


def test_snapshot_and_restore() -> None:
    env = FastBalatroVecEnv(num_envs=1, num_threads=1)
    env.reset(seeds=[DEV_500[6]])
    env.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))
    snap = env.snapshot_env(0)
    h1 = env.state_hash(0)

    # Mutate state by playing a hand, then restore snapshot.
    env.step(np.array([0], dtype=np.int64))
    assert env.state_hash(0) != h1

    env.restore_env(0, snap)
    assert env.state_hash(0) == h1


def test_parallel_rollout_stress_no_nans_or_deadlocks() -> None:
    rng = np.random.default_rng(7)
    n_envs = 16
    env = FastBalatroVecEnv(num_envs=n_envs, num_threads=2, seed=42, max_free_moves=4)
    batch = env.reset()

    assert batch.global_feats.shape == (n_envs, D_GLOBAL)
    assert batch.tok_valid.shape == (n_envs, MAX_TOKENS)
    assert batch.tok_feats.shape == (n_envs, MAX_TOKENS, D_TOKEN)
    assert batch.play_previews.shape == (n_envs, NUM_SUBSETS, D_PREVIEW)
    assert batch.action_mask.shape == (n_envs, ACTION_DIM)

    for _ in range(250):
        masks = batch.action_mask
        assert bool(masks.any(axis=1).all())
        scores = rng.random(masks.shape, dtype=np.float32)
        scores[~masks] = -1.0
        actions = np.argmax(scores, axis=1)
        batch = env.step(actions)
        assert np.all(np.isfinite(batch.global_feats))
        assert np.all(np.isfinite(batch.tok_feats))
        assert np.all(np.isfinite(batch.play_previews))
        assert np.all(np.isfinite(batch.rewards))


def test_target_select_monotonic_add_only_and_no_cancel_loop() -> None:
    """TargetSelect must be add-only (no toggle loop) and allow at most 1 cancel per turn."""
    max_free = 6
    env = FastBalatroVecEnv(num_envs=1, num_threads=1, max_free_moves=max_free, auto_reset=False)
    found_target_select = False

    for seed in DEV_500[:60]:
        batch = env.reset(seeds=[seed])
        batch = env.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))

        # Play highest-preview hands until RoundEval (Blind 1 clear) or GameOver.
        for _ in range(10):
            if bool(batch.action_mask[0, ACT_CASH_OUT]) or bool(batch.terminated[0]):
                break
            play_mask = batch.action_mask[0, :NUM_SUBSETS]
            if not bool(play_mask.any()):
                break
            scores = np.where(play_mask, batch.play_previews[0, :, 0], -1e9)
            batch = env.step(np.array([int(np.argmax(scores))], dtype=np.int64))

        if not bool(batch.action_mask[0, ACT_CASH_OUT]):
            continue

        # Cash out into Shop and try opening available booster packs.
        batch = env.step(np.array([ACT_CASH_OUT], dtype=np.int64))
        shop_snap = env.snapshot_env(0)
        booster_actions = [
            ACT_OPEN_BOOSTER_START + i
            for i in range(4)
            if bool(batch.action_mask[0, ACT_OPEN_BOOSTER_START + i])
        ]

        for b_act in booster_actions:
            env.restore_env(0, shop_snap)
            batch = env.step(np.array([b_act], dtype=np.int64))
            # Arcana / Spectral packs deal hand cards while in PackOpening.
            if not bool(batch.tok_valid[0, :16].any()):
                continue

            pack_snap = env.snapshot_env(0)
            pick_actions = [
                ACT_PICK_PACK_START + i
                for i in range(6)
                if bool(batch.action_mask[0, ACT_PICK_PACK_START + i])
            ]
            for p_act in pick_actions:
                env.restore_env(0, pack_snap)
                batch = env.step(np.array([p_act], dtype=np.int64))
                # Global feature index 6 is the TargetSelect phase indicator.
                if float(batch.global_feats[0, 6]) != 1.0:
                    continue

                found_target_select = True
                free_before = float(batch.global_feats[0, 40])

                # 1) First entry: cancel is legal, and selecting a card masks it out (add-only).
                assert bool(batch.action_mask[0, ACT_CANCEL_TARGET])
                target_legal = np.flatnonzero(
                    batch.action_mask[0, ACT_TARGET_CARD_START : ACT_TARGET_CARD_START + 16]
                )
                assert len(target_legal) > 0
                first_card = int(target_legal[0])
                batch = env.step(np.array([ACT_TARGET_CARD_START + first_card], dtype=np.int64))
                assert float(batch.global_feats[0, 6]) == 1.0
                # Monotonic add-only: already-selected card MUST be masked out (no deselect/toggle).
                assert not bool(batch.action_mask[0, ACT_TARGET_CARD_START + first_card])

                # 2) Cancel once: exits TargetSelect and consumes 1 free move.
                assert bool(batch.action_mask[0, ACT_CANCEL_TARGET])
                batch = env.step(np.array([ACT_CANCEL_TARGET], dtype=np.int64))
                assert float(batch.global_feats[0, 6]) == 0.0
                assert float(batch.global_feats[0, 40]) < free_before

                # 3) Re-enter TargetSelect on the same turn: cancel MUST now be masked out
                batch = env.step(np.array([p_act], dtype=np.int64))
                assert float(batch.global_feats[0, 6]) == 1.0
                assert not bool(batch.action_mask[0, ACT_CANCEL_TARGET])

                # 4) Monotonically select cards until ConfirmTarget is legal, then confirm.
                chosen: set[int] = set()
                for _ in range(5):
                    if bool(batch.action_mask[0, ACT_CONFIRM_TARGET]):
                        break
                    t_legal = np.flatnonzero(
                        batch.action_mask[0, ACT_TARGET_CARD_START : ACT_TARGET_CARD_START + 16]
                    )
                    assert len(t_legal) > 0
                    c_idx = int(t_legal[0])
                    assert c_idx not in chosen
                    chosen.add(c_idx)
                    batch = env.step(np.array([ACT_TARGET_CARD_START + c_idx], dtype=np.int64))
                    for prev_c in chosen:
                        assert not bool(batch.action_mask[0, ACT_TARGET_CARD_START + prev_c])

                assert bool(batch.action_mask[0, ACT_CONFIRM_TARGET])
                batch = env.step(np.array([ACT_CONFIRM_TARGET], dtype=np.int64))
                assert float(batch.global_feats[0, 6]) == 0.0
                # Confirming is a real action -> free-move budget resets to full.
                assert math.isclose(float(batch.global_feats[0, 40]), 1.0, abs_tol=1e-6)
                break
            if found_target_select:
                break
        if found_target_select:
            break

    assert found_target_select, "Expected to reach TargetSelect via an Arcana/Spectral pack"


def test_deck_identity_one_hot_and_zero_leak() -> None:
    """global_feats[:, 256:272] encodes distinct one-hot identity for all 15 vanilla decks."""
    assert D_GLOBAL == 272

    # Explicitly check b_red vs b_plasma produce distinct one-hot bits.
    env_red = FastBalatroVecEnv(num_envs=1, back_keys=["b_red"], num_threads=1, seed=123)
    env_plasma = FastBalatroVecEnv(num_envs=1, back_keys=["b_plasma"], num_threads=1, seed=123)
    red_bits = env_red.reset(seeds=[DEV_500[0]]).global_feats[0, 256:272].copy()
    plasma_bits = env_plasma.reset(seeds=[DEV_500[0]]).global_feats[0, 256:272].copy()
    assert float(red_bits.sum()) == 1.0
    assert float(plasma_bits.sum()) == 1.0
    assert float(red_bits[0]) == 1.0
    assert float(plasma_bits[13]) == 1.0
    assert not np.array_equal(red_bits, plasma_bits)

    # Check all 15 vanilla decks map to the 15 distinct one-hot slots [256..271], fallback [271]=0.
    rows = []
    for back in ALL_15_BACKS:
        env = FastBalatroVecEnv(num_envs=1, back_keys=[back], num_threads=1, seed=7)
        rows.append(env.reset(seeds=[DEV_500[0]]).global_feats[0, 256:272].copy())
    mat = np.stack(rows, axis=0)
    assert np.array_equal(mat[:, :15], np.eye(15, dtype=np.float32))
    assert np.all(mat[:, 15] == 0.0)

    # Confirm hidden resampling preserves deck identity byte-for-byte.
    after_plasma = env_plasma.resample_and_encode(0, seed=4242)
    assert np.array_equal(after_plasma["global_feats"][256:272], plasma_bits)


def test_select_blind_zero_reward_and_small_blind_clear_milestone() -> None:
    """Milestone rewards: SelectBlind=0, SwapHand=-0.001, Blind 1=+0.10, loss tie-breaker < 0.02."""
    env = FastBalatroVecEnv(num_envs=1, num_threads=1, reward_mode="milestone", auto_reset=False)

    cleared = False
    for seed in DEV_500[:20]:
        env.reset(seeds=[seed])

        # Clicking SelectBlind enters Small Blind 1; must NOT pay reward or increment ep_rounds.
        batch = env.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))
        assert float(batch.rewards[0]) == 0.0
        assert float(batch.ep_rounds[0]) == 0.0

        # Free move (SwapHand) incurs tiny -0.001 friction in Milestone mode.
        assert bool(batch.action_mask[0, ACT_SWAP_HAND_RIGHT_0])
        batch = env.step(np.array([ACT_SWAP_HAND_RIGHT_0], dtype=np.int64))
        assert float(batch.rewards[0]) == pytest.approx(-0.001)
        assert float(batch.ep_rounds[0]) == 0.0

        # Greedily play highest-preview hands until RoundEval (Small Blind 1 clear) or GameOver.
        for _ in range(10):
            if bool(batch.terminated[0]):
                break
            play_mask = batch.action_mask[0, :NUM_SUBSETS]
            assert bool(play_mask.any())
            scores = np.where(play_mask, batch.play_previews[0, :, 0], -1e9)
            batch = env.step(np.array([int(np.argmax(scores))], dtype=np.int64))
            if bool(batch.action_mask[0, ACT_CASH_OUT]):
                assert float(batch.rewards[0]) == pytest.approx(0.10)
                assert float(batch.ep_rounds[0]) == 1.0
                # Cashing out into Shop must NOT pay another blind reward.
                shop_batch = env.step(np.array([ACT_CASH_OUT], dtype=np.int64))
                assert float(shop_batch.rewards[0]) == 0.0
                assert float(shop_batch.ep_rounds[0]) == 1.0
                cleared = True
                break
            if not bool(batch.terminated[0]):
                assert float(batch.rewards[0]) == 0.0
                assert float(batch.ep_rounds[0]) == 0.0

        if cleared:
            break

    assert cleared, "Expected greedy play_previews to beat Small Blind 1 on DEV_500[:20]"

    # Losing Blind 1 with partial chips (lowest-preview hands) gives 0 < reward < 0.02.
    env.reset(seeds=[DEV_500[0]])
    batch = env.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))
    lost = False
    for _ in range(10):
        play_mask = batch.action_mask[0, :NUM_SUBSETS]
        assert bool(play_mask.any())
        # Pick the lowest-scoring legal PlayHand subset to intentionally lose with partial chips.
        scores = np.where(play_mask, batch.play_previews[0, :, 0], 1e9)
        batch = env.step(np.array([int(np.argmin(scores))], dtype=np.int64))
        if bool(batch.terminated[0]):
            assert not bool(batch.ep_won[0])
            assert float(batch.ep_rounds[0]) == 0.0
            assert 0.0 < float(batch.rewards[0]) < 0.02
            lost = True
            break
    assert lost, "Expected playing minimum-score hands to lose Blind 1 with partial chips"

    # WinOnly mode must remain 100% pure (0.0 on SwapHand and 0.0 on Blind 1 loss).
    env_win = FastBalatroVecEnv(num_envs=1, num_threads=1, reward_mode="win_only", auto_reset=False)
    env_win.reset(seeds=[DEV_500[0]])
    batch = env_win.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))
    assert float(batch.rewards[0]) == 0.0
    batch = env_win.step(np.array([ACT_SWAP_HAND_RIGHT_0], dtype=np.int64))
    assert float(batch.rewards[0]) == 0.0
    for _ in range(10):
        play_mask = batch.action_mask[0, :NUM_SUBSETS]
        scores = np.where(play_mask, batch.play_previews[0, :, 0], 1e9)
        batch = env_win.step(np.array([int(np.argmin(scores))], dtype=np.int64))
        assert float(batch.rewards[0]) == 0.0
        if bool(batch.terminated[0]):
            break
