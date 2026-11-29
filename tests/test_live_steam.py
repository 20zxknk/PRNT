"""Tests for the live Steam Balatro bridge (`prnt.live_steam`)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from jackdaw.bridge import LiveAdapter, RPCError, SimBackend
from jackdaw.core import Game, Legality
from jackdaw.engine.actions import (
    BuyAndUse,
    BuyCard,
    CashOut,
    Discard,
    NextRound,
    OpenBooster,
    PickPackCard,
    PlayHand,
    RedeemVoucher,
    Reroll,
    RerollBoss,
    SelectBlind,
    SellCard,
    SkipBlind,
    SkipPack,
    SortHand,
    SwapHandRight,
    SwapJokersRight,
    UseConsumable,
)

from prnt.env import ACTION_DIM, NUM_SUBSETS, FastBalatroVecEnv, load_subset_table
from prnt.live_steam import (
    ACT_BUY_AND_USE_START,
    ACT_BUY_SHOP_START,
    ACT_CANCEL_TARGET,
    ACT_CASH_OUT,
    ACT_CONFIRM_TARGET,
    ACT_DISCARD_START,
    ACT_META_START,
    ACT_NEXT_ROUND,
    ACT_OPEN_BOOSTER_START,
    ACT_PICK_PACK_START,
    ACT_PLAY_START,
    ACT_REDEEM_VOUCHER_START,
    ACT_REROLL_BOSS,
    ACT_REROLL_SHOP,
    ACT_SELECT_BLIND,
    ACT_SELL_CONSUMABLE_START,
    ACT_SELL_JOKER_START,
    ACT_SKIP_BLIND,
    ACT_SKIP_PACK,
    ACT_SORT_HAND_RANK,
    ACT_SORT_HAND_SUIT,
    ACT_SWAP_HAND_RIGHT_START,
    ACT_SWAP_JOKER_RIGHT_START,
    ACT_TARGET_CARD_START,
    ACT_USE_CONSUMABLE_START,
    PendingTargetState,
    UrllibLiveBackend,
    action_id_to_jackdaw_action,
    build_arg_parser,
    filter_balatrobot_mask,
    format_action_label,
    load_policy,
    normalize_deck,
    normalize_stake,
    play_live_game,
)
from prnt.model import BalatroEntityNet, ModelConfig


def test_action_id_translation_all_families() -> None:
    """Every action family in 0..1376 translates identically to crates/balatro-fast/constants.rs."""
    membership, _ = load_subset_table()

    # PlayHand (0..636) and Discard (637..1273) match Rust's SUBSETS table 100%.
    for s_idx in (0, 1, 9, 10, 54, 174, 384, NUM_SUBSETS - 1):
        expected_cards = tuple(int(c) for c in np.flatnonzero(membership[s_idx]))
        assert action_id_to_jackdaw_action(ACT_PLAY_START + s_idx) == PlayHand(
            card_indices=expected_cards
        )
        assert action_id_to_jackdaw_action(ACT_DISCARD_START + s_idx) == Discard(
            card_indices=expected_cards
        )

    # Meta actions (1274..1282)
    assert action_id_to_jackdaw_action(ACT_SELECT_BLIND) == SelectBlind()
    assert action_id_to_jackdaw_action(ACT_SKIP_BLIND) == SkipBlind()
    assert action_id_to_jackdaw_action(ACT_REROLL_BOSS) == RerollBoss()
    assert action_id_to_jackdaw_action(ACT_CASH_OUT) == CashOut()
    assert action_id_to_jackdaw_action(ACT_REROLL_SHOP) == Reroll()
    assert action_id_to_jackdaw_action(ACT_NEXT_ROUND) == NextRound()
    assert action_id_to_jackdaw_action(ACT_SKIP_PACK) == SkipPack()
    assert action_id_to_jackdaw_action(ACT_SORT_HAND_RANK) == SortHand(mode="rank")
    assert action_id_to_jackdaw_action(ACT_SORT_HAND_SUIT) == SortHand(mode="suit")

    # Shop / Pack / Inventory entity actions (1283..1332)
    assert action_id_to_jackdaw_action(ACT_BUY_SHOP_START + 2) == BuyCard(shop_index=2)
    assert action_id_to_jackdaw_action(ACT_BUY_AND_USE_START + 1) == BuyAndUse(
        shop_index=1, target_indices=None
    )
    assert action_id_to_jackdaw_action(ACT_REDEEM_VOUCHER_START + 0) == RedeemVoucher(card_index=0)
    assert action_id_to_jackdaw_action(ACT_OPEN_BOOSTER_START + 1) == OpenBooster(card_index=1)
    assert action_id_to_jackdaw_action(ACT_PICK_PACK_START + 3, targets=(0, 4)) == PickPackCard(
        card_index=3, target_indices=(0, 4)
    )
    assert action_id_to_jackdaw_action(ACT_SELL_JOKER_START + 5) == SellCard(
        area="jokers", card_index=5
    )
    assert action_id_to_jackdaw_action(ACT_SELL_CONSUMABLE_START + 2) == SellCard(
        area="consumables", card_index=2
    )
    assert action_id_to_jackdaw_action(
        ACT_USE_CONSUMABLE_START + 1, targets=(1, 2)
    ) == UseConsumable(card_index=1, target_indices=(1, 2))

    # Ordering swaps (1333..1358)
    assert action_id_to_jackdaw_action(ACT_SWAP_JOKER_RIGHT_START + 3) == SwapJokersRight(idx=3)
    assert action_id_to_jackdaw_action(ACT_SWAP_HAND_RIGHT_START + 7) == SwapHandRight(idx=7)

    # TargetSelect sub-phase actions and out-of-range IDs raise ValueError.
    for bad_id in (-1, ACT_TARGET_CARD_START, ACT_CONFIRM_TARGET, ACT_CANCEL_TARGET, ACTION_DIM):
        with pytest.raises(ValueError):
            action_id_to_jackdaw_action(bad_id)


def test_filter_balatrobot_mask_blocks_sim_only_and_preserves_supported() -> None:
    """Sim-only actions (RerollBoss, BuyAndUse) are always masked; supported actions survive."""
    raw = np.ones(ACTION_DIM, dtype=np.bool_)

    # Even if vanilla legal_actions includes RerollBoss and BuyAndUse, filter must zero them out.
    legal = [
        SelectBlind(),
        SkipBlind(),
        RerollBoss(),
        BuyCard(shop_index=0),
        BuyAndUse(shop_index=0),
        RedeemVoucher(card_index=0),
        OpenBooster(card_index=1),
        PickPackCard(card_index=2, target_indices=(0,)),
        SellCard(area="jokers", card_index=0),
        SellCard(area="consumables", card_index=1),
        UseConsumable(card_index=0, target_indices=(0, 1)),
        SortHand(mode="rank"),
        SwapJokersRight(idx=0),
        SwapHandRight(idx=2),
        PlayHand(card_indices=()),
        Discard(card_indices=()),
    ]
    filtered = filter_balatrobot_mask(raw, legal)

    assert not bool(filtered[ACT_REROLL_BOSS])
    assert not bool(filtered[ACT_BUY_AND_USE_START:ACT_REDEEM_VOUCHER_START].any())
    assert bool(filtered[ACT_SELECT_BLIND])
    assert bool(filtered[ACT_SKIP_BLIND])
    assert bool(filtered[ACT_BUY_SHOP_START + 0])
    assert not bool(filtered[ACT_BUY_SHOP_START + 1])
    assert bool(filtered[ACT_REDEEM_VOUCHER_START + 0])
    assert bool(filtered[ACT_OPEN_BOOSTER_START + 1])
    assert bool(filtered[ACT_PICK_PACK_START + 2])
    assert bool(filtered[ACT_SELL_JOKER_START + 0])
    assert bool(filtered[ACT_SELL_CONSUMABLE_START + 1])
    assert bool(filtered[ACT_USE_CONSUMABLE_START + 0])
    assert bool(filtered[ACT_SORT_HAND_RANK])
    assert not bool(filtered[ACT_SORT_HAND_SUIT])
    assert bool(filtered[ACT_SWAP_JOKER_RIGHT_START + 0])
    assert bool(filtered[ACT_SWAP_HAND_RIGHT_START + 2])
    assert bool(filtered[ACT_PLAY_START:ACT_DISCARD_START].all())
    assert bool(filtered[ACT_DISCARD_START:ACT_META_START].all())

    # If PlayHand/Discard markers are absent, all 1274 subset actions are masked off.
    no_hand = filter_balatrobot_mask(raw, [CashOut()])
    assert not bool(no_hand[:ACT_META_START].any())
    assert bool(no_hand[ACT_CASH_OUT])
    assert int(no_hand.sum()) == 1


def test_filter_balatrobot_mask_target_select_veto_fallback() -> None:
    """In TargetSelect, a vetoed confirm action is masked off while cancel stays legal."""
    raw = np.zeros(ACTION_DIM, dtype=np.bool_)
    raw[ACT_CONFIRM_TARGET] = True
    raw[ACT_CANCEL_TARGET] = True

    pending = PendingTargetState(kind="use_consumable", index=0)
    filtered = filter_balatrobot_mask(
        raw,
        [],
        pending_target=pending,
        selected_targets=(0, 1),
        veto_reason_fn=lambda act: "simulated veto" if isinstance(act, UseConsumable) else None,
    )
    assert not bool(filtered[ACT_CONFIRM_TARGET])
    assert bool(filtered[ACT_CANCEL_TARGET])


def test_multistep_target_select_emits_single_use_consumable_rpc() -> None:
    """2-step TargetSelect (pick card 0, pick card 2, confirm) sends ONE `use` RPC to BalatroBot."""
    backend = SimBackend(debug=True)
    adapter = LiveAdapter(backend)
    adapter.start("RED", "WHITE", "TARGET01")
    adapter.step(SelectBlind())
    # Give the player The Empress (enhances up to 2 selected cards to Mult Cards).
    adapter.request("add", {"key": "c_empress"})
    assert len(adapter.game.consumables) == 1
    assert adapter.game.consumables[0].key == "c_empress"

    # Scripted policy: first try Cancel (0 live RPCs), then Empress -> pick 0 & 2 -> Confirm.
    script = [
        ACT_USE_CONSUMABLE_START + 0,  # enters TargetSelect (shadow only)
        ACT_TARGET_CARD_START + 1,  # picks card 1 (shadow only)
        ACT_CANCEL_TARGET,  # cancels TargetSelect (shadow only)
        ACT_USE_CONSUMABLE_START + 0,  # enters TargetSelect again (shadow only)
        ACT_TARGET_CARD_START + 0,  # picks card 0 (shadow only)
        ACT_TARGET_CARD_START + 2,  # picks card 2 (shadow only)
        ACT_CONFIRM_TARGET,  # sends single UseConsumable(0, (0, 2))!
    ]

    shadow_env = FastBalatroVecEnv(
        num_envs=1, back_keys=["b_red"], stakes=[1], num_threads=1, auto_reset=False
    )
    snap = adapter.game._g.snapshot()
    shadow_env.restore_env(0, snap)
    obs = shadow_env.resample_and_encode(0, 0)
    shadow_env.restore_env(0, snap)

    use_calls_before = adapter.methods["use"]
    pending: PendingTargetState | None = None

    for aid in script:
        selected = tuple(
            i
            for i in range(16)
            if bool(obs["tok_valid"][i]) and float(obs["tok_feats"][i, 4]) > 0.5
        )
        legal = [] if pending is not None else adapter.get_legal_actions()
        mask = filter_balatrobot_mask(
            obs["action_mask"],
            legal,
            pending_target=pending,
            selected_targets=selected,
            veto_reason_fn=adapter.veto_reason,
        )
        assert bool(mask[aid]), f"Scripted action {aid} unexpectedly masked out"

        if pending is not None and aid == ACT_CONFIRM_TARGET:
            action = pending.build_action(selected)
            assert action == UseConsumable(card_index=0, target_indices=(0, 2))
            adapter.step(action)
            batch = shadow_env.step(np.array([aid], dtype=np.int64))
            pending = None
            obs = {
                "global_feats": batch.global_feats[0],
                "tok_valid": batch.tok_valid[0],
                "tok_feats": batch.tok_feats[0],
                "action_mask": batch.action_mask[0],
            }
        else:
            batch = shadow_env.step(np.array([aid], dtype=np.int64))
            obs = {
                "global_feats": batch.global_feats[0],
                "tok_valid": batch.tok_valid[0],
                "tok_feats": batch.tok_feats[0],
                "action_mask": batch.action_mask[0],
            }
            if float(obs["global_feats"][6]) > 0.5:
                if pending is None:
                    pending = PendingTargetState(kind="use_consumable", index=0)
            else:
                pending = None

    assert adapter.methods["use"] == use_calls_before + 1
    assert len(adapter.game.consumables) == 0
    assert adapter.game.hand[0].key == "m_mult"
    assert adapter.game.hand[2].key == "m_mult"
    assert shadow_env.state_hash(0) == adapter.game.state_hash()


def test_urllib_live_backend_http_jsonrpc() -> None:
    """UrllibLiveBackend handles JSON-RPC 2.0 responses, errors, Server header, and add params."""
    received: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        server_version = "jackdaw-test/1.0"
        sys_version = ""

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            method = body["method"]
            req_id = body["id"]

            if method == "health":
                payload = {"jsonrpc": "2.0", "id": req_id, "result": {"status": "ok"}}
                status = 200
            elif method == "add":
                payload = {"jsonrpc": "2.0", "id": req_id, "result": {"echo": body["params"]}}
                status = 200
            elif method == "bad_state":
                payload = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": "wrong phase", "data": {"name": "STATE"}},
                }
                status = 400
            else:
                payload = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": "method not found"},
                }
                status = 200

            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        backend = UrllibLiveBackend(host="127.0.0.1", port=port, timeout=5.0, cash_out_wait=0.0)
        assert backend.health() == {"status": "ok"}
        assert backend.simulator is True

        # Engine names in `add` are converted to BalatroBot enums.
        res = backend.handle(
            "add", {"key": "H_A", "enhancement": "m_glass", "edition": "foil", "seal": "Red"}
        )
        assert res["echo"] == {
            "key": "H_A",
            "enhancement": "GLASS",
            "edition": "FOIL",
            "seal": "RED",
        }

        # HTTP 400 with JSON-RPC error envelope raises RPCError with exact code/message.
        with pytest.raises(RPCError) as exc_info:
            backend.handle("bad_state", {})
        assert exc_info.value.code == -32002
        assert "wrong phase" in exc_info.value.message

        # HTTP 200 with JSON-RPC error envelope also raises RPCError.
        with pytest.raises(RPCError) as exc_info2:
            backend.handle("unknown_rpc", {})
        assert exc_info2.value.code == -32601
    finally:
        server.shutdown()
        server.server_close()


def test_load_policy_ema_fallback_and_random(tmp_path: Path) -> None:
    """load_policy supports 'none' random mode, EMA preference, and raw model fallback."""
    model_none, meta_none = load_policy("none")
    assert model_none is None
    assert meta_none["weight_source"] == "random"

    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, d_subset=16)
    net = BalatroEntityNet(cfg)
    raw_sd = {k: v.clone() for k, v in net.state_dict().items()}
    ema_sd = {k: v.clone() for k, v in net.state_dict().items()}
    # Distinguish EMA vs raw model weights on play_out.bias.
    raw_sd["play_out.bias"] = torch.tensor([0.25])
    ema_sd["play_out.bias"] = torch.tensor([0.75])

    ckpt_path = tmp_path / "test_ckpt.pt"
    torch.save(
        {
            "model": raw_sd,
            "ema": ema_sd,
            "model_config": {
                "d_model": 32,
                "n_layers": 1,
                "n_heads": 2,
                "d_ff": 64,
                "d_subset": 16,
            },
            "global_step": 12345,
        },
        ckpt_path,
    )

    loaded_ema, meta_ema = load_policy(ckpt_path, device="cpu", use_ema=True)
    assert loaded_ema is not None
    assert meta_ema["weight_source"] == "ema"
    assert float(loaded_ema.play_out.bias.item()) == pytest.approx(0.75)

    loaded_raw, meta_raw = load_policy(ckpt_path, device="cpu", use_ema=False)
    assert loaded_raw is not None
    assert meta_raw["weight_source"] == "model"
    assert float(loaded_raw.play_out.bias.item()) == pytest.approx(0.25)


def test_play_live_game_end_to_end_random_and_entity_net() -> None:
    """End-to-end play_live_game completes full games cleanly against LiveAdapter(SimBackend())."""
    sleep_calls: list[float] = []

    # 1) Random policy full game to completion.
    adapter_rand = LiveAdapter(SimBackend())
    summary_rand = play_live_game(
        adapter_rand,
        model=None,
        deck="b_red",
        stake=1,
        seed="LIVE0001",
        delay=0.05,
        max_steps=400,
        verbose=False,
        rng=np.random.default_rng(7),
        sleep_fn=sleep_calls.append,
    )
    assert summary_rand.seed == "LIVE0001"
    assert summary_rand.deck == "b_red"
    assert summary_rand.stake == 1
    assert summary_rand.live_moves > 0
    assert adapter_rand.done or summary_rand.live_moves == 400
    assert len(sleep_calls) >= summary_rand.live_moves - 1

    # 2) Tiny BalatroEntityNet greedy rollout through the exact live loop.
    tiny_cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, d_subset=16)
    tiny_net = BalatroEntityNet(tiny_cfg).eval()
    adapter_net = LiveAdapter(SimBackend())
    summary_net = play_live_game(
        adapter_net,
        model=tiny_net,
        deck="BLUE",
        stake="WHITE",
        seed="LIVE0002",
        greedy=True,
        delay=0.0,
        max_steps=400,
        verbose=False,
    )
    assert summary_net.seed == "LIVE0002"
    assert summary_net.deck == "b_blue"
    assert summary_net.stake == 1
    assert summary_net.live_moves > 0
    assert adapter_net.done or summary_net.live_moves == 400


def test_helpers_deck_stake_labels_and_cli_parser() -> None:
    """Deck/stake parsing, action label formatting, and CLI flags behave cleanly."""
    assert normalize_deck("b_red") == ("b_red", "RED")
    assert normalize_deck("RED") == ("b_red", "RED")
    assert normalize_deck("plasma") == ("b_plasma", "PLASMA")
    with pytest.raises(ValueError):
        normalize_deck("not_a_deck")

    assert normalize_stake(1) == (1, "WHITE")
    assert normalize_stake("8") == (8, "GOLD")
    assert normalize_stake("gold") == (8, "GOLD")
    with pytest.raises(ValueError):
        normalize_stake(99)

    game = Game.new("b_red", 1, "FMTSEED1")
    assert format_action_label(ACT_SELECT_BLIND, game) == "SelectBlind"
    game.step(SelectBlind())
    play_lbl = format_action_label(ACT_PLAY_START + 0, game)
    assert play_lbl.startswith("Play [")
    assert format_action_label(ACT_SORT_HAND_RANK, game) == "SortHand(rank)"
    assert format_action_label(ACT_SWAP_HAND_RIGHT_START + 0, game) == "SwapHand(0<->1)"
    assert format_action_label(ACT_SWAP_JOKER_RIGHT_START + 0, game) == "SwapJoker(0<->1)"
    assert "Confirm UseConsumable[0]" in format_action_label(
        ACT_CONFIRM_TARGET,
        game,
        pending_target=PendingTargetState("use_consumable", 0),
        targets=(0, 1),
    )

    # Verify Legality.BALATROBOT on a live game excludes sim-only actions.
    bot_legal = game.legal_actions(Legality.BALATROBOT)
    assert not any(isinstance(a, (RerollBoss, BuyAndUse)) for a in bot_legal)

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            "runs/phase2_2m_test/latest.pt",
            "--url",
            "http://127.0.0.1:12346",
            "--deck",
            "b_red",
            "--stake",
            "1",
            "--seed",
            "",
            "--delay",
            "0.4",
            "--games",
            "1",
        ]
    )
    assert args.checkpoint == "runs/phase2_2m_test/latest.pt"
    assert args.url == "http://127.0.0.1:12346"
    assert args.delay == pytest.approx(0.4)
    assert args.games == 1
    assert args.sample is False
