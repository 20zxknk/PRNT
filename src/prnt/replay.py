"""Lightweight CPU replay and live-play engine for the Balatro RL dashboard.

Wraps `FastBalatroVecEnv(num_envs=1, num_threads=1, auto_reset=False)` and reads
exact run state directly from `env.snapshot_env(0)` JSON for 100% accuracy and
zero desynchronization with the Rust simulator.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from prnt.env import (
    ACTION_DIM,
    FastBalatroVecEnv,
    StepBatch,
    load_subset_table,
)
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.seeds import BALATRO_SEED_ALPHABET, DEV_500

# Fixed semantic action space offsets matching crates/balatro-fast/src/constants.rs
HAND_WINDOW = 10
NUM_SUBSETS = 637
MAX_HAND_TOKENS = 16
MAX_JOKER_TOKENS = 12
MAX_CONSUMABLE_TOKENS = 6
MAX_SHOP_CARD_TOKENS = 6
MAX_VOUCHER_TOKENS = 4
MAX_BOOSTER_TOKENS = 4
MAX_PACK_TOKENS = 6

ACT_PLAY_START = 0
ACT_DISCARD_START = 637
ACT_META_START = 1274
ACT_SELECT_BLIND = 1274
ACT_SKIP_BLIND = 1275
ACT_REROLL_BOSS = 1276
ACT_CASH_OUT = 1277
ACT_REROLL_SHOP = 1278
ACT_NEXT_ROUND = 1279
ACT_SKIP_PACK = 1280
ACT_SORT_HAND_RANK = 1281
ACT_SORT_HAND_SUIT = 1282

ACT_BUY_SHOP_START = 1283
ACT_BUY_AND_USE_START = 1289
ACT_REDEEM_VOUCHER_START = 1295
ACT_OPEN_BOOSTER_START = 1299
ACT_PICK_PACK_START = 1303
ACT_SELL_JOKER_START = 1309
ACT_SELL_CONSUMABLE_START = 1321
ACT_USE_CONSUMABLE_START = 1327

ACT_SWAP_JOKER_RIGHT_START = 1333
ACT_SWAP_HAND_RIGHT_START = 1344

ACT_TARGET_CARD_START = 1359
ACT_CONFIRM_TARGET = 1375
ACT_CANCEL_TARGET = 1376

# Canonical Balatro hand strength order matching jackdaw_core::hand_eval::HandType::ALL
HAND_TYPE_NAMES: tuple[str, ...] = (
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
)

RANK_SHORT: dict[str, str] = {
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "10": "10",
    "Jack": "J",
    "Queen": "Q",
    "King": "K",
    "Ace": "A",
}

SUIT_SYMBOL: dict[str, str] = {
    "Spades": "♠",
    "Hearts": "♥",
    "Diamonds": "♦",
    "Clubs": "♣",
}

ENHANCEMENT_NAMES: dict[str, str] = {
    "m_bonus": "Bonus",
    "m_mult": "Mult",
    "m_wild": "Wild",
    "m_glass": "Glass",
    "m_steel": "Steel",
    "m_stone": "Stone",
    "m_gold": "Gold",
    "m_lucky": "Lucky",
}

RARITY_NAMES: dict[int, str] = {
    1: "Common",
    2: "Uncommon",
    3: "Rare",
    4: "Legendary",
}

STANDARD_DECKS: tuple[dict[str, str], ...] = (
    {"key": "b_red", "name": "Red Deck"},
    {"key": "b_blue", "name": "Blue Deck"},
    {"key": "b_yellow", "name": "Yellow Deck"},
    {"key": "b_green", "name": "Green Deck"},
    {"key": "b_black", "name": "Black Deck"},
    {"key": "b_magic", "name": "Magic Deck"},
    {"key": "b_nebula", "name": "Nebula Deck"},
    {"key": "b_ghost", "name": "Ghost Deck"},
    {"key": "b_abandoned", "name": "Abandoned Deck"},
    {"key": "b_checkered", "name": "Checkered Deck"},
    {"key": "b_zodiac", "name": "Zodiac Deck"},
    {"key": "b_painted", "name": "Painted Deck"},
    {"key": "b_anaglyph", "name": "Anaglyph Deck"},
    {"key": "b_plasma", "name": "Plasma Deck"},
    {"key": "b_erratic", "name": "Erratic Deck"},
)
VALID_DECK_KEYS: frozenset[str] = frozenset(d["key"] for d in STANDARD_DECKS)

STAKES_LIST: tuple[dict[str, Any], ...] = (
    {"stake": 1, "name": "White Stake"},
    {"stake": 2, "name": "Red Stake"},
    {"stake": 3, "name": "Green Stake"},
    {"stake": 4, "name": "Black Stake"},
    {"stake": 5, "name": "Blue Stake"},
    {"stake": 6, "name": "Purple Stake"},
    {"stake": 7, "name": "Orange Stake"},
    {"stake": 8, "name": "Gold Stake"},
)
STAKE_NAME_MAP: dict[int, str] = {s["stake"]: s["name"] for s in STAKES_LIST}
DECK_NAME_MAP: dict[str, str] = {d["key"]: d["name"] for d in STANDARD_DECKS}

MAX_SESSIONS = 4
MAX_CACHED_MODELS = 2
CHECKPOINT_FILENAMES: tuple[str, ...] = ("best.pt", "latest.pt")


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else default
    return default


def _safe_opt_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


@lru_cache(maxsize=1)
def _load_catalog() -> dict[str, dict[str, Any]]:
    """Load Balatro static catalog tables from `jackdaw.engine.data` (cached once)."""
    centers: dict[str, Any] = {}
    blinds: dict[str, Any] = {}
    tags: dict[str, Any] = {}
    blind_amounts: dict[str, list[dict[str, Any]]] = {}
    try:
        from jackdaw.engine import data as jed

        centers = jed.load("centers") or {}
        blinds = jed.load("blinds") or {}
        tags = jed.load("tags") or {}
        blind_amounts = jed.load("blind_amounts") or {}
    except Exception:
        pass
    return {
        "centers": centers,
        "blinds": blinds,
        "tags": tags,
        "blind_amounts": blind_amounts,
    }


@lru_cache(maxsize=1)
def _subset_index_table() -> tuple[tuple[int, ...], ...]:
    """Return tuple of 637 card-index tuples matching Rust `SUBSETS`."""
    mem, _ = load_subset_table()
    rows: list[tuple[int, ...]] = []
    for i in range(NUM_SUBSETS):
        indices = tuple(int(j) for j in range(HAND_WINDOW) if mem[i, j] > 0.5)
        rows.append(indices)
    return tuple(rows)


def _humanize_key(key: str) -> str:
    if not key:
        return "Unknown"
    parts = key.split("_")
    if len(parts) > 1 and parts[0] in ("j", "c", "v", "p", "m", "b", "bl", "tag"):
        parts = parts[1:]
    return " ".join(p.capitalize() for p in parts if p) or key


def center_info(key: str) -> dict[str, Any]:
    return _load_catalog()["centers"].get(key) or {}


def center_name(key: str) -> str:
    info = center_info(key)
    name = info.get("name")
    return str(name) if name else _humanize_key(key)


def blind_info(key: str) -> dict[str, Any]:
    return _load_catalog()["blinds"].get(key) or {}


def blind_name(key: str) -> str:
    if not key:
        return "No Blind"
    info = blind_info(key)
    name = info.get("name")
    return str(name) if name else _humanize_key(key)


def tag_name(key: str | None) -> str | None:
    if not key:
        return None
    info = _load_catalog()["tags"].get(key) or {}
    name = info.get("name")
    return str(name) if name else _humanize_key(key)


def compute_blind_target(ante: int, stake: int, blind_key: str, back_key: str) -> float:
    """Compute exact Balatro blind chip requirement for Blind Select display."""
    scaling = "1" if stake < 3 else ("2" if stake < 6 else "3")
    ba = _load_catalog()["blind_amounts"].get(scaling) or []
    base = 300.0
    for row in ba:
        if row.get("ante") == ante:
            try:
                val = float(row["value"])
                if math.isfinite(val):
                    base = val
            except (TypeError, ValueError, KeyError):
                pass
            break
    binfo = blind_info(blind_key)
    mult = _safe_float(binfo.get("mult"), 1.0)
    if back_key == "b_plasma":
        mult *= 2.0
    return base * mult


def _normalize_edition(raw: Any) -> str | None:
    if not raw:
        return None
    if isinstance(raw, str):
        low = raw.lower()
        return low if low in ("foil", "holo", "polychrome", "negative") else None
    if isinstance(raw, dict):
        for k in ("foil", "holo", "polychrome", "negative"):
            if raw.get(k):
                return k
        et = raw.get("type")
        if isinstance(et, str):
            return et.lower()
    return None


def _normalize_seal(raw: Any) -> str | None:
    if not raw:
        return None
    if isinstance(raw, str):
        cap = raw.capitalize()
        return cap if cap in ("Red", "Blue", "Gold", "Purple") else None
    return None


def _short_playing_card(card: dict[str, Any]) -> str:
    if card.get("facing") == "back":
        return "??"
    center = str(card.get("center") or "c_base")
    if center == "m_stone":
        return "Stone"
    base = card.get("base") or {}
    rank = RANK_SHORT.get(str(base.get("value") or ""), "?")
    suit = SUIT_SYMBOL.get(str(base.get("suit") or ""), "")
    return f"{rank}{suit}"


def _format_num(val: float) -> str:
    if not math.isfinite(val):
        return "0"
    if abs(val) >= 1e7:
        return f"{val:.2e}"
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val)):,}"
    return f"{val:,.1f}"


def _joker_live_summary(card: dict[str, Any]) -> str:
    """Build a compact live stat summary (e.g. '+12 Mult', 'X2.5', '+60 Chips') from ability."""
    ab = card.get("ability") or {}
    parts: list[str] = []

    t_chips = _safe_float(ab.get("t_chips"))
    bonus = _safe_float(ab.get("bonus"))
    chips_total = t_chips + bonus
    if chips_total > 0:
        parts.append(f"+{_format_num(chips_total)} Chips")

    mult_total = _safe_float(ab.get("mult")) + _safe_float(ab.get("t_mult"))
    if mult_total > 0:
        parts.append(f"+{_format_num(mult_total)} Mult")

    x_mult = _safe_float(ab.get("caino_xmult"), 0.0)
    if x_mult <= 1.0:
        x_mult = max(_safe_float(ab.get("x_mult"), 1.0), _safe_float(ab.get("h_x_mult"), 1.0))
    if x_mult > 1.0 + 1e-6:
        parts.append(f"X{x_mult:g} Mult")

    extra = ab.get("extra")
    if not parts and isinstance(extra, dict):
        if _safe_float(extra.get("chips")) > 0:
            parts.append(f"+{_format_num(_safe_float(extra.get('chips')))} Chips")
        if _safe_float(extra.get("mult")) > 0:
            parts.append(f"+{_format_num(_safe_float(extra.get('mult')))} Mult")
        if _safe_float(extra.get("x_mult"), 1.0) > 1.0:
            parts.append(f"X{_safe_float(extra.get('x_mult')):g} Mult")
        elif _safe_float(extra.get("Xmult"), 1.0) > 1.0:
            parts.append(f"X{_safe_float(extra.get('Xmult')):g} Mult")
    elif not parts and isinstance(extra, (int, float)) and extra > 0:
        info = center_info(str(card.get("center") or ""))
        cfg = info.get("config") if isinstance(info.get("config"), dict) else {}
        if cfg.get("Xmult") or "x_mult" in str(cfg):
            parts.append(f"X{float(extra):g}")

    return " · ".join(parts[:2])


def _format_playing_card(
    card: dict[str, Any],
    index: int,
    *,
    selected_target: bool = False,
) -> dict[str, Any]:
    face_down = card.get("facing") == "back"
    center_key = str(card.get("center") or "c_base")
    is_stone = center_key == "m_stone"
    base = card.get("base") or {}
    ab = card.get("ability") or {}
    suit = None if (face_down or is_stone) else base.get("suit")
    rank_full = None if (face_down or is_stone) else base.get("value")
    rank_short = None if not rank_full else RANK_SHORT.get(str(rank_full), str(rank_full))
    suit_sym = SUIT_SYMBOL.get(str(suit or ""), "")
    costs = card.get("costs") or {}

    return {
        "index": index,
        "sort_id": int(card.get("sort_id") or 0),
        "face_down": face_down,
        "is_stone": is_stone and not face_down,
        "rank": rank_full,
        "rank_short": "Stone" if (is_stone and not face_down) else (rank_short or "?"),
        "suit": suit,
        "suit_symbol": suit_sym,
        "enhancement_key": None if face_down or center_key == "c_base" else center_key,
        "enhancement": None if face_down else ENHANCEMENT_NAMES.get(center_key),
        "edition": None if face_down else _normalize_edition(card.get("edition")),
        "seal": None if face_down else _normalize_seal(card.get("seal")),
        "debuff": bool(card.get("debuff")) and not face_down,
        "forced": bool(ab.get("forced_selection")),
        "selected_target": selected_target,
        "perma_bonus": int(round(_safe_float(ab.get("perma_bonus")))),
        "cost": int(round(_safe_float(costs.get("cost")))),
    }


def _format_entity_card(card: dict[str, Any], index: int) -> dict[str, Any]:
    face_down = card.get("facing") == "back"
    key = str(card.get("center") or "")
    info = center_info(key)
    card_set = str(info.get("set") or "")
    rarity_raw = info.get("rarity")
    rarity = int(rarity_raw) if isinstance(rarity_raw, (int, float)) else None
    costs = card.get("costs") or {}
    stickers = card.get("stickers") or {}

    # Playing cards can appear in Standard Booster Packs or Shop (with Magic Trick voucher).
    is_playing = card.get("base") is not None and card_set in ("", "Default", "Enhanced")
    playing_info = _format_playing_card(card, index) if is_playing else None

    if face_down:
        display_name = "Face Down"
    elif is_playing and playing_info is not None:
        enh = f" {playing_info['enhancement']}" if playing_info["enhancement"] else ""
        display_name = (
            "Stone Card"
            if playing_info["is_stone"]
            else f"{playing_info['rank_short']}{playing_info['suit_symbol']}{enh}"
        )
    else:
        display_name = center_name(key)

    return {
        "index": index,
        "sort_id": int(card.get("sort_id") or 0),
        "key": "" if face_down else key,
        "name": display_name,
        "set": "Unknown" if face_down else (card_set or ("Playing" if is_playing else "Card")),
        "rarity": None if face_down else rarity,
        "rarity_name": None if (face_down or rarity is None) else RARITY_NAMES.get(rarity),
        "edition": None if face_down else _normalize_edition(card.get("edition")),
        "seal": None if face_down else _normalize_seal(card.get("seal")),
        "debuff": bool(card.get("debuff")) and not face_down,
        "face_down": face_down,
        "cost": int(round(_safe_float(costs.get("cost")))),
        "sell_cost": int(round(_safe_float(costs.get("sell_cost")))),
        "eternal": bool(stickers.get("eternal")) and not face_down,
        "perishable": bool(stickers.get("perishable")) and not face_down,
        "perish_tally": (
            int(round(_safe_float(stickers.get("perish_tally"))))
            if stickers.get("perish_tally") is not None and not face_down
            else None
        ),
        "rental": bool(stickers.get("rental")) and not face_down,
        "pinned": bool(stickers.get("pinned")),
        "summary": "" if face_down else (_joker_live_summary(card) if card_set == "Joker" else ""),
        "playing": playing_info,
    }


def _describe_boss_debuff(key: str) -> str:
    binfo = blind_info(key)
    debuff = binfo.get("debuff")
    if isinstance(debuff, dict) and debuff:
        if "suit" in debuff:
            return f"Debuffs {debuff['suit']}"
        if debuff.get("is_face") == "face":
            return "Debuffs Face Cards"
        if "h_size_ge" in debuff:
            return f"Must play {debuff['h_size_ge']} cards"
        if "h_size_le" in debuff:
            return f"Max {debuff['h_size_le']} cards"
    return ""


def describe_action(
    action_id: int,
    snapshot: dict[str, Any],
    play_previews: np.ndarray | None = None,
) -> dict[str, Any]:
    """Decode any action ID in `0..1377` into a crisp human-readable description."""
    areas = snapshot.get("areas") or {}
    hand = areas.get("hand") or []
    jokers = areas.get("jokers") or []
    consumables = areas.get("consumables") or []
    shop_jokers = areas.get("shop_jokers") or []
    shop_vouchers = areas.get("shop_vouchers") or []
    shop_booster = areas.get("shop_booster") or []
    pack_cards = areas.get("pack_cards") or []
    game = snapshot.get("game") or {}
    cur_round = snapshot.get("current_round") or {}
    round_resets = snapshot.get("round_resets") or {}
    sim = snapshot.get("sim") or {}

    base: dict[str, Any] = {
        "action_id": int(action_id),
        "kind": "meta",
        "label": f"Action #{action_id}",
        "hand_indices": [],
        "joker_indices": [],
        "preview_score": None,
        "hand_type": None,
    }

    subsets = _subset_index_table()

    # 1. Play subset (0..636)
    if ACT_PLAY_START <= action_id < ACT_DISCARD_START:
        sub_idx = action_id - ACT_PLAY_START
        indices = list(subsets[sub_idx])
        cards_str = " ".join(
            _short_playing_card(hand[i]) if i < len(hand) else f"#{i + 1}" for i in indices
        )
        hand_type_str: str | None = None
        preview_score: float | None = None

        if play_previews is not None and sub_idx < play_previews.shape[0]:
            row = play_previews[sub_idx]
            has_face_down = float(row[13]) > 0.5
            ht_norm = float(row[10])
            if not has_face_down and ht_norm > 0.0:
                ht_idx = round(ht_norm * len(HAND_TYPE_NAMES)) - 1
                if 0 <= ht_idx < len(HAND_TYPE_NAMES):
                    hand_type_str = HAND_TYPE_NAMES[ht_idx]
                score_lo = math.expm1(max(0.0, float(row[0])) * 15.0)
                if math.isfinite(score_lo):
                    preview_score = round(score_lo)

        if hand_type_str and preview_score is not None:
            label = f"Play {hand_type_str} ({cards_str}) · preview {_format_num(preview_score)}"
        elif hand_type_str:
            label = f"Play {hand_type_str} ({cards_str})"
        else:
            label = f"Play ({cards_str})"

        base.update(
            kind="play",
            label=label,
            hand_indices=indices,
            preview_score=preview_score,
            hand_type=hand_type_str,
        )
        return base

    # 2. Discard subset (637..1273)
    if ACT_DISCARD_START <= action_id < ACT_META_START:
        sub_idx = action_id - ACT_DISCARD_START
        indices = list(subsets[sub_idx])
        cards_str = " ".join(
            _short_playing_card(hand[i]) if i < len(hand) else f"#{i + 1}" for i in indices
        )
        base.update(
            kind="discard",
            label=f"Discard ({cards_str})",
            hand_indices=indices,
        )
        return base

    # 3. Meta actions (1274..1282)
    if action_id == ACT_SELECT_BLIND:
        slot = str(game.get("blind_on_deck") or "Small")
        choices = round_resets.get("blind_choices") or {}
        bname = blind_name(str(choices.get(slot) or ""))
        base.update(kind="blind", label=f"Select {bname}")
        return base

    if action_id == ACT_SKIP_BLIND:
        slot = str(game.get("blind_on_deck") or "Small")
        btags = round_resets.get("blind_tags") or {}
        tname = tag_name(btags.get(slot))
        label = f"Skip Blind ({tname})" if tname else "Skip Blind"
        base.update(kind="blind", label=label)
        return base

    if action_id == ACT_REROLL_BOSS:
        base.update(kind="blind", label="Reroll Boss Blind ($10)")
        return base

    if action_id == ACT_CASH_OUT:
        payout = int(round(_safe_float(sim.get("pending_cashout"))))
        label = f"Cash Out (+${payout})" if payout > 0 else "Cash Out"
        base.update(kind="cashout", label=label)
        return base

    if action_id == ACT_REROLL_SHOP:
        free_r = int(round(_safe_float(cur_round.get("free_rerolls"))))
        cost = int(round(_safe_float(cur_round.get("reroll_cost"), 5.0)))
        label = "Reroll Shop (Free)" if free_r > 0 else f"Reroll Shop (${cost})"
        base.update(kind="shop", label=label)
        return base

    if action_id == ACT_NEXT_ROUND:
        base.update(kind="shop", label="Next Round")
        return base

    if action_id == ACT_SKIP_PACK:
        base.update(kind="pack", label="Skip Pack")
        return base

    if action_id == ACT_SORT_HAND_RANK:
        base.update(kind="order", label="Sort Hand by Rank")
        return base

    if action_id == ACT_SORT_HAND_SUIT:
        base.update(kind="order", label="Sort Hand by Suit")
        return base

    # 4. Shop / Pack / Inventory (1283..1332)
    if ACT_BUY_SHOP_START <= action_id < ACT_BUY_AND_USE_START:
        idx = action_id - ACT_BUY_SHOP_START
        if idx < len(shop_jokers):
            c = _format_entity_card(shop_jokers[idx], idx)
            base.update(kind="shop", label=f"Buy {c['name']} (${c['cost']})")
        else:
            base.update(kind="shop", label=f"Buy Shop Card #{idx + 1}")
        return base

    if ACT_BUY_AND_USE_START <= action_id < ACT_REDEEM_VOUCHER_START:
        idx = action_id - ACT_BUY_AND_USE_START
        if idx < len(shop_jokers):
            c = _format_entity_card(shop_jokers[idx], idx)
            base.update(kind="shop", label=f"Buy & Use {c['name']} (${c['cost']})")
        else:
            base.update(kind="shop", label=f"Buy & Use Card #{idx + 1}")
        return base

    if ACT_REDEEM_VOUCHER_START <= action_id < ACT_OPEN_BOOSTER_START:
        idx = action_id - ACT_REDEEM_VOUCHER_START
        if idx < len(shop_vouchers):
            c = _format_entity_card(shop_vouchers[idx], idx)
            base.update(kind="shop", label=f"Redeem {c['name']} (${c['cost']})")
        else:
            base.update(kind="shop", label=f"Redeem Voucher #{idx + 1}")
        return base

    if ACT_OPEN_BOOSTER_START <= action_id < ACT_PICK_PACK_START:
        idx = action_id - ACT_OPEN_BOOSTER_START
        if idx < len(shop_booster):
            c = _format_entity_card(shop_booster[idx], idx)
            base.update(kind="shop", label=f"Open {c['name']} (${c['cost']})")
        else:
            base.update(kind="shop", label=f"Open Booster #{idx + 1}")
        return base

    if ACT_PICK_PACK_START <= action_id < ACT_SELL_JOKER_START:
        idx = action_id - ACT_PICK_PACK_START
        if idx < len(pack_cards):
            c = _format_entity_card(pack_cards[idx], idx)
            base.update(kind="pack", label=f"Pick {c['name']}")
        else:
            base.update(kind="pack", label=f"Pick Pack Card #{idx + 1}")
        return base

    if ACT_SELL_JOKER_START <= action_id < ACT_SELL_CONSUMABLE_START:
        idx = action_id - ACT_SELL_JOKER_START
        if idx < len(jokers):
            c = _format_entity_card(jokers[idx], idx)
            base.update(
                kind="sell",
                label=f"Sell {c['name']} (+${c['sell_cost']})",
                joker_indices=[idx],
            )
        else:
            base.update(kind="sell", label=f"Sell Joker #{idx + 1}")
        return base

    if ACT_SELL_CONSUMABLE_START <= action_id < ACT_USE_CONSUMABLE_START:
        idx = action_id - ACT_SELL_CONSUMABLE_START
        if idx < len(consumables):
            c = _format_entity_card(consumables[idx], idx)
            base.update(kind="sell", label=f"Sell {c['name']} (+${c['sell_cost']})")
        else:
            base.update(kind="sell", label=f"Sell Consumable #{idx + 1}")
        return base

    if ACT_USE_CONSUMABLE_START <= action_id < ACT_SWAP_JOKER_RIGHT_START:
        idx = action_id - ACT_USE_CONSUMABLE_START
        if idx < len(consumables):
            c = _format_entity_card(consumables[idx], idx)
            base.update(kind="consumable", label=f"Use {c['name']}")
        else:
            base.update(kind="consumable", label=f"Use Consumable #{idx + 1}")
        return base

    # 5. Ordering swaps (1333..1358)
    if ACT_SWAP_JOKER_RIGHT_START <= action_id < ACT_SWAP_HAND_RIGHT_START:
        idx = action_id - ACT_SWAP_JOKER_RIGHT_START
        if idx + 1 < len(jokers):
            a = _format_entity_card(jokers[idx], idx)["name"]
            b = _format_entity_card(jokers[idx + 1], idx + 1)["name"]
            label = f"Swap Joker {idx + 1} ↔ {idx + 2} ({a} ↔ {b})"
        else:
            label = f"Swap Joker {idx + 1} ↔ {idx + 2}"
        base.update(kind="order", label=label, joker_indices=[idx, idx + 1])
        return base

    if ACT_SWAP_HAND_RIGHT_START <= action_id < ACT_TARGET_CARD_START:
        idx = action_id - ACT_SWAP_HAND_RIGHT_START
        if idx + 1 < len(hand):
            a = _short_playing_card(hand[idx])
            b = _short_playing_card(hand[idx + 1])
            label = f"Swap Hand {idx + 1} ↔ {idx + 2} ({a} ↔ {b})"
        else:
            label = f"Swap Hand {idx + 1} ↔ {idx + 2}"
        base.update(kind="order", label=label, hand_indices=[idx, idx + 1])
        return base

    # 6. Consumable targeting (1359..1376)
    if ACT_TARGET_CARD_START <= action_id < ACT_CONFIRM_TARGET:
        idx = action_id - ACT_TARGET_CARD_START
        card_lbl = _short_playing_card(hand[idx]) if idx < len(hand) else f"#{idx + 1}"
        base.update(kind="target", label=f"Target {card_lbl} (slot {idx + 1})", hand_indices=[idx])
        return base

    if action_id == ACT_CONFIRM_TARGET:
        base.update(kind="target", label="Confirm Target Selection")
        return base

    if action_id == ACT_CANCEL_TARGET:
        base.update(kind="target", label="Cancel Target Selection")
        return base

    return base


def format_state(
    snapshot: dict[str, Any],
    batch: StepBatch,
    *,
    step_count: int,
    done: bool,
    won: bool,
    last_played_cards: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert raw `snapshot_env(0)` + observation arrays into a rich UI state dict."""
    run_info = snapshot.get("run") or {}
    game = snapshot.get("game") or {}
    cur_round = snapshot.get("current_round") or {}
    round_resets = snapshot.get("round_resets") or {}
    blind_raw = snapshot.get("blind") or {}
    sim = snapshot.get("sim") or {}
    areas = snapshot.get("areas") or {}
    pack_raw = snapshot.get("pack")

    raw_phase = str(snapshot.get("phase") or "game_over")
    target_active = bool(batch.global_feats[0, 6] > 0.5)
    phase = "target_select" if target_active else raw_phase

    ante = int(round(_safe_float(round_resets.get("ante"), 1.0)))
    win_ante = int(round(_safe_float(run_info.get("win_ante"), 8.0)))
    stake = int(round(_safe_float(run_info.get("stake"), 1.0)))
    back_key = str(run_info.get("back") or "b_red")
    round_num = int(round(_safe_float(game.get("round"), 0.0)))

    # Target select details extracted directly from obs tensor (zero desync).
    selected_targets: list[int] = []
    target_select: dict[str, Any] | None = None
    if target_active:
        for i in range(MAX_HAND_TOKENS):
            if batch.tok_valid[0, i] and batch.tok_feats[0, i, 4] > 0.5:
                selected_targets.append(i)
        target_select = {
            "active": True,
            "min_cards": int(round(float(batch.global_feats[0, 41]) * 5.0)),
            "max_cards": int(round(float(batch.global_feats[0, 42]) * 5.0)),
            "selected_indices": selected_targets,
        }

    selected_set = set(selected_targets)
    hand = [
        _format_playing_card(c, i, selected_target=(i in selected_set))
        for i, c in enumerate(areas.get("hand") or [])
    ]
    jokers = [_format_entity_card(c, i) for i, c in enumerate(areas.get("jokers") or [])]
    consumables = [_format_entity_card(c, i) for i, c in enumerate(areas.get("consumables") or [])]
    shop_cards = [_format_entity_card(c, i) for i, c in enumerate(areas.get("shop_jokers") or [])]
    shop_vouchers = [
        _format_entity_card(c, i) for i, c in enumerate(areas.get("shop_vouchers") or [])
    ]
    shop_boosters = [
        _format_entity_card(c, i) for i, c in enumerate(areas.get("shop_booster") or [])
    ]

    # Blind Select overview (Small, Big, Boss)
    blind_choices = round_resets.get("blind_choices") or {}
    blind_states = round_resets.get("blind_states") or {}
    blind_tags = round_resets.get("blind_tags") or {}
    blind_on_deck = str(game.get("blind_on_deck") or "Small")
    blind_select_cards: list[dict[str, Any]] = []
    for slot in ("Small", "Big", "Boss"):
        bkey = str(blind_choices.get(slot) or "")
        binfo = blind_info(bkey)
        tkey = blind_tags.get(slot) if slot != "Boss" else None
        blind_select_cards.append(
            {
                "slot": slot,
                "key": bkey,
                "name": blind_name(bkey),
                "state": str(blind_states.get(slot) or "Upcoming"),
                "active": slot == blind_on_deck,
                "boss": slot == "Boss",
                "chips": compute_blind_target(ante, stake, bkey, back_key),
                "dollars": int(round(_safe_float(binfo.get("dollars")))),
                "tag_key": tkey,
                "tag_name": tag_name(tkey),
                "debuff_desc": _describe_boss_debuff(bkey) if slot == "Boss" else "",
            }
        )

    # Current active blind info
    active_bkey = str(blind_raw.get("key") or "")
    if not active_bkey:
        active_bkey = str(blind_choices.get(blind_on_deck) or "")
    active_target = _safe_float(blind_raw.get("chips"), 0.0)
    if active_target <= 0.0 and active_bkey:
        active_target = compute_blind_target(ante, stake, active_bkey, back_key)

    blind_summary = {
        "key": active_bkey,
        "name": blind_name(active_bkey),
        "slot": blind_on_deck,
        "boss": bool(blind_raw.get("boss"))
        or (not blind_raw.get("key") and blind_on_deck == "Boss"),
        "chips": active_target,
        "dollars": int(round(_safe_float(blind_raw.get("dollars")))),
        "disabled": bool(blind_raw.get("disabled")),
        "debuff_desc": _describe_boss_debuff(active_bkey),
    }

    # Last hand score
    ls_raw = sim.get("last_score")
    last_score: dict[str, Any] | None = None
    if isinstance(ls_raw, dict):
        last_score = {
            "hand_type": str(ls_raw.get("hand_type") or ""),
            "chips": _safe_float(ls_raw.get("chips")),
            "mult": _safe_float(ls_raw.get("mult")),
            "total": _safe_float(ls_raw.get("total")),
            "debuffed": bool(ls_raw.get("debuffed")),
            "dollars": int(round(_safe_float(ls_raw.get("dollars")))),
        }

    # Pack info
    pack_info: dict[str, Any] | None = None
    if isinstance(pack_raw, dict):
        pack_cards_raw = areas.get("pack_cards") or []
        pack_info = {
            "kind": str(pack_raw.get("kind") or "Pack"),
            "choices_remaining": int(round(_safe_float(pack_raw.get("choices_remaining"), 1.0))),
            "cards": [_format_entity_card(c, i) for i, c in enumerate(pack_cards_raw)],
        }

    # Held tags
    raw_tags = snapshot.get("tags") or []
    held_tags: list[str] = []
    for t in raw_tags:
        if isinstance(t, str):
            tn = tag_name(t)
            if tn:
                held_tags.append(tn)
        elif isinstance(t, dict) and t.get("key"):
            tn = tag_name(str(t["key"]))
            if tn:
                held_tags.append(tn)

    return {
        "phase": phase,
        "raw_phase": raw_phase,
        "seed": str(run_info.get("seed") or ""),
        "back": back_key,
        "back_name": DECK_NAME_MAP.get(back_key, center_name(back_key)),
        "stake": stake,
        "stake_name": STAKE_NAME_MAP.get(stake, f"Stake {stake}"),
        "ante": ante,
        "win_ante": win_ante,
        "round": round_num,
        "won": bool(won or run_info.get("won")),
        "done": bool(done or raw_phase == "game_over"),
        "step_count": step_count,
        "chips": _safe_float(game.get("chips"), 0.0),
        "target_chips": active_target,
        "dollars": int(round(_safe_float(game.get("dollars"), 0.0))),
        "bankrupt_at": int(round(_safe_float(game.get("bankrupt_at"), 0.0))),
        "hands_left": int(round(_safe_float(cur_round.get("hands_left"), 0.0))),
        "discards_left": int(round(_safe_float(cur_round.get("discards_left"), 0.0))),
        "hands_played": int(round(_safe_float(cur_round.get("hands_played"), 0.0))),
        "discards_used": int(round(_safe_float(cur_round.get("discards_used"), 0.0))),
        "hand_size": int(round(_safe_float(game.get("hand_size"), 8.0))),
        "joker_slots": int(round(_safe_float(game.get("joker_slots"), 5.0))),
        "consumable_slots": int(round(_safe_float(game.get("consumable_slots"), 2.0))),
        "reroll_cost": int(round(_safe_float(cur_round.get("reroll_cost"), 5.0))),
        "free_rerolls": int(round(_safe_float(cur_round.get("free_rerolls"), 0.0))),
        "pending_cashout": int(round(_safe_float(sim.get("pending_cashout"), 0.0))),
        "skips": int(round(_safe_float(game.get("skips"), 0.0))),
        "deck_remaining": len(areas.get("deck") or []),
        "deck_total": int(round(_safe_float(game.get("starting_deck_size"), 52.0))),
        "blind": blind_summary,
        "blind_select": blind_select_cards,
        "last_score": last_score,
        "last_played_cards": last_played_cards or [],
        "hand": hand,
        "jokers": jokers,
        "consumables": consumables,
        "shop": {
            "cards": shop_cards,
            "vouchers": shop_vouchers,
            "boosters": shop_boosters,
        },
        "pack": pack_info,
        "target_select": target_select,
        "tags": held_tags,
    }


def _is_safe_name_component(name: str) -> bool:
    if not name or name in (".", ".."):
        return False
    if name.startswith(".") or ".." in name:
        return False
    if "/" in name or "\\" in name or "\x00" in name:
        return False
    return True


def resolve_checkpoint_path(runs_dir: Path, checkpoint_id: str) -> Path | None:
    """Resolve `<run>/<file>.pt` strictly inside `runs_dir`."""
    if not isinstance(checkpoint_id, str):
        return None
    parts = checkpoint_id.split("/")
    if len(parts) != 2:
        return None
    run_name, filename = parts
    if not _is_safe_name_component(run_name) or not _is_safe_name_component(filename):
        return None
    if not filename.endswith(".pt"):
        return None
    try:
        base = runs_dir.resolve()
        candidate = (base / run_name / filename).resolve()
    except OSError:
        return None
    if candidate.parent.parent != base or not candidate.is_file():
        return None
    return candidate


def sanitize_seed(raw_seed: str | None) -> str | None:
    """Normalize an optional user seed into Balatro's 8-char uppercase alphabet, or None."""
    if raw_seed is None:
        return None
    cleaned = "".join(ch for ch in str(raw_seed).strip().upper() if ch in BALATRO_SEED_ALPHABET)
    if not cleaned:
        return None
    return cleaned[:8]


def _random_seed() -> str:
    return "".join(secrets.choice(BALATRO_SEED_ALPHABET) for _ in range(8))


class CheckpointMetaCache:
    """Thread-safe cache of checkpoint header metadata (`step`, `update`, `best_win_rate`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}

    def read_meta(self, path: Path) -> dict[str, Any]:
        try:
            st = path.stat()
        except OSError:
            return {"step": None, "update": None, "best_win_rate": None}
        sig = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._cache.get(path)
            if hit is not None and hit[0] == sig:
                return hit[1]

        meta: dict[str, Any] = {"step": None, "update": None, "best_win_rate": None}
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                gs = ckpt.get("global_step")
                upd = ckpt.get("update_idx")
                bwr = _safe_opt_float(ckpt.get("best_win_rate"))
                meta["step"] = int(gs) if isinstance(gs, (int, float)) else None
                meta["update"] = int(upd) if isinstance(upd, (int, float)) else None
                meta["best_win_rate"] = bwr if (bwr is not None and bwr >= 0.0) else None
        except Exception:
            # Guard against partially written checkpoints while training is active.
            return meta

        with self._lock:
            self._cache[path] = (sig, meta)
        return meta


class CpuModelCache:
    """Tiny LRU cache of CPU `BalatroEntityNet` instances keyed by `(path, mtime_ns, size)`."""

    def __init__(self, max_models: int = MAX_CACHED_MODELS) -> None:
        self._max_models = max(1, max_models)
        self._lock = threading.Lock()
        self._models: OrderedDict[tuple[Path, int, int], BalatroEntityNet] = OrderedDict()

    def load(self, path: Path) -> BalatroEntityNet:
        st = path.stat()
        key = (path.resolve(), st.st_mtime_ns, st.st_size)
        with self._lock:
            cached = self._models.get(key)
            if cached is not None:
                self._models.move_to_end(key)
                return cached

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Checkpoint {path.name} does not contain a dict payload")
        weights = ckpt.get("ema") or ckpt.get("model")
        if not isinstance(weights, dict):
            raise ValueError(f"Checkpoint {path.name} missing 'ema' and 'model' state_dict")

        mcfg_raw = ckpt.get("model_config")
        if isinstance(mcfg_raw, dict):
            valid_fields = {f for f in ModelConfig.__dataclass_fields__}
            filtered = {k: v for k, v in mcfg_raw.items() if k in valid_fields}
            filtered["use_bf16_trunk"] = False
            mcfg = ModelConfig(**filtered)
        else:
            mcfg = ModelConfig(use_bf16_trunk=False)

        model = BalatroEntityNet(mcfg)
        model.load_state_dict(weights)
        model.eval()

        with self._lock:
            self._models[key] = model
            self._models.move_to_end(key)
            while len(self._models) > self._max_models:
                self._models.popitem(last=False)
        return model


def list_checkpoints(
    runs_dir: Path,
    meta_cache: CheckpointMetaCache | None = None,
) -> list[dict[str, Any]]:
    """Discover `.pt` checkpoints under `runs/*/{best.pt,latest.pt}` sorted newest first."""
    if not runs_dir.is_dir():
        return []
    cache = meta_cache or CheckpointMetaCache()
    results: list[dict[str, Any]] = []
    try:
        with os.scandir(runs_dir) as it:
            entries = list(it)
    except OSError:
        return []

    for entry in entries:
        if not entry.is_dir() or not _is_safe_name_component(entry.name):
            continue
        run_dir = Path(entry.path)
        for fname in CHECKPOINT_FILENAMES:
            ckpt_path = run_dir / fname
            if not ckpt_path.is_file():
                continue
            try:
                st = ckpt_path.stat()
            except OSError:
                continue
            meta = cache.read_meta(ckpt_path)
            results.append(
                {
                    "id": f"{entry.name}/{fname}",
                    "run": entry.name,
                    "file": fname,
                    "step": meta["step"],
                    "update": meta["update"],
                    "best_win_rate": meta["best_win_rate"],
                    "mtime": st.st_mtime,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                }
            )

    results.sort(key=lambda item: (-float(item["mtime"]), str(item["run"]), str(item["file"])))
    return results


@dataclass
class _PolicyEval:
    probs: np.ndarray
    legal_indices: np.ndarray
    top_actions: list[dict[str, Any]]
    v_tac: float | None
    v_mac: float | None


@dataclass
class WatchSession:
    """Single interactive replay / watch-live Balatro session running on CPU."""

    session_id: str
    checkpoint: str | None
    back: str
    stake: int
    seed: str
    greedy: bool
    env: FastBalatroVecEnv
    model: BalatroEntityNet | None
    batch: StepBatch
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    step_count: int = 0
    done: bool = False
    won: bool = False
    last_played_cards: list[dict[str, Any]] = field(default_factory=list)
    _cached_eval: _PolicyEval | None = None
    _cached_snapshot: dict[str, Any] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def _snapshot(self) -> dict[str, Any]:
        if self._cached_snapshot is None:
            self._cached_snapshot = json.loads(self.env.snapshot_env(0))
        return self._cached_snapshot

    def _evaluate_policy(self) -> _PolicyEval:
        if self._cached_eval is not None:
            return self._cached_eval

        snap = self._snapshot()
        mask = self.batch.action_mask[0]
        legal_indices = np.flatnonzero(mask)
        probs = np.zeros((ACTION_DIM,), dtype=np.float64)
        v_tac: float | None = None
        v_mac: float | None = None

        if len(legal_indices) == 0 or self.done:
            ev = _PolicyEval(
                probs=probs,
                legal_indices=legal_indices,
                top_actions=[],
                v_tac=None,
                v_mac=None,
            )
            self._cached_eval = ev
            return ev

        if self.model is not None:
            with torch.inference_mode():
                logits, vt, vm, _, _ = self.model(
                    torch.from_numpy(self.batch.global_feats),
                    torch.from_numpy(self.batch.tok_valid),
                    torch.from_numpy(self.batch.tok_kind),
                    torch.from_numpy(self.batch.tok_center),
                    torch.from_numpy(self.batch.tok_slot),
                    torch.from_numpy(self.batch.tok_feats),
                    torch.from_numpy(self.batch.play_previews),
                    torch.from_numpy(self.batch.action_mask),
                )
                p_tensor = F.softmax(logits[0], dim=-1).cpu().numpy().astype(np.float64)
                p_tensor[~mask] = 0.0
                p_sum = float(p_tensor.sum())
                if p_sum > 0.0 and math.isfinite(p_sum):
                    probs = p_tensor / p_sum
                else:
                    probs[legal_indices] = 1.0 / len(legal_indices)
                v_tac = _safe_opt_float(float(vt[0].item()))
                v_mac = _safe_opt_float(float(vm[0].item()))
            top_order = legal_indices[np.argsort(-probs[legal_indices])][:5]
        else:
            probs[legal_indices] = 1.0 / len(legal_indices)
            # For random baseline, preview up to 5 sampled legal actions.
            if len(legal_indices) <= 5:
                top_order = legal_indices
            else:
                sample_k = min(5, len(legal_indices))
                top_order = self.rng.choice(legal_indices, size=sample_k, replace=False)

        previews = self.batch.play_previews[0]
        top_actions: list[dict[str, Any]] = []
        for aid in top_order:
            aid_int = int(aid)
            desc = describe_action(aid_int, snap, previews)
            desc["prob"] = round(float(probs[aid_int]), 6)
            top_actions.append(desc)

        ev = _PolicyEval(
            probs=probs,
            legal_indices=legal_indices,
            top_actions=top_actions,
            v_tac=v_tac,
            v_mac=v_mac,
        )
        self._cached_eval = ev
        return ev

    def initial_payload(self) -> dict[str, Any]:
        with self._lock:
            snap = self._snapshot()
            ev = self._evaluate_policy()
            state = format_state(
                snap,
                self.batch,
                step_count=self.step_count,
                done=self.done,
                won=self.won,
                last_played_cards=self.last_played_cards,
            )
            return {
                "session_id": self.session_id,
                "checkpoint": self.checkpoint,
                "greedy": self.greedy,
                "state": state,
                "top_actions": ev.top_actions,
                "values": {"v_tac": ev.v_tac, "v_mac": ev.v_mac},
                "done": self.done,
                "won": self.won,
            }

    def step(self, steps: int = 1) -> dict[str, Any]:
        n_steps = max(1, min(10, int(steps)))
        with self._lock:
            last_action_info: dict[str, Any] | None = None
            history_entries: list[dict[str, Any]] = []
            steps_taken = 0

            for _ in range(n_steps):
                if self.done:
                    break
                ev = self._evaluate_policy()
                if len(ev.legal_indices) == 0:
                    self.done = True
                    break

                if self.model is not None and self.greedy:
                    chosen_id = int(ev.legal_indices[int(np.argmax(ev.probs[ev.legal_indices]))])
                elif self.model is not None:
                    p_legal = ev.probs[ev.legal_indices]
                    p_legal = p_legal / max(1e-12, float(p_legal.sum()))
                    chosen_id = int(self.rng.choice(ev.legal_indices, p=p_legal))
                else:
                    chosen_id = int(self.rng.choice(ev.legal_indices))

                pre_snap = self._snapshot()
                pre_phase = (
                    "target_select"
                    if bool(self.batch.global_feats[0, 6] > 0.5)
                    else str(pre_snap.get("phase") or "")
                )
                pre_chips = _safe_float((pre_snap.get("game") or {}).get("chips"), 0.0)
                action_desc = describe_action(chosen_id, pre_snap, self.batch.play_previews[0])
                action_desc["prob"] = round(float(ev.probs[chosen_id]), 6)

                # Capture played cards before step so UI can display them on the table.
                played_cards_now: list[dict[str, Any]] = []
                if action_desc["kind"] == "play":
                    pre_hand = (pre_snap.get("areas") or {}).get("hand") or []
                    for hi in action_desc["hand_indices"]:
                        if 0 <= hi < len(pre_hand):
                            played_cards_now.append(_format_playing_card(pre_hand[hi], hi))

                self.batch = self.env.step(np.array([chosen_id], dtype=np.int64))
                self.step_count += 1
                steps_taken += 1
                self._cached_snapshot = None
                self._cached_eval = None

                post_snap = self._snapshot()
                post_phase = str(post_snap.get("phase") or "")
                post_chips = _safe_float((post_snap.get("game") or {}).get("chips"), 0.0)
                reward = _safe_float(float(self.batch.rewards[0]), 0.0)
                terminated = bool(self.batch.terminated[0])
                truncated = bool(self.batch.truncated[0])
                self.won = bool(self.batch.ep_won[0] or (post_snap.get("run") or {}).get("won"))
                self.done = terminated or truncated or post_phase == "game_over"

                if action_desc["kind"] == "play":
                    self.last_played_cards = played_cards_now
                elif post_phase in ("blind_select", "shop"):
                    self.last_played_cards = []

                score_earned: float | None = None
                if action_desc["kind"] == "play":
                    ls = (post_snap.get("sim") or {}).get("last_score")
                    if isinstance(ls, dict):
                        score_earned = _safe_float(ls.get("total"))
                    else:
                        score_earned = max(0.0, post_chips - pre_chips)

                last_action_info = {
                    **action_desc,
                    "step": self.step_count,
                    "phase_before": pre_phase,
                    "phase_after": post_phase,
                    "reward": round(reward, 4),
                    "score_earned": score_earned,
                    "played_cards": played_cards_now,
                }
                history_entries.append(last_action_info)

            snap = self._snapshot()
            ev_next = self._evaluate_policy()
            state = format_state(
                snap,
                self.batch,
                step_count=self.step_count,
                done=self.done,
                won=self.won,
                last_played_cards=self.last_played_cards,
            )
            return {
                "session_id": self.session_id,
                "state": state,
                "last_action": last_action_info,
                "history": history_entries,
                "top_actions": ev_next.top_actions,
                "values": {"v_tac": ev_next.v_tac, "v_mac": ev_next.v_mac},
                "done": self.done,
                "won": self.won,
                "steps_taken": steps_taken,
            }


class WatchManager:
    """Manages up to `MAX_SESSIONS` live replay sessions plus cached CPU models & metadata."""

    def __init__(self, runs_dir: Path, *, max_sessions: int = MAX_SESSIONS) -> None:
        self.runs_dir = Path(runs_dir)
        self.max_sessions = max(1, max_sessions)
        self.meta_cache = CheckpointMetaCache()
        self.model_cache = CpuModelCache()
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, WatchSession] = OrderedDict()

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return list_checkpoints(self.runs_dir, self.meta_cache)

    @staticmethod
    def options_payload() -> dict[str, Any]:
        return {
            "decks": list(STANDARD_DECKS),
            "stakes": list(STAKES_LIST),
            "dev_seeds": list(DEV_500[:24]),
        }

    def start_session(
        self,
        *,
        checkpoint: str | None = None,
        seed: str | None = None,
        back: str = "b_red",
        stake: int = 1,
        greedy: bool = True,
    ) -> dict[str, Any]:
        if back not in VALID_DECK_KEYS:
            raise ValueError(f"Unknown deck '{back}'")
        if not isinstance(stake, int) or isinstance(stake, bool) or not (1 <= stake <= 8):
            raise ValueError("Stake must be an integer between 1 and 8")

        model: BalatroEntityNet | None = None
        ckpt_id: str | None = None
        if checkpoint is not None and str(checkpoint).strip() != "":
            ckpt_id = str(checkpoint).strip()
            resolved = resolve_checkpoint_path(self.runs_dir, ckpt_id)
            if resolved is None:
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_id}")
            model = self.model_cache.load(resolved)

        resolved_seed = sanitize_seed(seed) or _random_seed()
        env = FastBalatroVecEnv(
            num_envs=1,
            back_keys=[back],
            stakes=[stake],
            seed=secrets.randbits(31),
            num_threads=1,
            max_steps=2500,
            max_free_moves=6,
            reward_mode="milestone",
            zero_previews=False,
            auto_reset=False,
        )
        batch = env.reset([resolved_seed])
        session_id = uuid.uuid4().hex[:12]

        session = WatchSession(
            session_id=session_id,
            checkpoint=ckpt_id,
            back=back,
            stake=stake,
            seed=resolved_seed,
            greedy=bool(greedy),
            env=env,
            model=model,
            batch=batch,
        )

        with self._lock:
            self._sessions[session_id] = session
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

        return session.initial_payload()

    def step_session(self, session_id: str, steps: int = 1) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"Session not found: {session_id}")
            self._sessions.move_to_end(session_id)
        return session.step(steps=steps)
