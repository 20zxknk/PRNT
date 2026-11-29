"""Live Steam Balatro bridge (`BalatroBot` JSON-RPC + `jackdaw.bridge.LiveAdapter`).

Streams live actions from a trained :class:`~prnt.model.BalatroEntityNet`
checkpoint (or a random baseline with ``--checkpoint none``) to a running Steam
copy of Balatro with the BalatroBot mod installed, locally or over a network tunnel.

Architecture:
- :class:`UrllibLiveBackend`: stdlib-only HTTP JSON-RPC 2.0 client compatible with
  :class:`jackdaw.bridge.LiveAdapter` (no extra HTTP dependencies required).
- :class:`LiveAdapter` keeps a shadow ``jackdaw.core.Game`` in strict lockstep
  with the live BalatroBot instance (handling animation settling, cash-out race
  guards, known deviations, and ``Legality.BALATROBOT`` filtering).
- A 1-env :class:`~prnt.env.FastBalatroVecEnv` mirrors the shadow run
  so :class:`~prnt.model.BalatroEntityNet` receives byte-identical
  ``global_feats``, ``tok_*``, ``play_previews``, and ``action_mask`` tensors as
  in training, including the 2-step ``TargetSelect`` sub-phase for targeted
  Tarot/Spectral consumables and Arcana/Spectral booster packs.

Usage::

    uv run python -m prnt.live_steam \\
        --checkpoint path/to/latest.pt \\
        --url http://127.0.0.1:12346 \\
        --deck b_red --stake 1 --seed "" --delay 0.4 --games 1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from jackdaw.bridge.backend import (
    DECK_FROM_BOT,
    STAKE_FROM_BOT,
    RPCError,
    to_bot_add_params,
)
from jackdaw.bridge.live import DECK_TO_BOT, STAKE_TO_BOT, LiveAdapter, VetoedActionError
from jackdaw.core import Game, Legality
from jackdaw.core.game import _to_json
from jackdaw.engine.actions import (
    Action,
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

from prnt.env import (
    ACTION_DIM,
    NUM_SUBSETS,
    FastBalatroVecEnv,
    StepBatch,
    load_subset_table,
)
from prnt.model import BalatroEntityNet, ModelConfig

# ---------------------------------------------------------------------------
# Fixed semantic action-space offsets matching crates/balatro-fast/src/constants.rs
# ---------------------------------------------------------------------------

MAX_HAND_TOKENS = 16
MAX_JOKER_TOKENS = 12
MAX_CONSUMABLE_TOKENS = 6
MAX_SHOP_CARD_TOKENS = 6
MAX_VOUCHER_TOKENS = 4
MAX_BOOSTER_TOKENS = 4
MAX_PACK_TOKENS = 6

ACT_PLAY_START = 0
ACT_DISCARD_START = ACT_PLAY_START + NUM_SUBSETS  # 637

ACT_META_START = ACT_DISCARD_START + NUM_SUBSETS  # 1274
ACT_SELECT_BLIND = ACT_META_START  # 1274
ACT_SKIP_BLIND = ACT_META_START + 1  # 1275
ACT_REROLL_BOSS = ACT_META_START + 2  # 1276
ACT_CASH_OUT = ACT_META_START + 3  # 1277
ACT_REROLL_SHOP = ACT_META_START + 4  # 1278
ACT_NEXT_ROUND = ACT_META_START + 5  # 1279
ACT_SKIP_PACK = ACT_META_START + 6  # 1280
ACT_SORT_HAND_RANK = ACT_META_START + 7  # 1281
ACT_SORT_HAND_SUIT = ACT_META_START + 8  # 1282

ACT_BUY_SHOP_START = ACT_META_START + 9  # 1283 (+6)
ACT_BUY_AND_USE_START = ACT_BUY_SHOP_START + MAX_SHOP_CARD_TOKENS  # 1289 (+6)
ACT_REDEEM_VOUCHER_START = ACT_BUY_AND_USE_START + MAX_SHOP_CARD_TOKENS  # 1295 (+4)
ACT_OPEN_BOOSTER_START = ACT_REDEEM_VOUCHER_START + MAX_VOUCHER_TOKENS  # 1299 (+4)
ACT_PICK_PACK_START = ACT_OPEN_BOOSTER_START + MAX_BOOSTER_TOKENS  # 1303 (+6)
ACT_SELL_JOKER_START = ACT_PICK_PACK_START + MAX_PACK_TOKENS  # 1309 (+12)
ACT_SELL_CONSUMABLE_START = ACT_SELL_JOKER_START + MAX_JOKER_TOKENS  # 1321 (+6)
ACT_USE_CONSUMABLE_START = ACT_SELL_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS  # 1327 (+6)

ACT_SWAP_JOKER_RIGHT_START = ACT_USE_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS  # 1333 (+11)
ACT_SWAP_HAND_RIGHT_START = ACT_SWAP_JOKER_RIGHT_START + (MAX_JOKER_TOKENS - 1)  # 1344 (+15)

ACT_TARGET_CARD_START = ACT_SWAP_HAND_RIGHT_START + (MAX_HAND_TOKENS - 1)  # 1359 (+16)
ACT_CONFIRM_TARGET = ACT_TARGET_CARD_START + MAX_HAND_TOKENS  # 1375
ACT_CANCEL_TARGET = ACT_CONFIRM_TARGET + 1  # 1376

assert ACT_CANCEL_TARGET + 1 == ACTION_DIM == 1377

# Canonical 637-subset table loaded directly from the Rust extension so indices match 100%.
_SUBSET_MEMBERSHIP, _SUBSET_LENS = load_subset_table()
SUBSET_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(int(c) for c in np.flatnonzero(_SUBSET_MEMBERSHIP[s])) for s in range(NUM_SUBSETS)
)

_SUIT_GLYPHS: dict[str, str] = {
    "Spades": "♠",
    "Hearts": "♥",
    "Clubs": "♣",
    "Diamonds": "♦",
}
_RANK_SHORT: dict[str, str] = {
    "Ace": "A",
    "King": "K",
    "Queen": "Q",
    "Jack": "J",
}


# ---------------------------------------------------------------------------
# Stdlib-only BalatroBot HTTP JSON-RPC 2.0 Backend
# ---------------------------------------------------------------------------


class UrllibLiveBackend:
    """Stdlib-only JSON-RPC 2.0 HTTP backend for BalatroBot (compatible with ``LiveAdapter``).

    Matches :class:`jackdaw.bridge.LiveBackend`'s protocol without requiring ``httpx``:
    handles JSON-RPC request/error envelopes, ``add`` enum translation, ``jackdaw serve``
    auto-detection via the ``Server`` header, and the ``cash_out_wait`` guard for live
    Balatro animations.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 12346,
        *,
        url: str | None = None,
        timeout: float = 30.0,
        cash_out_wait: float = 1.0,
    ) -> None:
        self.url = url.rstrip("/") if url else f"http://{host}:{port}"
        self.timeout = float(timeout)
        self.cash_out_wait = float(cash_out_wait)
        #: True when connected to ``jackdaw serve``, False for live Steam BalatroBot.
        self.simulator: bool | None = None
        self._next_id = 0
        self._answered = 0.0

    def __repr__(self) -> str:
        return f"UrllibLiveBackend({self.url!r})"

    def handle(self, method: str, params: dict[str, Any] | None) -> dict[str, Any]:
        rpc_params = dict(params or {})
        if method == "add" and rpc_params:
            rpc_params = to_bot_add_params(rpc_params)

        self._next_id += 1
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": rpc_params,
            "id": self._next_id,
        }
        body = json.dumps(payload).encode("utf-8")

        if method == "cash_out" and not self.simulator and self._answered > 0.0:
            left = self.cash_out_wait - (time.monotonic() - self._answered)
            if left > 0:
                time.sleep(left)

        req = urllib.request.Request(
            self.url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                server_hdrs = resp.headers.get_all("Server") or []
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(err_body)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and "error" in parsed:
                err = parsed["error"]
                raise RPCError(
                    code=int(err.get("code", -32000)),
                    message=str(err.get("message", f"HTTP {exc.code}")),
                    data=err.get("data", {}) if isinstance(err.get("data"), dict) else {},
                ) from exc
            raise ConnectionError(
                f"BalatroBot HTTP {exc.code} from {self.url} on {method!r}: {err_body[:200]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Cannot reach BalatroBot at {self.url} ({exc.reason}). "
                "Is Steam Balatro running with BalatroBot loaded (or SSH tunnel active)?"
            ) from exc

        self._answered = time.monotonic()
        if self.simulator is None:
            self.simulator = any(h.lower().startswith("jackdaw") for h in server_hdrs)

        data = json.loads(raw) if raw.strip() else {}
        if "error" in data:
            err = data["error"]
            raise RPCError(
                code=int(err.get("code", -32000)),
                message=str(err.get("message", "Unknown RPC error")),
                data=err.get("data", {}) if isinstance(err.get("data"), dict) else {},
            )
        result = data.get("result", {})
        return result if isinstance(result, dict) else {"value": result}

    def health(self) -> dict[str, Any]:
        """Check whether BalatroBot is reachable and responding."""
        return self.handle("health", {})

    def close(self) -> None:
        """No persistent socket pool to close; kept for API parity with LiveBackend."""
        return None


# ---------------------------------------------------------------------------
# Deck & stake normalization
# ---------------------------------------------------------------------------


def normalize_deck(deck: str) -> tuple[str, str]:
    """Return ``(back_key, bot_deck_enum)``, accepting either ``b_red`` or ``RED``."""
    raw = deck.strip()
    upper = raw.upper()
    if upper in DECK_FROM_BOT:
        return DECK_FROM_BOT[upper], upper
    lower = raw.lower()
    if lower in DECK_TO_BOT:
        return lower, DECK_TO_BOT[lower]
    if f"b_{lower}" in DECK_TO_BOT:
        key = f"b_{lower}"
        return key, DECK_TO_BOT[key]
    valid = ", ".join(sorted(DECK_TO_BOT))
    raise ValueError(f"Unknown deck {deck!r}. Expected one of: {valid} (or RED..ERRATIC).")


def normalize_stake(stake: int | str) -> tuple[int, str]:
    """Return ``(stake_int, bot_stake_enum)``, accepting ``1..8`` or ``WHITE..GOLD``."""
    if isinstance(stake, int):
        if stake in STAKE_TO_BOT:
            return stake, STAKE_TO_BOT[stake]
        raise ValueError(f"Unknown stake {stake!r}. Expected 1..8 or WHITE..GOLD.")
    raw = str(stake).strip()
    if raw.isdigit():
        num = int(raw)
        if num in STAKE_TO_BOT:
            return num, STAKE_TO_BOT[num]
    upper = raw.upper()
    if upper in STAKE_FROM_BOT:
        return STAKE_FROM_BOT[upper], upper
    raise ValueError(f"Unknown stake {stake!r}. Expected 1..8 or WHITE..GOLD.")


# ---------------------------------------------------------------------------
# Action-ID translation (0..1376) & BalatroBot legality mask filtering
# ---------------------------------------------------------------------------


@dataclass
class PendingTargetState:
    """Tracks an active 2-step ``TargetSelect`` sub-phase in the shadow env."""

    kind: str  # "use_consumable" | "pick_pack"
    index: int

    def build_action(self, targets: tuple[int, ...]) -> Action:
        if self.kind == "use_consumable":
            return UseConsumable(card_index=self.index, target_indices=targets)
        if self.kind == "pick_pack":
            return PickPackCard(card_index=self.index, target_indices=targets)
        raise ValueError(f"Unknown PendingTargetState kind: {self.kind!r}")


def action_id_to_jackdaw_action(
    action_id: int,
    *,
    targets: tuple[int, ...] | None = None,
) -> Action:
    """Decode a semantic action ID ``0..1358`` into the exact ``jackdaw.engine.actions`` object.

    Raises :class:`ValueError` for out-of-range IDs or ``TargetSelect`` sub-phase IDs
    (``1359..1376``), which are resolved via :class:`PendingTargetState` before emitting
    a single ``UseConsumable`` / ``PickPackCard`` call to BalatroBot.
    """
    if action_id < 0 or action_id >= ACTION_DIM:
        raise ValueError(f"Action ID {action_id} out of range 0..{ACTION_DIM - 1}")

    if action_id < ACT_DISCARD_START:
        return PlayHand(card_indices=SUBSET_INDICES[action_id - ACT_PLAY_START])
    if action_id < ACT_META_START:
        return Discard(card_indices=SUBSET_INDICES[action_id - ACT_DISCARD_START])

    if action_id == ACT_SELECT_BLIND:
        return SelectBlind()
    if action_id == ACT_SKIP_BLIND:
        return SkipBlind()
    if action_id == ACT_REROLL_BOSS:
        return RerollBoss()
    if action_id == ACT_CASH_OUT:
        return CashOut()
    if action_id == ACT_REROLL_SHOP:
        return Reroll()
    if action_id == ACT_NEXT_ROUND:
        return NextRound()
    if action_id == ACT_SKIP_PACK:
        return SkipPack()
    if action_id == ACT_SORT_HAND_RANK:
        return SortHand(mode="rank")
    if action_id == ACT_SORT_HAND_SUIT:
        return SortHand(mode="suit")

    if ACT_BUY_SHOP_START <= action_id < ACT_BUY_AND_USE_START:
        return BuyCard(shop_index=action_id - ACT_BUY_SHOP_START)
    if ACT_BUY_AND_USE_START <= action_id < ACT_REDEEM_VOUCHER_START:
        return BuyAndUse(shop_index=action_id - ACT_BUY_AND_USE_START, target_indices=targets)
    if ACT_REDEEM_VOUCHER_START <= action_id < ACT_OPEN_BOOSTER_START:
        return RedeemVoucher(card_index=action_id - ACT_REDEEM_VOUCHER_START)
    if ACT_OPEN_BOOSTER_START <= action_id < ACT_PICK_PACK_START:
        return OpenBooster(card_index=action_id - ACT_OPEN_BOOSTER_START)
    if ACT_PICK_PACK_START <= action_id < ACT_SELL_JOKER_START:
        return PickPackCard(card_index=action_id - ACT_PICK_PACK_START, target_indices=targets)
    if ACT_SELL_JOKER_START <= action_id < ACT_SELL_CONSUMABLE_START:
        return SellCard(area="jokers", card_index=action_id - ACT_SELL_JOKER_START)
    if ACT_SELL_CONSUMABLE_START <= action_id < ACT_USE_CONSUMABLE_START:
        return SellCard(area="consumables", card_index=action_id - ACT_SELL_CONSUMABLE_START)
    if ACT_USE_CONSUMABLE_START <= action_id < ACT_SWAP_JOKER_RIGHT_START:
        return UseConsumable(
            card_index=action_id - ACT_USE_CONSUMABLE_START, target_indices=targets
        )
    if ACT_SWAP_JOKER_RIGHT_START <= action_id < ACT_SWAP_HAND_RIGHT_START:
        return SwapJokersRight(idx=action_id - ACT_SWAP_JOKER_RIGHT_START)
    if ACT_SWAP_HAND_RIGHT_START <= action_id < ACT_TARGET_CARD_START:
        return SwapHandRight(idx=action_id - ACT_SWAP_HAND_RIGHT_START)

    raise ValueError(
        f"Action ID {action_id} is a TargetSelect sub-phase action (1359..1376); "
        "handle via PendingTargetState."
    )


def is_target_select_obs(global_feats: np.ndarray) -> bool:
    """Return True when the Rust encoder reports the active ``TargetSelect`` sub-phase."""
    return bool(float(global_feats[6]) > 0.5)


def selected_targets_from_obs(tok_valid: np.ndarray, tok_feats: np.ndarray) -> tuple[int, ...]:
    """Read the exact ascending hand-target indices selected in the shadow env."""
    return tuple(
        i for i in range(MAX_HAND_TOKENS) if bool(tok_valid[i]) and float(tok_feats[i, 4]) > 0.5
    )


def filter_balatrobot_mask(
    raw_mask: np.ndarray,
    legal_actions: list[Any],
    *,
    pending_target: PendingTargetState | None = None,
    selected_targets: tuple[int, ...] = (),
    veto_reason_fn: Callable[[Action], str | None] | None = None,
) -> np.ndarray:
    """Filter a ``(1377,)`` FastBalatroVecEnv mask against BalatroBot legality & vetoes.

    - During ``TargetSelect`` (``pending_target is not None``): preserves target card
      additions and cancel, and checks ``veto_reason_fn`` on ``ACT_CONFIRM_TARGET`` if given.
    - Outside ``TargetSelect``: intersects ``raw_mask`` with ``legal_actions`` (obtained from
      ``LiveAdapter.get_legal_actions()`` or ``Game.legal_actions(Legality.BALATROBOT)``),
      always masking out sim-only actions (``RerollBoss`` and ``BuyAndUse``).
    """
    mask = np.asarray(raw_mask, dtype=np.bool_)
    if mask.shape != (ACTION_DIM,):
        raise ValueError(f"Expected raw_mask shape ({ACTION_DIM},), got {mask.shape}")

    out = np.zeros(ACTION_DIM, dtype=np.bool_)

    if pending_target is not None:
        out[ACT_TARGET_CARD_START:ACTION_DIM] = mask[ACT_TARGET_CARD_START:ACTION_DIM]
        if out[ACT_CONFIRM_TARGET] and veto_reason_fn is not None:
            candidate = pending_target.build_action(selected_targets)
            if veto_reason_fn(candidate) is not None:
                out[ACT_CONFIRM_TARGET] = False
                if not bool(out.any()):
                    out[ACT_CANCEL_TARGET] = True
        return out

    allow_play = False
    allow_discard = False

    for act in legal_actions:
        if isinstance(act, PlayHand):
            allow_play = True
        elif isinstance(act, Discard):
            allow_discard = True
        elif isinstance(act, SelectBlind):
            out[ACT_SELECT_BLIND] = mask[ACT_SELECT_BLIND]
        elif isinstance(act, SkipBlind):
            out[ACT_SKIP_BLIND] = mask[ACT_SKIP_BLIND]
        elif isinstance(act, CashOut):
            out[ACT_CASH_OUT] = mask[ACT_CASH_OUT]
        elif isinstance(act, Reroll):
            out[ACT_REROLL_SHOP] = mask[ACT_REROLL_SHOP]
        elif isinstance(act, NextRound):
            out[ACT_NEXT_ROUND] = mask[ACT_NEXT_ROUND]
        elif isinstance(act, SkipPack):
            out[ACT_SKIP_PACK] = mask[ACT_SKIP_PACK]
        elif isinstance(act, SortHand):
            if act.mode == "rank":
                out[ACT_SORT_HAND_RANK] = mask[ACT_SORT_HAND_RANK]
            elif act.mode == "suit":
                out[ACT_SORT_HAND_SUIT] = mask[ACT_SORT_HAND_SUIT]
        elif isinstance(act, BuyCard):
            if 0 <= act.shop_index < MAX_SHOP_CARD_TOKENS:
                aid = ACT_BUY_SHOP_START + act.shop_index
                out[aid] = mask[aid]
        elif isinstance(act, RedeemVoucher):
            if 0 <= act.card_index < MAX_VOUCHER_TOKENS:
                aid = ACT_REDEEM_VOUCHER_START + act.card_index
                out[aid] = mask[aid]
        elif isinstance(act, OpenBooster):
            if 0 <= act.card_index < MAX_BOOSTER_TOKENS:
                aid = ACT_OPEN_BOOSTER_START + act.card_index
                out[aid] = mask[aid]
        elif isinstance(act, PickPackCard):
            if 0 <= act.card_index < MAX_PACK_TOKENS:
                aid = ACT_PICK_PACK_START + act.card_index
                out[aid] = mask[aid]
        elif isinstance(act, SellCard):
            if act.area == "jokers" and 0 <= act.card_index < MAX_JOKER_TOKENS:
                aid = ACT_SELL_JOKER_START + act.card_index
                out[aid] = mask[aid]
            elif act.area == "consumables" and 0 <= act.card_index < MAX_CONSUMABLE_TOKENS:
                aid = ACT_SELL_CONSUMABLE_START + act.card_index
                out[aid] = mask[aid]
        elif isinstance(act, UseConsumable):
            if 0 <= act.card_index < MAX_CONSUMABLE_TOKENS:
                aid = ACT_USE_CONSUMABLE_START + act.card_index
                out[aid] = mask[aid]
        elif isinstance(act, SwapJokersRight):
            if 0 <= act.idx < MAX_JOKER_TOKENS - 1:
                aid = ACT_SWAP_JOKER_RIGHT_START + act.idx
                out[aid] = mask[aid]
        elif isinstance(act, SwapHandRight):
            if 0 <= act.idx < MAX_HAND_TOKENS - 1:
                aid = ACT_SWAP_HAND_RIGHT_START + act.idx
                out[aid] = mask[aid]
        # RerollBoss and BuyAndUse are intentionally never enabled (sim-only).

    if allow_play:
        out[ACT_PLAY_START:ACT_DISCARD_START] = mask[ACT_PLAY_START:ACT_DISCARD_START]
    if allow_discard:
        out[ACT_DISCARD_START:ACT_META_START] = mask[ACT_DISCARD_START:ACT_META_START]

    # Explicitly zero sim-only slots even if a caller passed vanilla legal actions.
    out[ACT_REROLL_BOSS] = False
    out[ACT_BUY_AND_USE_START:ACT_REDEEM_VOUCHER_START] = False
    return out


# ---------------------------------------------------------------------------
# Human-readable formatting for live move telemetry
# ---------------------------------------------------------------------------


def _fmt_card(card: Any, idx: int) -> str:
    if getattr(card, "face_down", False):
        return f"?#{idx}"
    suit = getattr(card, "suit", None)
    rank = getattr(card, "rank", None)
    if suit and rank:
        r = _RANK_SHORT.get(rank, str(rank))
        s = _SUIT_GLYPHS.get(suit, suit[0])
        return f"{r}{s}"
    key = getattr(card, "key", None)
    return str(key) if key else f"#{idx}"


def _fmt_hand_indices(indices: tuple[int, ...], game: Game | None) -> str:
    if game is None:
        return "[" + ", ".join(str(i) for i in indices) + "]"
    hand = game.hand
    parts = [_fmt_card(hand[i], i) if 0 <= i < len(hand) else f"#{i}" for i in indices]
    return "[" + ", ".join(parts) + "]"


def format_action_label(
    action_id: int,
    game: Game | None = None,
    *,
    pending_target: PendingTargetState | None = None,
    targets: tuple[int, ...] | None = None,
) -> str:
    """Format an action ID cleanly for live console output."""
    if ACT_TARGET_CARD_START <= action_id < ACT_CONFIRM_TARGET:
        idx = action_id - ACT_TARGET_CARD_START
        return f"Target {_fmt_hand_indices((idx,), game)}"
    if action_id == ACT_CONFIRM_TARGET:
        if pending_target is not None:
            t_str = _fmt_hand_indices(targets or (), game)
            prefix = "UseConsumable" if pending_target.kind == "use_consumable" else "PickPack"
            return f"Confirm {prefix}[{pending_target.index}] -> {t_str}"
        return "ConfirmTarget"
    if action_id == ACT_CANCEL_TARGET:
        return "CancelTarget"

    act = action_id_to_jackdaw_action(action_id, targets=targets)
    if isinstance(act, PlayHand):
        return f"Play {_fmt_hand_indices(act.card_indices, game)}"
    if isinstance(act, Discard):
        return f"Discard {_fmt_hand_indices(act.card_indices, game)}"
    if isinstance(act, SelectBlind):
        return "SelectBlind"
    if isinstance(act, SkipBlind):
        return "SkipBlind"
    if isinstance(act, RerollBoss):
        return "RerollBoss"
    if isinstance(act, CashOut):
        return "CashOut"
    if isinstance(act, Reroll):
        return "RerollShop"
    if isinstance(act, NextRound):
        return "NextRound"
    if isinstance(act, SkipPack):
        return "SkipPack"
    if isinstance(act, SortHand):
        return f"SortHand({act.mode})"
    if isinstance(act, BuyCard):
        name = (
            f" ({game.shop_jokers[act.shop_index].key})"
            if game is not None and act.shop_index < len(game.shop_jokers)
            else ""
        )
        return f"BuyShop[{act.shop_index}]{name}"
    if isinstance(act, BuyAndUse):
        return f"BuyAndUse[{act.shop_index}]"
    if isinstance(act, RedeemVoucher):
        name = (
            f" ({game.shop_vouchers[act.card_index].key})"
            if game is not None and act.card_index < len(game.shop_vouchers)
            else ""
        )
        return f"RedeemVoucher[{act.card_index}]{name}"
    if isinstance(act, OpenBooster):
        name = (
            f" ({game.shop_boosters[act.card_index].key})"
            if game is not None and act.card_index < len(game.shop_boosters)
            else ""
        )
        return f"OpenBooster[{act.card_index}]{name}"
    if isinstance(act, PickPackCard):
        name = (
            f" ({game.pack_cards[act.card_index].key})"
            if game is not None and act.card_index < len(game.pack_cards)
            else ""
        )
        t_part = f" -> {_fmt_hand_indices(act.target_indices, game)}" if act.target_indices else ""
        return f"PickPack[{act.card_index}]{name}{t_part}"
    if isinstance(act, SellCard):
        if act.area == "jokers":
            name = (
                f" ({game.jokers[act.card_index].key})"
                if game is not None and act.card_index < len(game.jokers)
                else ""
            )
            return f"SellJoker[{act.card_index}]{name}"
        name = (
            f" ({game.consumables[act.card_index].key})"
            if game is not None and act.card_index < len(game.consumables)
            else ""
        )
        return f"SellConsumable[{act.card_index}]{name}"
    if isinstance(act, UseConsumable):
        name = (
            f" ({game.consumables[act.card_index].key})"
            if game is not None and act.card_index < len(game.consumables)
            else ""
        )
        t_part = f" -> {_fmt_hand_indices(act.target_indices, game)}" if act.target_indices else ""
        return f"UseConsumable[{act.card_index}]{name}{t_part}"
    if isinstance(act, SwapJokersRight):
        return f"SwapJoker({act.idx}<->{act.idx + 1})"
    if isinstance(act, SwapHandRight):
        return f"SwapHand({act.idx}<->{act.idx + 1})"
    return str(act)


# ---------------------------------------------------------------------------
# Checkpoint loading & policy inference
# ---------------------------------------------------------------------------


def load_policy(
    checkpoint: str | Path | None,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[BalatroEntityNet | None, dict[str, Any]]:
    """Load a trained :class:`BalatroEntityNet` checkpoint (EMA preferred), or None for random."""
    if checkpoint is None or str(checkpoint).strip().lower() in ("", "none"):
        return None, {"mode": "random", "weight_source": "random"}

    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    dev = torch.device(device)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)

    valid_cfg_fields = {f.name for f in dataclasses.fields(ModelConfig)}
    raw_cfg = ckpt.get("model_config") if isinstance(ckpt, dict) else None
    if isinstance(raw_cfg, dict):
        filtered_cfg = {k: v for k, v in raw_cfg.items() if k in valid_cfg_fields}
        mcfg = ModelConfig(**filtered_cfg)
    else:
        mcfg = ModelConfig()

    if isinstance(ckpt, dict):
        if use_ema and "ema" in ckpt and ckpt["ema"] is not None:
            state_dict = ckpt["ema"]
            weight_source = "ema"
        elif "model" in ckpt and ckpt["model"] is not None:
            state_dict = ckpt["model"]
            weight_source = "model"
        else:
            state_dict = ckpt
            weight_source = "raw"
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt).__name__}")

    model = BalatroEntityNet(mcfg)
    model.load_state_dict(state_dict)
    model.to(dev)
    model.eval()

    meta = {
        "checkpoint": str(path),
        "weight_source": weight_source,
        "global_step": ckpt.get("global_step") if isinstance(ckpt, dict) else None,
        "update_idx": ckpt.get("update_idx") if isinstance(ckpt, dict) else None,
        "best_win_rate": ckpt.get("best_win_rate") if isinstance(ckpt, dict) else None,
        "device": str(dev),
    }
    return model, meta


@torch.inference_mode()
def select_action(
    model: BalatroEntityNet | None,
    obs: dict[str, np.ndarray],
    filtered_mask: np.ndarray,
    *,
    device: torch.device,
    greedy: bool = True,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
    top_k: int = 3,
) -> tuple[int, list[tuple[int, float]]]:
    """Compute action probabilities and choose one legal action ID + top-k ``(action_id, prob)``."""
    legal_ids = np.flatnonzero(filtered_mask)
    if legal_ids.size == 0:
        raise RuntimeError("No legal BalatroBot actions available in filtered action_mask")

    if model is None:
        gen = rng or np.random.default_rng()
        chosen = int(gen.choice(legal_ids))
        uniform_p = 1.0 / float(legal_ids.size)
        top_ids = [chosen] + [int(x) for x in legal_ids if int(x) != chosen][: max(0, top_k - 1)]
        return chosen, [(aid, uniform_p) for aid in top_ids]

    g = torch.from_numpy(obs["global_feats"][None]).to(device)
    tv = torch.from_numpy(obs["tok_valid"][None]).to(device)
    tk = torch.from_numpy(obs["tok_kind"][None]).to(device)
    tc = torch.from_numpy(obs["tok_center"][None]).to(device)
    ts = torch.from_numpy(obs["tok_slot"][None]).to(device)
    tf = torch.from_numpy(obs["tok_feats"][None]).to(device)
    pr = torch.from_numpy(obs["play_previews"][None]).to(device)
    mk = torch.from_numpy(filtered_mask[None]).to(device)

    logits, _, _, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
    logits_1d = logits[0]
    temp = max(float(temperature), 1e-4)
    probs = F.softmax(logits_1d / temp, dim=-1)
    # Zero out any numerical residual on masked actions and renormalize.
    probs = probs * mk[0].float()
    probs_sum = float(probs.sum().item())
    if probs_sum <= 0.0:
        probs = mk[0].float() / float(legal_ids.size)
    else:
        probs = probs / probs_sum

    k = min(top_k, int(legal_ids.size))
    top_vals, top_idx = torch.topk(probs, k=k)
    top_list = [(int(top_idx[i].item()), float(top_vals[i].item())) for i in range(k)]

    if greedy:
        chosen = top_list[0][0]
    else:
        probs_np = probs.cpu().numpy().astype(np.float64)
        probs_np /= probs_np.sum()
        gen = rng or np.random.default_rng()
        chosen = int(gen.choice(ACTION_DIM, p=probs_np))

    return chosen, top_list


# ---------------------------------------------------------------------------
# Shadow FastBalatroVecEnv synchronization helpers
# ---------------------------------------------------------------------------


def _batch_to_obs_dict(batch: StepBatch) -> dict[str, np.ndarray]:
    return {
        "global_feats": batch.global_feats[0],
        "tok_valid": batch.tok_valid[0],
        "tok_kind": batch.tok_kind[0],
        "tok_center": batch.tok_center[0],
        "tok_slot": batch.tok_slot[0],
        "tok_feats": batch.tok_feats[0],
        "play_previews": batch.play_previews[0],
        "action_mask": batch.action_mask[0],
    }


def _game_snapshot_json(game: Game) -> str:
    """Return canonical JSON snapshot string for ``game``."""
    inner = getattr(game, "_g", None)
    if inner is not None and hasattr(inner, "snapshot"):
        return str(inner.snapshot())
    return json.dumps(_to_json(game.to_dict()))


def sync_shadow_env(shadow_env: FastBalatroVecEnv, game: Game) -> dict[str, np.ndarray]:
    """Synchronize ``shadow_env[0]`` to ``game`` and return its exact zero-leak observation dict.

    Uses ``restore_env`` + ``resample_and_encode`` (guaranteed byte-identical observation &
    leak-free play previews) followed by a second ``restore_env`` to preserve the exact
    un-resampled RNG & deck order for subsequent hash-locked steps.
    """
    snap = _game_snapshot_json(game)
    shadow_env.restore_env(0, snap)
    obs = shadow_env.resample_and_encode(0, 0)
    shadow_env.restore_env(0, snap)
    return obs


# ---------------------------------------------------------------------------
# Live game runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveGameSummary:
    """Outcome summary of one live Steam Balatro game."""

    seed: str
    deck: str
    stake: int
    won: bool
    ante: int
    rounds: int
    chips: float
    dollars: int
    live_moves: int
    shadow_steps: int
    elapsed_sec: float


def _adapter_legal_actions(adapter: Any) -> list[Any]:
    if hasattr(adapter, "get_legal_actions"):
        return list(adapter.get_legal_actions())
    return list(adapter.game.legal_actions(Legality.BALATROBOT))


def _adapter_veto_reason(adapter: Any, action: Action) -> str | None:
    fn = getattr(adapter, "veto_reason", None)
    if callable(fn):
        return fn(action)
    if adapter.game.bot_request(action) is None:
        return f"BB-SIM-ONLY: {type(action).__name__} has no BalatroBot request"
    return None


def play_live_game(
    adapter: Any,
    model: BalatroEntityNet | None,
    *,
    deck: str = "b_red",
    stake: int | str = 1,
    seed: str | None = None,
    attach: bool = False,
    device: str | torch.device = "cpu",
    greedy: bool = True,
    temperature: float = 1.0,
    delay: float = 0.4,
    max_steps: int = 2500,
    max_free_moves: int = 6,
    zero_previews: bool = False,
    endless: bool = False,
    verbose: bool = True,
    rng: np.random.Generator | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> LiveGameSummary:
    """Play one full Balatro run on ``adapter`` using ``model`` (or random if None).

    Works identically with ``LiveAdapter(UrllibLiveBackend(...))`` (live Steam) and
    ``LiveAdapter(SimBackend())`` (in-process BalatroBot simulator for testing).
    """
    back_key, bot_deck = normalize_deck(deck)
    stake_int, bot_stake = normalize_stake(stake)
    clean_seed = seed.strip() if isinstance(seed, str) and seed.strip() else None
    dev = torch.device(device)
    t0 = time.monotonic()

    if attach:
        adapter.attach()
    else:
        adapter.start(bot_deck, bot_stake, clean_seed)

    game: Game = adapter.game
    actual_seed = str(game.seed)
    start_info = getattr(adapter, "start_params", {}) or {}
    actual_back = str(start_info.get("back") or back_key)
    actual_stake = int(start_info.get("stake_level") or stake_int)
    if actual_back not in DECK_TO_BOT:
        actual_back = "b_red"

    shadow_env = FastBalatroVecEnv(
        num_envs=1,
        back_keys=[actual_back],
        stakes=[actual_stake],
        num_threads=1,
        max_steps=max(10_000, max_steps * 4),
        max_free_moves=max_free_moves,
        zero_previews=zero_previews,
        auto_reset=False,
        endless=endless,
    )
    batch = shadow_env.reset(seeds=[actual_seed])
    if shadow_env.state_hash(0) == game.state_hash():
        obs = _batch_to_obs_dict(batch)
    else:
        obs = sync_shadow_env(shadow_env, game)

    if verbose:
        mode_str = "greedy" if greedy else f"sample(T={temperature:g})"
        policy_str = "random" if model is None else f"BalatroEntityNet ({mode_str})"
        print(
            f"=== Starting live run | deck={actual_back} stake={actual_stake} "
            f"seed={actual_seed} | policy={policy_str} ===",
            flush=True,
        )

    pending_target: PendingTargetState | None = None
    live_moves = 0
    shadow_steps = 0

    while not bool(adapter.done) and live_moves < max_steps:
        if not endless and bool(adapter.won):
            break
        game = adapter.game
        in_target_select = pending_target is not None and is_target_select_obs(obs["global_feats"])
        if not in_target_select:
            pending_target = None

        selected_targets = (
            selected_targets_from_obs(obs["tok_valid"], obs["tok_feats"])
            if pending_target is not None
            else ()
        )
        legal_actions = [] if pending_target is not None else _adapter_legal_actions(adapter)
        filtered_mask = filter_balatrobot_mask(
            obs["action_mask"],
            legal_actions,
            pending_target=pending_target,
            selected_targets=selected_targets,
            veto_reason_fn=lambda a: _adapter_veto_reason(adapter, a),
        )
        if not bool(filtered_mask.any()):
            # Defensive resync if the shadow mask drifted out of step with the live adapter.
            pending_target = None
            obs = sync_shadow_env(shadow_env, game)
            legal_actions = _adapter_legal_actions(adapter)
            filtered_mask = filter_balatrobot_mask(obs["action_mask"], legal_actions)
            if not bool(filtered_mask.any()):
                raise RuntimeError(
                    f"No legal BalatroBot actions at phase={game.phase.value}, "
                    f"ante={game.ante}, round={game.round}"
                )

        # Pick an action, masking out any subset-specific veto (e.g. S07) if encountered.
        working_mask = filtered_mask.copy()
        while True:
            action_id, top3 = select_action(
                model,
                obs,
                working_mask,
                device=dev,
                greedy=greedy,
                temperature=temperature,
                rng=rng,
                top_k=3,
            )

            # ---- Case 1: Inside 2-step TargetSelect sub-phase ----
            if pending_target is not None:
                if action_id == ACT_CONFIRM_TARGET:
                    jackdaw_action = pending_target.build_action(selected_targets)
                    if _adapter_veto_reason(adapter, jackdaw_action) is not None:
                        working_mask[action_id] = False
                        if not bool(working_mask.any()):
                            working_mask[ACT_CANCEL_TARGET] = True
                        continue
                    try:
                        _execute_live_move(
                            adapter,
                            jackdaw_action,
                            action_id=action_id,
                            top3=top3,
                            live_moves=live_moves + 1,
                            pending_target=pending_target,
                            targets=selected_targets,
                            verbose=verbose,
                        )
                    except VetoedActionError:
                        working_mask[action_id] = False
                        if not bool(working_mask.any()):
                            working_mask[ACT_CANCEL_TARGET] = True
                        continue

                    live_moves += 1
                    shadow_steps += 1
                    batch = shadow_env.step(np.array([action_id], dtype=np.int64))
                    pending_target = None
                    obs = (
                        _batch_to_obs_dict(batch)
                        if shadow_env.state_hash(0) == adapter.game.state_hash()
                        else sync_shadow_env(shadow_env, adapter.game)
                    )
                    if delay > 0.0 and not bool(adapter.done):
                        sleep_fn(delay)
                    break

                # Shadow-only sub-step: add target card or cancel target select.
                shadow_steps += 1
                batch = shadow_env.step(np.array([action_id], dtype=np.int64))
                obs = _batch_to_obs_dict(batch)
                if action_id == ACT_CANCEL_TARGET or not is_target_select_obs(obs["global_feats"]):
                    pending_target = None
                break

            # ---- Case 2: Consumable / Pack pick (may enter TargetSelect or execute now) ----
            if (ACT_USE_CONSUMABLE_START <= action_id < ACT_SWAP_JOKER_RIGHT_START) or (
                ACT_PICK_PACK_START <= action_id < ACT_SELL_JOKER_START
            ):
                is_cons = ACT_USE_CONSUMABLE_START <= action_id < ACT_SWAP_JOKER_RIGHT_START
                idx = (
                    action_id - ACT_USE_CONSUMABLE_START
                    if is_cons
                    else action_id - ACT_PICK_PACK_START
                )
                shadow_steps += 1
                batch = shadow_env.step(np.array([action_id], dtype=np.int64))
                next_obs = _batch_to_obs_dict(batch)

                if is_target_select_obs(next_obs["global_feats"]):
                    pending_target = PendingTargetState(
                        kind="use_consumable" if is_cons else "pick_pack",
                        index=idx,
                    )
                    obs = next_obs
                    break

                # Untargeted consumable or pack pick: execute immediately on live Steam.
                jackdaw_action = action_id_to_jackdaw_action(action_id, targets=None)
                try:
                    _execute_live_move(
                        adapter,
                        jackdaw_action,
                        action_id=action_id,
                        top3=top3,
                        live_moves=live_moves + 1,
                        verbose=verbose,
                    )
                except VetoedActionError:
                    obs = sync_shadow_env(shadow_env, adapter.game)
                    working_mask[action_id] = False
                    if not bool(working_mask.any()):
                        raise
                    continue

                live_moves += 1
                obs = (
                    next_obs
                    if shadow_env.state_hash(0) == adapter.game.state_hash()
                    else sync_shadow_env(shadow_env, adapter.game)
                )
                if delay > 0.0 and not bool(adapter.done):
                    sleep_fn(delay)
                break

            # ---- Case 3: Direct 1-step action ----
            jackdaw_action = action_id_to_jackdaw_action(action_id)
            if _adapter_veto_reason(adapter, jackdaw_action) is not None:
                working_mask[action_id] = False
                if not bool(working_mask.any()):
                    raise RuntimeError(
                        f"All legal actions vetoed at phase={game.phase.value}, ante={game.ante}"
                    )
                continue

            try:
                _execute_live_move(
                    adapter,
                    jackdaw_action,
                    action_id=action_id,
                    top3=top3,
                    live_moves=live_moves + 1,
                    verbose=verbose,
                )
            except VetoedActionError:
                working_mask[action_id] = False
                if not bool(working_mask.any()):
                    raise
                continue

            live_moves += 1
            shadow_steps += 1
            batch = shadow_env.step(np.array([action_id], dtype=np.int64))
            obs = (
                _batch_to_obs_dict(batch)
                if shadow_env.state_hash(0) == adapter.game.state_hash()
                else sync_shadow_env(shadow_env, adapter.game)
            )
            if delay > 0.0 and not bool(adapter.done):
                sleep_fn(delay)
            break

    final_game = adapter.game
    elapsed = time.monotonic() - t0
    summary = LiveGameSummary(
        seed=actual_seed,
        deck=actual_back,
        stake=actual_stake,
        won=bool(adapter.won),
        ante=int(final_game.ante),
        rounds=int(final_game.round),
        chips=float(final_game.chips),
        dollars=int(final_game.dollars),
        live_moves=live_moves,
        shadow_steps=shadow_steps,
        elapsed_sec=elapsed,
    )
    if verbose:
        outcome = "WIN!" if summary.won else "GAME OVER"
        print(
            f"=== {outcome} | seed={summary.seed} | Ante {summary.ante} Round {summary.rounds} "
            f"| Chips {summary.chips:,.0f} | ${summary.dollars} "
            f"| {summary.live_moves} moves in {summary.elapsed_sec:.1f}s ===",
            flush=True,
        )
    return summary


def _execute_live_move(
    adapter: Any,
    jackdaw_action: Action,
    *,
    action_id: int,
    top3: list[tuple[int, float]],
    live_moves: int,
    pending_target: PendingTargetState | None = None,
    targets: tuple[int, ...] | None = None,
    verbose: bool = True,
) -> None:
    """Log the chosen move + top-3 probabilities and step ``adapter``."""
    if verbose:
        g = adapter.game
        chosen_lbl = format_action_label(
            action_id, g, pending_target=pending_target, targets=targets
        )
        top_str = ", ".join(
            f"{format_action_label(aid, g, pending_target=pending_target, targets=targets)} "
            f"{100.0 * p:.1f}%"
            for aid, p in top3
        )
        blind_chips = g.blind.chips if g.blind is not None else 0.0
        chips_str = f"{g.chips:,.0f}/{blind_chips:,.0f}" if blind_chips > 0 else f"{g.chips:,.0f}"
        extra = (
            f" | H:{g.hands_left} D:{g.discards_left}" if g.phase.value == "selecting_hand" else ""
        )
        print(
            f"[move {live_moves:03d} | A{g.ante} R{g.round} | {g.phase.value} | "
            f"${g.dollars} | {chips_str}{extra}] {chosen_lbl}  ||  top3: {top_str}",
            flush=True,
        )
    adapter.step(jackdaw_action)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m prnt.live_steam",
        description=(
            "Watch a trained BalatroEntityNet checkpoint play live Steam Balatro via BalatroBot."
        ),
    )
    p.add_argument(
        "--checkpoint",
        default="none",
        help="Path to a trained .pt checkpoint (or 'none' for random baseline).",
    )
    p.add_argument(
        "--url",
        default=None,
        help="Full BalatroBot JSON-RPC URL (e.g. http://127.0.0.1:12346). Overrides --host/--port.",
    )
    p.add_argument("--host", default="127.0.0.1", help="BalatroBot host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=12346, help="BalatroBot port (default: 12346).")
    p.add_argument(
        "--deck",
        default="b_red",
        help="Deck key (b_red..b_erratic) or BalatroBot name (RED..ERRATIC). Default: b_red.",
    )
    p.add_argument(
        "--stake",
        default="1",
        help="Stake level 1..8 or WHITE..GOLD. Default: 1 (White Stake).",
    )
    p.add_argument(
        "--seed",
        default="",
        help="Optional Balatro seed string (empty string = random seed).",
    )
    p.add_argument(
        "--attach",
        action="store_true",
        help="Attach to an untouched run at Ante 1 Round 0 instead of starting a new run.",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=0.4,
        help="Seconds to pause between live Steam moves (default: 0.4).",
    )
    p.add_argument(
        "--games",
        type=int,
        default=1,
        help="Number of games to play back-to-back (default: 1).",
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Torch device for policy inference: cpu or cuda (default: cpu).",
    )
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--greedy",
        action="store_true",
        default=True,
        help="Argmax policy over legal BalatroBot actions (default).",
    )
    mode_group.add_argument(
        "--sample",
        action="store_true",
        default=False,
        help="Sample actions from softmax(logits / temperature) instead of argmax.",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature when --sample is set (default: 1.0).",
    )
    p.add_argument(
        "--no-ema",
        action="store_true",
        help="Load raw ckpt['model'] weights instead of ckpt['ema'].",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=2500,
        help="Safety cap on live moves per game (default: 2500).",
    )
    p.add_argument(
        "--max-free-moves",
        type=int,
        default=6,
        help="Per-turn free-move cap for SortHand / SwapHand / SwapJoker (default: 6).",
    )
    p.add_argument(
        "--zero-previews",
        action="store_true",
        help="Zero play-preview features (only for models trained with --zero-previews).",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP JSON-RPC request timeout in seconds (default: 30.0).",
    )
    p.add_argument(
        "--cash-out-wait",
        type=float,
        default=1.0,
        help="Seconds to wait before cash_out for live round-total settling (default: 1.0).",
    )
    p.add_argument(
        "--bundle-dir",
        default=None,
        help="Optional directory to write jackdaw lockstep repro bundles on divergence.",
    )
    p.add_argument(
        "--endless",
        action="store_true",
        help="Keep playing past the Ante 8 win (Endless Mode) until Game Over.",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress per-move log output.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.attach and args.games > 1:
        parser.error("--attach only supports --games 1")

    greedy = not bool(args.sample)
    model, meta = load_policy(
        args.checkpoint,
        device=args.device,
        use_ema=not bool(args.no_ema),
    )
    if not args.quiet:
        if model is None:
            print("Policy: random baseline (--checkpoint none)", flush=True)
        else:
            step_str = (
                f", step={meta['global_step']:,}" if meta.get("global_step") is not None else ""
            )
            print(
                f"Policy: {meta['checkpoint']} (weights={meta['weight_source']}, "
                f"device={meta['device']}{step_str})",
                flush=True,
            )

    backend = UrllibLiveBackend(
        host=args.host,
        port=args.port,
        url=args.url,
        timeout=args.timeout,
        cash_out_wait=args.cash_out_wait,
    )
    if not args.quiet:
        print(f"Connecting to BalatroBot at {backend.url} ...", flush=True)
    health = backend.health()
    if not args.quiet:
        print(f"BalatroBot healthy: {health}", flush=True)

    adapter = LiveAdapter(
        backend,
        bundle_dir=args.bundle_dir,
        label="prnt",
    )

    summaries: list[LiveGameSummary] = []
    try:
        for game_idx in range(1, max(1, int(args.games)) + 1):
            if not args.quiet and args.games > 1:
                print(f"\n--- Game {game_idx}/{args.games} ---", flush=True)
            game_seed = args.seed if (game_idx == 1 or not args.seed) else ""
            summary = play_live_game(
                adapter,
                model,
                deck=args.deck,
                stake=args.stake,
                seed=game_seed,
                attach=bool(args.attach and game_idx == 1),
                device=args.device,
                greedy=greedy,
                temperature=args.temperature,
                delay=args.delay,
                max_steps=args.max_steps,
                max_free_moves=args.max_free_moves,
                zero_previews=args.zero_previews,
                endless=args.endless,
                verbose=not args.quiet,
            )
            summaries.append(summary)
    finally:
        backend.close()

    if len(summaries) > 1 and not args.quiet:
        wins = sum(1 for s in summaries if s.won)
        mean_ante = float(np.mean([s.ante for s in summaries]))
        mean_rounds = float(np.mean([s.rounds for s in summaries]))
        print(
            f"\n=== Session summary ({len(summaries)} games): "
            f"wins={wins}/{len(summaries)} ({100.0 * wins / len(summaries):.1f}%) "
            f"| mean_ante={mean_ante:.2f} | mean_rounds={mean_rounds:.2f} ===",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
