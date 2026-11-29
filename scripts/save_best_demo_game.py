"""Find and save the best Gold Stake (or any stake) Ante 8 winning game for demo / video replay.

Scans frozen seeds across one or all 15 decks, selects the winning run with the most exciting
showcase metrics (hardest Ante 8 Boss / highest peak single-hand score / Joker lineup), and saves
both a top-winners index AND a full step-by-step replay JSON to `demos/`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from prnt.env import FastBalatroVecEnv
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.replay import (
    STANDARD_DECKS,
    blind_name,
    center_name,
    describe_action,
)
from prnt.seeds import SPLIT_MAP

DECK_KEYS: tuple[str, ...] = tuple(d["key"] for d in STANDARD_DECKS)


def load_model(
    ckpt_path: Path, device: torch.device, use_ema: bool = True
) -> tuple[BalatroEntityNet, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = BalatroEntityNet(cfg).to(device)
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(cleaned)
    model.eval()
    return model, int(ckpt.get("global_step", 0))


@torch.inference_mode()
def find_winning_seeds(
    model: BalatroEntityNet,
    *,
    backs: list[str],
    stake: int,
    split: str,
    limit: int,
    batch_envs: int,
    num_threads: int,
    device: torch.device,
) -> list[tuple[str, str, float]]:
    """Return list of `(back, seed, rounds)` for every greedy winning run."""
    seeds = list(SPLIT_MAP[split])[:limit]
    winners: list[tuple[str, str, float]] = []

    for back in backs:
        offset = 0
        while offset < len(seeds):
            chunk = seeds[offset : offset + batch_envs]
            k = len(chunk)
            env = FastBalatroVecEnv(
                num_envs=k,
                back_keys=[back],
                stakes=[stake],
                num_threads=min(num_threads, k),
                auto_reset=False,
            )
            batch = env.reset(seeds=chunk)
            finished = np.zeros(k, dtype=np.bool_)
            won = np.zeros(k, dtype=np.bool_)
            rounds = np.zeros(k, dtype=np.float32)

            while not bool(finished.all()):
                active = np.flatnonzero(~finished)
                actions = np.zeros(k, dtype=np.int64)
                g = torch.from_numpy(batch.global_feats[active]).to(device)
                tv = torch.from_numpy(batch.tok_valid[active]).to(device)
                tk = torch.from_numpy(batch.tok_kind[active]).to(device)
                tc = torch.from_numpy(batch.tok_center[active]).to(device)
                ts = torch.from_numpy(batch.tok_slot[active]).to(device)
                tf = torch.from_numpy(batch.tok_feats[active]).to(device)
                pr = torch.from_numpy(batch.play_previews[active]).to(device)
                mk = torch.from_numpy(batch.action_mask[active]).to(device)
                logits, _, _, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
                actions[active] = logits.argmax(dim=-1).cpu().numpy()
                batch = env.step(actions)
                newly = (~finished) & (batch.terminated | batch.truncated)
                if bool(newly.any()):
                    won[newly] = batch.ep_won[newly]
                    rounds[newly] = batch.ep_rounds[newly]
                    finished |= newly

            for i, s in enumerate(chunk):
                if bool(won[i]):
                    winners.append((back, s, float(rounds[i])))
            offset += k
    return winners


@torch.inference_mode()
def record_full_game(
    model: BalatroEntityNet,
    *,
    back: str,
    stake: int,
    seed: str,
    device: torch.device,
) -> dict[str, Any]:
    """Replay one exact seed step-by-step and record highlights + full action trace."""
    env = FastBalatroVecEnv(
        num_envs=1,
        back_keys=[back],
        stakes=[stake],
        num_threads=1,
        auto_reset=False,
    )
    batch = env.reset(seeds=[seed])
    steps: list[dict[str, Any]] = []
    peak_hand_chips = 0.0
    ante8_boss = ""
    ante8_target = 0.0
    final_jokers: list[str] = []
    final_dollars = 0.0
    prev_chips = 0.0
    prev_round = -1

    step_idx = 0
    while True:
        snap = json.loads(env.snapshot_env(0))
        game = snap.get("game") or {}
        rr = snap.get("round_resets") or {}
        blind_raw = snap.get("blind") or {}
        areas = snap.get("areas") or {}

        cur_ante = int(round(float(rr.get("ante") or 1)))
        cur_round = int(round(float(game.get("round") or 0)))
        cur_chips = float(game.get("chips") or 0.0)
        cur_target = float(blind_raw.get("chips") or 0.0)
        cur_blind_key = str(blind_raw.get("key") or "")
        cur_blind = blind_name(cur_blind_key) if cur_blind_key else ""

        if cur_round != prev_round:
            prev_chips = 0.0
            prev_round = cur_round
        if cur_chips > prev_chips:
            peak_hand_chips = max(peak_hand_chips, cur_chips - prev_chips)
        prev_chips = cur_chips

        if cur_ante == 8 and bool(blind_raw.get("boss")):
            ante8_boss = cur_blind
            ante8_target = max(ante8_target, cur_target)

        jokers_now = [center_name(str(c.get("center") or "")) for c in (areas.get("jokers") or [])]
        if jokers_now:
            final_jokers = jokers_now
        final_dollars = float(game.get("dollars") or final_dollars)

        g = torch.from_numpy(batch.global_feats).to(device)
        tv = torch.from_numpy(batch.tok_valid).to(device)
        tk = torch.from_numpy(batch.tok_kind).to(device)
        tc = torch.from_numpy(batch.tok_center).to(device)
        ts = torch.from_numpy(batch.tok_slot).to(device)
        tf = torch.from_numpy(batch.tok_feats).to(device)
        pr = torch.from_numpy(batch.play_previews).to(device)
        mk = torch.from_numpy(batch.action_mask).to(device)

        logits, v_tac, v_mac, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
        probs = F.softmax(logits[0], dim=-1).cpu().numpy()
        act = int(logits[0].argmax().item())
        desc = describe_action(act, snap, batch.play_previews[0])
        if desc.get("preview_score"):
            peak_hand_chips = max(peak_hand_chips, float(desc["preview_score"]))

        top5_idx = np.argsort(-probs)[:5]
        top5 = [
            {
                "action": int(a),
                "label": describe_action(int(a), snap, batch.play_previews[0])["label"],
                "prob": round(float(probs[a]), 4),
            }
            for a in top5_idx
            if bool(batch.action_mask[0, a]) and float(probs[a]) > 1e-4
        ]

        steps.append(
            {
                "step": step_idx,
                "ante": cur_ante,
                "round": cur_round,
                "phase": str(snap.get("phase") or ""),
                "blind": cur_blind,
                "chips": cur_chips,
                "target": cur_target,
                "dollars": final_dollars,
                "jokers": jokers_now,
                "action": act,
                "action_label": desc["label"],
                "prob": round(float(probs[act]), 4),
                "v_tac": round(float(v_tac[0].item()), 3),
                "v_mac": round(float(v_mac[0].item()), 3),
                "top5": top5,
            }
        )

        batch = env.step(np.array([act], dtype=np.int64))
        step_idx += 1
        if bool(batch.terminated[0] or batch.truncated[0]):
            end_snap = json.loads(env.snapshot_env(0))
            end_chips = float((end_snap.get("game") or {}).get("chips") or 0.0)
            if end_chips > prev_chips:
                peak_hand_chips = max(peak_hand_chips, end_chips - prev_chips)
            won = bool(batch.ep_won[0])
            ep_ante = float(batch.ep_ante[0])
            ep_rounds = float(batch.ep_rounds[0])
            break

    return {
        "back": back,
        "stake": stake,
        "seed": seed,
        "won": won,
        "final_ante": ep_ante,
        "final_rounds": ep_rounds,
        "total_steps": step_idx,
        "ante8_boss": ante8_boss,
        "ante8_target": ante8_target,
        "peak_hand_chips": peak_hand_chips,
        "final_dollars": final_dollars,
        "final_jokers": final_jokers,
        "steps": steps,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Find & save best winning Balatro game for demo.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--backs", default="all", help="Comma-separated back keys or 'all'")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--split", default="DEV-500")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--batch-envs", type=int, default=64)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--cpu", action="store_true", help="Force CPU so GPU training is untouched")
    p.add_argument("--no-ema", action="store_true", help="Use raw model weights instead of EMA")
    p.add_argument("--out-dir", type=Path, default=Path("demos"))
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model, step = load_model(args.checkpoint, device, use_ema=not args.no_ema)
    backs = (
        list(DECK_KEYS)
        if args.backs.strip().lower() == "all"
        else [x.strip() for x in args.backs.split(",") if x.strip()]
    )

    t0 = time.perf_counter()
    winners = find_winning_seeds(
        model,
        backs=backs,
        stake=args.stake,
        split=args.split,
        limit=args.limit,
        batch_envs=args.batch_envs,
        num_threads=args.num_threads,
        device=device,
    )
    print(
        f"Found {len(winners)} winning runs on Stake {args.stake} across {len(backs)} deck(s) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    if not winners:
        return

    scored: list[dict[str, Any]] = []
    for back, seed, _ in winners:
        rec = record_full_game(model, back=back, stake=args.stake, seed=seed, device=device)
        scored.append(rec)

    # Rank by hardest Ante 8 Boss (Violet Vessel 1.2M!) -> peak hand chips -> Joker count.
    scored.sort(
        key=lambda r: (
            r["ante8_target"],
            r["peak_hand_chips"],
            len(r["final_jokers"]),
        ),
        reverse=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = scored[0]
    best_meta = {k: v for k, v in best.items() if k != "steps"}
    best_meta["checkpoint"] = str(args.checkpoint)
    best_meta["global_step"] = step

    out_full = args.out_dir / f"best_stake{args.stake}_demo.json"
    out_summary = args.out_dir / f"top_stake{args.stake}_winners.json"
    out_full.write_text(json.dumps({"meta": best_meta, "steps": best["steps"]}, indent=2) + "\n")
    out_summary.write_text(
        json.dumps([{k: v for k, v in r.items() if k != "steps"} for r in scored[:15]], indent=2)
        + "\n"
    )

    print("\n=== TOP 5 GOLD STAKE DEMO CANDIDATES ===")
    for rank, r in enumerate(scored[:5], 1):
        print(
            f"  #{rank}: {r['back']:11s} seed={r['seed']} | boss={r['ante8_boss']} "
            f"(target={r['ante8_target']:,.0f}) | peak_hand={r['peak_hand_chips']:,.0f} | "
            f"steps={r['total_steps']} | jokers={r['final_jokers']}"
        )
    print(f"\nSaved full best game replay -> {out_full}")
    print(f"Saved top-15 winners index -> {out_summary}")


if __name__ == "__main__":
    main()
