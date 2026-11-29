"""Endless Mode evaluation: let a trained agent play past Ante 8 until GameOver."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from prnt.env import FastBalatroVecEnv
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.replay import STANDARD_DECKS, blind_name, center_name, describe_action
from prnt.seeds import SPLIT_MAP

DECK_KEYS: tuple[str, ...] = tuple(d["key"] for d in STANDARD_DECKS)


def load_model(
    ckpt_path: Path, device: torch.device, use_ema: bool = False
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
def run_endless_batch(
    model: BalatroEntityNet,
    *,
    backs: list[str],
    stake: int,
    split: str,
    limit: int,
    batch_envs: int,
    num_threads: int,
    max_steps: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    seeds = list(SPLIT_MAP[split])[:limit]
    records: list[dict[str, Any]] = []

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
                max_steps=max_steps,
                auto_reset=False,
                endless=True,
            )
            batch = env.reset(seeds=chunk)
            finished = np.zeros(k, dtype=np.bool_)
            won = np.zeros(k, dtype=np.bool_)
            ante = np.ones(k, dtype=np.float32)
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
                    ante[newly] = batch.ep_ante[newly]
                    rounds[newly] = batch.ep_rounds[newly]
                    finished |= newly

            for i, s in enumerate(chunk):
                records.append(
                    {
                        "back": back,
                        "seed": s,
                        "stake": stake,
                        "won_ante8": bool(won[i]),
                        "final_ante": int(round(float(ante[i]))),
                        "blinds_cleared": int(round(float(rounds[i]))),
                    }
                )
            offset += k
    return records


@torch.inference_mode()
def replay_endless_run(
    model: BalatroEntityNet,
    *,
    back: str,
    stake: int,
    seed: str,
    max_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    env = FastBalatroVecEnv(
        num_envs=1,
        back_keys=[back],
        stakes=[stake],
        num_threads=1,
        max_steps=max_steps,
        auto_reset=False,
        endless=True,
    )
    batch = env.reset(seeds=[seed])
    peak_hand_chips = 0.0
    max_target_cleared = 0.0
    final_jokers: list[str] = []
    prev_chips = 0.0
    prev_round = -1
    steps: list[dict[str, Any]] = []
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

        jokers_now = [center_name(str(c.get("center") or "")) for c in (areas.get("jokers") or [])]
        if jokers_now:
            final_jokers = jokers_now

        g = torch.from_numpy(batch.global_feats).to(device)
        tv = torch.from_numpy(batch.tok_valid).to(device)
        tk = torch.from_numpy(batch.tok_kind).to(device)
        tc = torch.from_numpy(batch.tok_center).to(device)
        ts = torch.from_numpy(batch.tok_slot).to(device)
        tf = torch.from_numpy(batch.tok_feats).to(device)
        pr = torch.from_numpy(batch.play_previews).to(device)
        mk = torch.from_numpy(batch.action_mask).to(device)

        logits, _, _, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
        probs = F.softmax(logits[0], dim=-1).cpu().numpy()
        act = int(logits[0].argmax().item())
        desc = describe_action(act, snap, batch.play_previews[0])
        if desc.get("preview_score"):
            peak_hand_chips = max(peak_hand_chips, float(desc["preview_score"]))

        steps.append(
            {
                "step": step_idx,
                "ante": cur_ante,
                "round": cur_round,
                "phase": str(snap.get("phase") or ""),
                "blind": cur_blind,
                "chips": cur_chips,
                "target": cur_target,
                "jokers": jokers_now,
                "action": act,
                "action_label": desc["label"],
                "prob": round(float(probs[act]), 4),
            }
        )

        phase_before = str(snap.get("phase") or "")
        batch = env.step(np.array([act], dtype=np.int64))
        step_idx += 1

        next_snap = json.loads(env.snapshot_env(0))
        next_phase = str(next_snap.get("phase") or "")
        next_chips = float((next_snap.get("game") or {}).get("chips") or 0.0)
        if next_chips > prev_chips:
            peak_hand_chips = max(peak_hand_chips, next_chips - prev_chips)
        if phase_before == "SelectingHand" and next_phase == "RoundEval":
            max_target_cleared = max(max_target_cleared, cur_target)

        if bool(batch.terminated[0] or batch.truncated[0]):
            return {
                "back": back,
                "stake": stake,
                "seed": seed,
                "won_ante8": bool(batch.ep_won[0]),
                "final_ante": int(round(float(batch.ep_ante[0]))),
                "blinds_cleared": int(round(float(batch.ep_rounds[0]))),
                "total_steps": step_idx,
                "peak_hand_chips": peak_hand_chips,
                "max_target_cleared": max_target_cleared,
                "final_jokers": final_jokers,
                "steps": steps,
            }


def main() -> None:
    p = argparse.ArgumentParser(description="Endless Mode benchmark past Ante 8.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--backs", default="all")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--split", default="TEST-1000")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--batch-envs", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=8000)
    p.add_argument("--ema", action="store_true", help="Use EMA instead of raw weights")
    p.add_argument("--top-replays", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--best-demo-out", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, step = load_model(args.checkpoint, device, use_ema=args.ema)
    backs = (
        list(DECK_KEYS)
        if args.backs.strip().lower() == "all"
        else [x.strip() for x in args.backs.split(",") if x.strip()]
    )

    t0 = time.perf_counter()
    recs = run_endless_batch(
        model,
        backs=backs,
        stake=args.stake,
        split=args.split,
        limit=args.limit,
        batch_envs=args.batch_envs,
        num_threads=args.num_threads,
        max_steps=args.max_steps,
        device=device,
    )
    dt = time.perf_counter() - t0

    winners = [r for r in recs if r["won_ante8"]]
    ante_hist = Counter(r["final_ante"] for r in recs)
    max_ante = max(r["final_ante"] for r in recs)
    max_blinds = max(r["blinds_cleared"] for r in recs)

    win_pct = 100.0 * len(winners) / len(recs)
    print(
        f"Endless Stake {args.stake} ({args.split}, {len(recs)} games across {len(backs)} decks) "
        f"in {dt:.1f}s: Ante8+ wins={len(winners)}/{len(recs)} ({win_pct:.2f}%) | "
        f"max_ante={max_ante} | max_blinds={max_blinds}",
        flush=True,
    )
    for a in sorted(k for k in ante_hist if k >= 9):
        ge = sum(v for k, v in ante_hist.items() if k >= a)
        print(f"  Reached Ante {a:2d}+: {ge:4d} runs ({100 * ge / len(recs):.2f}%)", flush=True)

    # Replay top deepest runs to get exact peak single-hand chips & Joker builds
    deepest = sorted(recs, key=lambda r: (r["final_ante"], r["blinds_cleared"]), reverse=True)[
        : args.top_replays
    ]
    detailed: list[dict[str, Any]] = []
    for r in deepest:
        rep = replay_endless_run(
            model,
            back=r["back"],
            stake=args.stake,
            seed=r["seed"],
            max_steps=args.max_steps,
            device=device,
        )
        detailed.append(rep)
    detailed.sort(
        key=lambda r: (r["final_ante"], r["blinds_cleared"], r["peak_hand_chips"]),
        reverse=True,
    )

    print("\n=== TOP ENDLESS RUNS ===", flush=True)
    for rank, r in enumerate(detailed[:5], 1):
        print(
            f"  #{rank}: {r['back']:11s} seed={r['seed']} | Ante {r['final_ante']} "
            f"({r['blinds_cleared']} blinds) | max_target={r['max_target_cleared']:,.0f} | "
            f"peak_hand={r['peak_hand_chips']:,.0f} | jokers={r['final_jokers']}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(args.checkpoint),
        "global_step": step,
        "use_ema": args.ema,
        "stake": args.stake,
        "split": args.split,
        "total_games": len(recs),
        "ante8_wins": len(winners),
        "ante8_win_rate": len(winners) / max(1, len(recs)),
        "max_ante": max_ante,
        "max_blinds": max_blinds,
        "mean_ante_all": float(np.mean([r["final_ante"] for r in recs])),
        "mean_ante_winners": float(np.mean([r["final_ante"] for r in winners])) if winners else 0.0,
        "ante_histogram": {str(k): v for k, v in sorted(ante_hist.items())},
        "top_runs": [{k: v for k, v in r.items() if k != "steps"} for r in detailed],
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved Endless report -> {args.out}", flush=True)

    if args.best_demo_out is not None and detailed:
        best = detailed[0]
        meta = {k: v for k, v in best.items() if k != "steps"}
        meta["checkpoint"] = str(args.checkpoint)
        meta["global_step"] = step
        args.best_demo_out.parent.mkdir(parents=True, exist_ok=True)
        args.best_demo_out.write_text(
            json.dumps({"meta": meta, "steps": best["steps"]}, indent=2) + "\n"
        )
        print(f"Saved #1 Endless replay -> {args.best_demo_out}", flush=True)


if __name__ == "__main__":
    main()
