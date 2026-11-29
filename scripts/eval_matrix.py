"""Zero-shot & multi-stake / multi-deck evaluation matrix for a BalatroEntityNet checkpoint."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from prnt.evaluate import evaluate_model
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.seeds import SPLIT_ALIASES

STAKE_NAMES: dict[int, str] = {
    1: "White",
    2: "Red",
    3: "Green",
    4: "Black",
    5: "Blue",
    6: "Purple",
    7: "Orange",
    8: "Gold",
}

ALL_DECKS: tuple[tuple[str, str], ...] = (
    ("b_red", "Red"),
    ("b_blue", "Blue"),
    ("b_yellow", "Yellow"),
    ("b_green", "Green"),
    ("b_black", "Black"),
    ("b_magic", "Magic"),
    ("b_nebula", "Nebula"),
    ("b_ghost", "Ghost"),
    ("b_abandoned", "Abandoned"),
    ("b_checkered", "Checkered"),
    ("b_zodiac", "Zodiac"),
    ("b_painted", "Painted"),
    ("b_anaglyph", "Anaglyph"),
    ("b_plasma", "Plasma"),
    ("b_erratic", "Erratic"),
)


def load_model(
    ckpt_path: Path, device: torch.device, use_ema: bool = True
) -> tuple[BalatroEntityNet, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = BalatroEntityNet(cfg).to(device)
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(cleaned)
    model.eval()
    return model, ckpt


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint across stakes and decks.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "--split",
        default="dev",
        help="Seed set: dev (for choosing checkpoints), test, or final (held out for reporting)",
    )
    p.add_argument("--stake-seeds", type=int, default=500)
    p.add_argument("--stake-deck", default="b_red")
    p.add_argument("--deck-seeds", type=int, default=100)
    p.add_argument("--gold-deck-seeds", type=int, default=0)
    p.add_argument("--batch-envs", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    args.split = SPLIT_ALIASES.get(args.split, args.split)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device, use_ema=not args.no_ema)
    step = int(ckpt.get("global_step", 0))
    print(
        f"Loaded {args.checkpoint} (step={step:,}, ema={not args.no_ema}) on {device}",
        flush=True,
    )

    stakes_rows: list[dict[str, Any]] = []
    decks_rows: list[dict[str, Any]] = []
    gold_decks_rows: list[dict[str, Any]] = []

    if args.stake_seeds > 0:
        print(
            f"\n=== All 8 Stakes on {args.stake_deck} ({args.split}, n={args.stake_seeds}) ===",
            flush=True,
        )
        for stake in range(1, 9):
            t0 = time.perf_counter()
            res = evaluate_model(
                model,
                split=args.split,
                limit=args.stake_seeds,
                back=args.stake_deck,
                stake=stake,
                batch_envs=args.batch_envs,
                num_threads=args.num_threads,
                device=device,
            )
            dt = time.perf_counter() - t0
            row = {
                "stake": stake,
                "name": STAKE_NAMES[stake],
                "n": res.n_seeds,
                "wins": res.win_ci.wins,
                "win_rate": res.win_ci.rate,
                "ci_low": res.win_ci.low,
                "ci_high": res.win_ci.high,
                "mean_ante": res.mean_ante,
                "max_ante": res.max_ante,
                "mean_rounds": res.mean_rounds,
                "elapsed_s": round(dt, 2),
            }
            stakes_rows.append(row)
            print(
                f"  Stake {stake} ({STAKE_NAMES[stake]:6s}): "
                f"{res.win_ci.rate * 100:5.2f}% ({res.win_ci.wins:3d}/{res.n_seeds}) "
                f"CI [{res.win_ci.low * 100:5.2f}%, {res.win_ci.high * 100:5.2f}%] | "
                f"ante={res.mean_ante:.2f} max={res.max_ante} "
                f"rounds={res.mean_rounds:.2f} ({dt:.1f}s)",
                flush=True,
            )

    if args.deck_seeds > 0:
        print(
            f"\n=== All 15 Decks on White Stake ({args.split}, n={args.deck_seeds}) ===",
            flush=True,
        )
        for back_key, back_name in ALL_DECKS:
            t0 = time.perf_counter()
            res = evaluate_model(
                model,
                split=args.split,
                limit=args.deck_seeds,
                back=back_key,
                stake=1,
                batch_envs=min(args.batch_envs, args.deck_seeds),
                num_threads=args.num_threads,
                device=device,
            )
            dt = time.perf_counter() - t0
            row = {
                "back": back_key,
                "name": back_name,
                "n": res.n_seeds,
                "wins": res.win_ci.wins,
                "win_rate": res.win_ci.rate,
                "ci_low": res.win_ci.low,
                "ci_high": res.win_ci.high,
                "mean_ante": res.mean_ante,
                "max_ante": res.max_ante,
                "mean_rounds": res.mean_rounds,
                "elapsed_s": round(dt, 2),
            }
            decks_rows.append(row)
            print(
                f"  {back_name:10s} ({back_key:11s}): "
                f"{res.win_ci.rate * 100:5.2f}% ({res.win_ci.wins:3d}/{res.n_seeds}) | "
                f"ante={res.mean_ante:.2f} max={res.max_ante} ({dt:.1f}s)",
                flush=True,
            )

    if args.gold_deck_seeds > 0:
        print(
            f"\n=== All 15 Decks on Gold Stake ({args.split}, n={args.gold_deck_seeds}) ===",
            flush=True,
        )
        for back_key, back_name in ALL_DECKS:
            t0 = time.perf_counter()
            res = evaluate_model(
                model,
                split=args.split,
                limit=args.gold_deck_seeds,
                back=back_key,
                stake=8,
                batch_envs=min(args.batch_envs, args.gold_deck_seeds),
                num_threads=args.num_threads,
                device=device,
            )
            dt = time.perf_counter() - t0
            row = {
                "back": back_key,
                "name": back_name,
                "n": res.n_seeds,
                "wins": res.win_ci.wins,
                "win_rate": res.win_ci.rate,
                "ci_low": res.win_ci.low,
                "ci_high": res.win_ci.high,
                "mean_ante": res.mean_ante,
                "max_ante": res.max_ante,
                "mean_rounds": res.mean_rounds,
                "elapsed_s": round(dt, 2),
            }
            gold_decks_rows.append(row)
            print(
                f"  {back_name:10s} ({back_key:11s}): "
                f"{res.win_ci.rate * 100:5.2f}% ({res.win_ci.wins:3d}/{res.n_seeds}) | "
                f"ante={res.mean_ante:.2f} max={res.max_ante} ({dt:.1f}s)",
                flush=True,
            )
        mean_gold = sum(r["win_rate"] for r in gold_decks_rows) / len(gold_decks_rows)
        mean_gold_ante = sum(r["mean_ante"] for r in gold_decks_rows) / len(gold_decks_rows)
        print(
            f"  --> 15-Deck Gold Mean: {mean_gold * 100:5.2f}% | mean_ante={mean_gold_ante:.2f}",
            flush=True,
        )

    if args.out is not None:
        payload = {
            "checkpoint": str(args.checkpoint),
            "global_step": step,
            "split": args.split,
            "stakes": stakes_rows,
            "decks_white": decks_rows,
            "decks_gold": gold_decks_rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved JSON report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
