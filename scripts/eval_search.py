"""Paired greedy vs. W-world determinized test-time Boss Search benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from prnt.evaluate import evaluate_model
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.search import SearchConfig, evaluate_with_search
from prnt.seeds import mcnemar_exact


def load_model(ckpt_path: Path, device: torch.device, use_ema: bool = True) -> BalatroEntityNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = BalatroEntityNet(cfg).to(device)
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(cleaned)
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="Paired greedy vs. W-world boss search evaluation.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--split", default="DEV-500")
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--back", default="b_red")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--min-ante", type=int, default=5)
    p.add_argument("--boss-only", action="store_true")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device, use_ema=not args.no_ema)

    t0 = time.perf_counter()
    greedy = evaluate_model(
        model,
        split=args.split,
        limit=args.seeds,
        back=args.back,
        stake=args.stake,
        batch_envs=min(128, args.seeds),
        num_threads=args.num_threads,
        device=device,
    )
    t_greedy = time.perf_counter() - t0
    print(
        f"[GREEDY] {args.back} S{args.stake} ({args.split}, n={args.seeds}): "
        f"{greedy.win_ci.format_pct()} | ante={greedy.mean_ante:.2f} "
        f"rounds={greedy.mean_rounds:.2f} ({t_greedy:.1f}s)",
        flush=True,
    )

    scfg = SearchConfig(
        num_worlds=args.worlds,
        top_k=args.top_k,
        min_ante=args.min_ante,
        boss_only=args.boss_only,
        num_threads=args.num_threads,
    )
    t1 = time.perf_counter()
    searched = evaluate_with_search(
        model,
        split=args.split,
        limit=args.seeds,
        back=args.back,
        stake=args.stake,
        search_cfg=scfg,
        device=device,
    )
    t_search = time.perf_counter() - t1
    mc = mcnemar_exact(greedy.outcomes, searched.outcomes)

    print(
        f"[SEARCH W={args.worlds} K={args.top_k} ante>={args.min_ante} "
        f"boss_only={args.boss_only}] {args.back} S{args.stake} ({args.split}, n={args.seeds}): "
        f"{searched.win_ci.format_pct()} | ante={searched.mean_ante:.2f} "
        f"rounds={searched.mean_rounds:.2f} | searches={searched.searches_run} "
        f"overrides={searched.search_overrides} ({t_search:.1f}s)",
        flush=True,
    )
    print(
        f"[PAIRED MCNEMAR] delta={100 * (searched.win_ci.rate - greedy.win_ci.rate):+.2f} pp | "
        f"b(search_only)={mc.b_only_wins} c(greedy_only)={mc.a_only_wins} "
        f"p={mc.p_value:.4f}",
        flush=True,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "checkpoint": str(args.checkpoint),
                    "split": args.split,
                    "back": args.back,
                    "stake": args.stake,
                    "n_seeds": args.seeds,
                    "search_config": {
                        "worlds": args.worlds,
                        "top_k": args.top_k,
                        "min_ante": args.min_ante,
                        "boss_only": args.boss_only,
                    },
                    "greedy": {
                        "wins": greedy.win_ci.wins,
                        "win_rate": greedy.win_ci.rate,
                        "ci_low": greedy.win_ci.low,
                        "ci_high": greedy.win_ci.high,
                        "mean_ante": greedy.mean_ante,
                        "mean_rounds": greedy.mean_rounds,
                        "elapsed_s": round(t_greedy, 2),
                    },
                    "search": {
                        "wins": searched.win_ci.wins,
                        "win_rate": searched.win_ci.rate,
                        "ci_low": searched.win_ci.low,
                        "ci_high": searched.win_ci.high,
                        "mean_ante": searched.mean_ante,
                        "mean_rounds": searched.mean_rounds,
                        "searches_run": searched.searches_run,
                        "search_overrides": searched.search_overrides,
                        "elapsed_s": round(t_search, 2),
                    },
                    "mcnemar": {
                        "search_only_wins": mc.b_only_wins,
                        "greedy_only_wins": mc.a_only_wins,
                        "p_value": mc.p_value,
                    },
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
