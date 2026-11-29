"""Fast batched greedy evaluator over frozen seed splits (`DEV-500`, `TEST-1000`, `FINAL-3000`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from prnt.env import FastBalatroVecEnv
from prnt.model import BalatroEntityNet
from prnt.seeds import SPLIT_MAP, WilsonCI, wilson_ci


@dataclass(frozen=True)
class FastEvalResult:
    split: str
    n_seeds: int
    win_ci: WilsonCI
    mean_ante: float
    max_ante: int
    mean_rounds: float
    outcomes: tuple[bool, ...]


@torch.inference_mode()
def evaluate_model(
    model: BalatroEntityNet,
    *,
    split: str = "DEV-500",
    limit: int | None = None,
    back: str = "b_red",
    stake: int = 1,
    batch_envs: int = 32,
    num_threads: int = 4,
    max_free_moves: int = 6,
    zero_previews: bool = False,
    device: torch.device | None = None,
) -> FastEvalResult:
    """Evaluate `model` greedily (argmax over legal logits) on a locked seed split."""
    was_training = model.training
    model.eval()
    dev = device or next(model.parameters()).device

    seeds = list(SPLIT_MAP[split])
    if limit is not None:
        seeds = seeds[:limit]
    total = len(seeds)

    outcomes: list[bool] = []
    antes: list[float] = []
    rounds: list[float] = []

    offset = 0
    while offset < total:
        chunk = seeds[offset : offset + batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(
            num_envs=k,
            back_keys=[back],
            stakes=[stake],
            num_threads=min(num_threads, k),
            max_free_moves=max_free_moves,
            zero_previews=zero_previews,
            auto_reset=False,
        )
        batch = env.reset(seeds=chunk)
        finished = np.zeros(k, dtype=np.bool_)
        chunk_won = np.zeros(k, dtype=np.bool_)
        chunk_ante = np.ones(k, dtype=np.float32)
        chunk_rounds = np.zeros(k, dtype=np.float32)

        while not bool(finished.all()):
            active_idx = np.flatnonzero(~finished)
            actions = np.zeros(k, dtype=np.int64)

            # Run batched forward pass only on active (unfinished) envs.
            g = torch.from_numpy(batch.global_feats[active_idx]).to(dev, non_blocking=True)
            tv = torch.from_numpy(batch.tok_valid[active_idx]).to(dev, non_blocking=True)
            tk = torch.from_numpy(batch.tok_kind[active_idx]).to(dev, non_blocking=True)
            tc = torch.from_numpy(batch.tok_center[active_idx]).to(dev, non_blocking=True)
            ts = torch.from_numpy(batch.tok_slot[active_idx]).to(dev, non_blocking=True)
            tf = torch.from_numpy(batch.tok_feats[active_idx]).to(dev, non_blocking=True)
            pr = torch.from_numpy(batch.play_previews[active_idx]).to(dev, non_blocking=True)
            mk = torch.from_numpy(batch.action_mask[active_idx]).to(dev, non_blocking=True)

            logits, _, _, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
            greedy = logits.argmax(dim=-1).cpu().numpy()
            actions[active_idx] = greedy

            batch = env.step(actions)
            newly_done = (~finished) & (batch.terminated | batch.truncated)
            if bool(newly_done.any()):
                chunk_won[newly_done] = batch.ep_won[newly_done]
                chunk_ante[newly_done] = batch.ep_ante[newly_done]
                chunk_rounds[newly_done] = batch.ep_rounds[newly_done]
                finished |= newly_done

        outcomes.extend(bool(x) for x in chunk_won)
        antes.extend(float(x) for x in chunk_ante)
        rounds.extend(float(x) for x in chunk_rounds)
        offset += k

    if was_training:
        model.train()

    wins = sum(outcomes)
    return FastEvalResult(
        split=split,
        n_seeds=total,
        win_ci=wilson_ci(wins, total),
        mean_ante=float(np.mean(antes)),
        max_ante=int(max(antes)),
        mean_rounds=float(np.mean(rounds)),
        outcomes=tuple(outcomes),
    )
