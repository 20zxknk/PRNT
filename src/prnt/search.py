"""Zero-leak Determinized W-World Test-Time Boss Search (AlphaDefect-inspired PIMC rollout search).

At high-leverage late-ante blind decisions, takes the top-K candidate legal actions from the
policy, clones the public game state into K * W parallel Rust environments with Common Random
Numbers (the exact same W freshly resampled hidden deck orders & RNG streams for every candidate),
steps each candidate followed by greedy policy rollouts to blind resolution, and chooses the
candidate maximizing expected value across worlds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from prnt.env import FastBalatroVecEnv, StepBatch
from prnt.model import BalatroEntityNet
from prnt.seeds import SPLIT_MAP, WilsonCI, wilson_ci


@dataclass(frozen=True)
class SearchConfig:
    num_worlds: int = 32
    top_k: int = 6
    min_ante: int = 5
    boss_only: bool = False
    skip_top1_prob: float = 0.92
    min_cand_prob: float = 0.015
    max_rollout_steps: int = 20
    num_threads: int = 16
    max_free_moves: int = 6
    zero_previews: bool = False
    win_value: float = 8.0
    loss_value: float = -1.0


@dataclass(frozen=True)
class SearchEvalResult:
    split: str
    back: str
    stake: int
    n_seeds: int
    win_ci: WilsonCI
    mean_ante: float
    max_ante: int
    mean_rounds: float
    searches_run: int
    search_overrides: int
    outcomes: tuple[bool, ...]


class BossSearchAgent:
    """Wraps a `BalatroEntityNet` with batched Common-Random-Number W-world boss search."""

    def __init__(
        self,
        model: BalatroEntityNet,
        cfg: SearchConfig | None = None,
        *,
        device: torch.device | None = None,
        seed: int = 12345,
    ) -> None:
        self.model = model
        self.model.eval()
        self.cfg = cfg or SearchConfig()
        self.device = device or next(model.parameters()).device
        self._rng = np.random.default_rng(seed)

        max_pool = self.cfg.top_k * self.cfg.num_worlds
        self._pool = FastBalatroVecEnv(
            num_envs=max_pool,
            num_threads=min(self.cfg.num_threads, max_pool),
            max_free_moves=self.cfg.max_free_moves,
            zero_previews=self.cfg.zero_previews,
            auto_reset=False,
        )
        self.searches_run = 0
        self.search_overrides = 0

    def _should_search(self, g: np.ndarray, probs: np.ndarray, legal_count: int) -> bool:
        if legal_count < 2:
            return False
        # Only search during tactical SelectingHand play (g[1] == 1.0).
        if float(g[1]) < 0.5:
            return False
        ante = int(round(float(g[8]) * 8.0))
        if ante < self.cfg.min_ante:
            return False
        if self.cfg.boss_only and float(g[13]) < 0.5:
            return False
        if float(probs.max()) >= self.cfg.skip_top1_prob:
            return False
        return True

    @torch.inference_mode()
    def select_action(self, env: FastBalatroVecEnv, batch: StepBatch, env_idx: int = 0) -> int:
        """Choose greedy action, upgrading to W-world search on qualified late-ante blinds."""
        g = torch.from_numpy(batch.global_feats[env_idx : env_idx + 1]).to(self.device)
        tv = torch.from_numpy(batch.tok_valid[env_idx : env_idx + 1]).to(self.device)
        tk = torch.from_numpy(batch.tok_kind[env_idx : env_idx + 1]).to(self.device)
        tc = torch.from_numpy(batch.tok_center[env_idx : env_idx + 1]).to(self.device)
        ts = torch.from_numpy(batch.tok_slot[env_idx : env_idx + 1]).to(self.device)
        tf = torch.from_numpy(batch.tok_feats[env_idx : env_idx + 1]).to(self.device)
        pr = torch.from_numpy(batch.play_previews[env_idx : env_idx + 1]).to(self.device)
        mk = torch.from_numpy(batch.action_mask[env_idx : env_idx + 1]).to(self.device)

        logits, _, _, _, _ = self.model(g, tv, tk, tc, ts, tf, pr, mk)
        probs_np = F.softmax(logits[0], dim=-1).cpu().numpy()
        legal_mask = batch.action_mask[env_idx]
        legal_count = int(legal_mask.sum())
        greedy_act = int(logits[0].argmax().item())

        if not self._should_search(batch.global_feats[env_idx], probs_np, legal_count):
            return greedy_act

        return self._search_candidates(
            env, env_idx, batch.action_mask[env_idx], probs_np, greedy_act
        )

    @torch.inference_mode()
    def _search_candidates(
        self,
        env: FastBalatroVecEnv,
        env_idx: int,
        legal_mask: np.ndarray,
        probs_np: np.ndarray,
        greedy_act: int,
    ) -> int:
        # Select top-K legal candidates above probability threshold (always keep at least 2).
        legal_idx = np.flatnonzero(legal_mask)
        order = legal_idx[np.argsort(-probs_np[legal_idx])]
        cands = [int(order[0])]
        for a in order[1 : self.cfg.top_k]:
            if float(probs_np[a]) >= self.cfg.min_cand_prob or len(cands) < 2:
                cands.append(int(a))
        k = len(cands)
        if k < 2:
            return greedy_act

        w = self.cfg.num_worlds
        n_active = k * w
        snap = env.snapshot_env(env_idx)
        world_seeds = [int(self._rng.integers(1, 2**62)) for _ in range(w)]

        # Common Random Numbers: every candidate action sees the exact same W hidden worlds.
        # Use restore_env (not restore_and_encode) to skip unused root preview encoding.
        for ci in range(k):
            base = ci * w
            for wi, wseed in enumerate(world_seeds):
                self._pool.restore_env(base + wi, snap, wseed)

        # Step 1: apply each candidate action across its W worlds.
        n_pool = self._pool.num_envs
        first_acts = np.zeros(n_pool, dtype=np.int64)
        for ci, act in enumerate(cands):
            first_acts[ci * w : (ci + 1) * w] = act
        pbatch = self._pool.step(first_acts)

        cum_rew = np.zeros(n_active, dtype=np.float32)
        cum_rew += pbatch.rewards[:n_active]
        resolved = np.zeros(n_active, dtype=np.bool_)
        leaf_val = np.zeros(n_active, dtype=np.float32)

        def _check_resolved(pb: StepBatch) -> None:
            done_now = (pb.terminated[:n_active] | pb.truncated[:n_active]) & (~resolved)
            if bool(done_now.any()):
                won_now = done_now & pb.ep_won[:n_active]
                lost_now = done_now & (~pb.ep_won[:n_active])
                leaf_val[won_now] = self.cfg.win_value
                leaf_val[lost_now] = self.cfg.loss_value
                resolved[done_now] = True

        _check_resolved(pbatch)
        # Active slots still inside the blind (SelectingHand or TargetSelect).
        in_blind = (
            (pbatch.global_feats[:n_active, 1] > 0.5) | (pbatch.global_feats[:n_active, 6] > 0.5)
        ) & (~resolved)

        # Roll out until blind resolution or max_rollout_steps.
        for _ in range(self.cfg.max_rollout_steps):
            if not bool(in_blind.any()):
                break
            act_idx = np.flatnonzero(in_blind)
            gg = torch.from_numpy(pbatch.global_feats[act_idx]).to(self.device, non_blocking=True)
            ttv = torch.from_numpy(pbatch.tok_valid[act_idx]).to(self.device, non_blocking=True)
            ttk = torch.from_numpy(pbatch.tok_kind[act_idx]).to(self.device, non_blocking=True)
            ttc = torch.from_numpy(pbatch.tok_center[act_idx]).to(self.device, non_blocking=True)
            tts = torch.from_numpy(pbatch.tok_slot[act_idx]).to(self.device, non_blocking=True)
            ttf = torch.from_numpy(pbatch.tok_feats[act_idx]).to(self.device, non_blocking=True)
            ppr = torch.from_numpy(pbatch.play_previews[act_idx]).to(self.device, non_blocking=True)
            mmk = torch.from_numpy(pbatch.action_mask[act_idx]).to(self.device, non_blocking=True)

            sub_logits, _, _, _, _ = self.model(gg, ttv, ttk, ttc, tts, ttf, ppr, mmk)
            sub_acts = sub_logits.argmax(dim=-1).cpu().numpy()

            step_acts = np.zeros(n_pool, dtype=np.int64)
            step_acts[act_idx] = sub_acts
            pbatch = self._pool.step(step_acts)
            cum_rew[act_idx] += pbatch.rewards[act_idx]
            _check_resolved(pbatch)
            in_blind = (
                (pbatch.global_feats[:n_active, 1] > 0.5)
                | (pbatch.global_feats[:n_active, 6] > 0.5)
            ) & (~resolved)

        # Evaluate all surviving (non-terminal) leaves with the appropriate critic head.
        need_eval = np.flatnonzero(~resolved)
        if need_eval.size > 0:
            gg = torch.from_numpy(pbatch.global_feats[need_eval]).to(self.device, non_blocking=True)
            ttv = torch.from_numpy(pbatch.tok_valid[need_eval]).to(self.device, non_blocking=True)
            ttk = torch.from_numpy(pbatch.tok_kind[need_eval]).to(self.device, non_blocking=True)
            ttc = torch.from_numpy(pbatch.tok_center[need_eval]).to(self.device, non_blocking=True)
            tts = torch.from_numpy(pbatch.tok_slot[need_eval]).to(self.device, non_blocking=True)
            ttf = torch.from_numpy(pbatch.tok_feats[need_eval]).to(self.device, non_blocking=True)
            ppr = torch.from_numpy(pbatch.play_previews[need_eval]).to(
                self.device, non_blocking=True
            )
            mmk = torch.from_numpy(pbatch.action_mask[need_eval]).to(self.device, non_blocking=True)
            _, vt, vm, _, _ = self.model(gg, ttv, ttk, ttc, tts, ttf, ppr, mmk)
            vt_np = vt.cpu().numpy()
            vm_np = vm.cpu().numpy()
            is_mac = pbatch.is_macro[need_eval]
            leaf_est = np.where(is_mac, vm_np, vt_np)
            leaf_val[need_eval] = cum_rew[need_eval] + leaf_est

        cand_scores = leaf_val.reshape(k, w).mean(axis=1)
        best_idx = int(np.argmax(cand_scores))
        chosen = cands[best_idx]

        self.searches_run += 1
        if chosen != greedy_act:
            self.search_overrides += 1
        return chosen


@torch.inference_mode()
def evaluate_with_search(
    model: BalatroEntityNet,
    *,
    split: str = "DEV-500",
    limit: int = 100,
    back: str = "b_red",
    stake: int = 8,
    search_cfg: SearchConfig | None = None,
    batch_envs: int = 64,
    device: torch.device | None = None,
    seed: int = 12345,
) -> SearchEvalResult:
    """Evaluate `model` with batched outer rollouts + W-world boss search on qualified turns."""
    cfg = search_cfg or SearchConfig()
    dev = device or next(model.parameters()).device
    agent = BossSearchAgent(model, cfg, device=dev, seed=seed)
    seeds = list(SPLIT_MAP[split])[:limit]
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
            num_threads=min(cfg.num_threads, k),
            max_free_moves=cfg.max_free_moves,
            zero_previews=cfg.zero_previews,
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

            g = torch.from_numpy(batch.global_feats[active_idx]).to(dev, non_blocking=True)
            tv = torch.from_numpy(batch.tok_valid[active_idx]).to(dev, non_blocking=True)
            tk = torch.from_numpy(batch.tok_kind[active_idx]).to(dev, non_blocking=True)
            tc = torch.from_numpy(batch.tok_center[active_idx]).to(dev, non_blocking=True)
            ts = torch.from_numpy(batch.tok_slot[active_idx]).to(dev, non_blocking=True)
            tf = torch.from_numpy(batch.tok_feats[active_idx]).to(dev, non_blocking=True)
            pr = torch.from_numpy(batch.play_previews[active_idx]).to(dev, non_blocking=True)
            mk = torch.from_numpy(batch.action_mask[active_idx]).to(dev, non_blocking=True)

            logits, _, _, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
            probs_batch = F.softmax(logits, dim=-1).cpu().numpy()
            greedy_batch = logits.argmax(dim=-1).cpu().numpy()
            actions[active_idx] = greedy_batch

            # Upgrade only qualified late-ante slots to W-world search.
            for local_pos, env_i in enumerate(active_idx):
                ei = int(env_i)
                legal_cnt = int(batch.action_mask[ei].sum())
                if agent._should_search(batch.global_feats[ei], probs_batch[local_pos], legal_cnt):
                    actions[ei] = agent._search_candidates(
                        env,
                        ei,
                        batch.action_mask[ei],
                        probs_batch[local_pos],
                        int(greedy_batch[local_pos]),
                    )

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

    wins = sum(outcomes)
    return SearchEvalResult(
        split=split,
        back=back,
        stake=stake,
        n_seeds=total,
        win_ci=wilson_ci(wins, total),
        mean_ante=float(np.mean(antes)),
        max_ante=int(max(antes)),
        mean_rounds=float(np.mean(rounds)),
        searches_run=agent.searches_run,
        search_overrides=agent.search_overrides,
        outcomes=tuple(outcomes),
    )
