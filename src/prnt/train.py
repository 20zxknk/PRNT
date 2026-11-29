"""From-scratch AlphaDefect-inspired Two-Timescale SMDP PPO trainer for Balatro.

Key ingredients:
- Single shared Entity Transformer (`bf16` trunk, `fp32` semantic heads & HL-Gauss critics)
- Zero-copy parallel Rust `FastBalatroVecEnv` (with leak-free exact 637-subset previews)
- Two-Timescale SMDP GAE (gamma=1.0) with independent tactical vs. macro advantage
  standardization and separate entropy bonuses (higher exploration on shops/skips)
- Hybrid Muon (hidden 2D Transformer matrices) + AdamW (embeddings, norms, heads)
- EMA model tracking & periodic locked-seed DEV-500 evaluation
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from prnt.boss_practice import BossPracticeBuffer, value_to_win_prob
from prnt.env import (
    ACTION_DIM,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
    FastBalatroVecEnv,
)
from prnt.evaluate import evaluate_model
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.ppo import (
    ModelEMA,
    build_muon_adamw_optimizers,
    compute_two_timescale_gae,
)


@dataclass
class TrainConfig:
    # Environment
    num_envs: int = 128
    num_threads: int = 4
    rollout_steps: int = 128  # Batch B = num_envs * rollout_steps (16,384 default; scale to 65k+)
    back_keys: tuple[str, ...] = ("b_red",)
    stakes: tuple[int, ...] = (1,)
    max_steps_per_ep: int = 2500
    max_free_moves: int = 6
    reward_mode: str = "milestone"
    zero_previews: bool = False
    seed: int = 42

    # Model
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    d_subset: int = 64

    # PPO & Two-Timescale SMDP GAE
    total_steps: int = 1_000_000
    gamma: float = 1.0
    lam_tac: float = 0.95
    lam_mac: float = 0.95
    ppo_epochs: int = 2
    minibatch_size: int = 2048
    microbatch_size: int = 512  # Gradient accumulation slice; stays <2.5 GB VRAM on RTX 4060
    clip_eps: float = 0.2
    target_kl: float = 0.03
    vf_coef: float = 1.0
    ent_coef_tac: float = 0.003
    ent_coef_mac: float = 0.005
    max_grad_norm: float = 1.0
    lr_muon: float = 1.0e-3
    lr_adam: float = 5.0e-4
    ema_decay: float = 0.995

    # Logging, eval & checkpoints
    run_dir: str = "runs/default"
    log_every: int = 1
    eval_every: int = 20
    eval_seeds: int = 64
    eval_batch_envs: int = 64
    eval_stake: int | None = None
    eval_all_decks: bool = False
    save_every: int = 20
    resume: str | None = None
    compile: bool = False

    # Saved-state late-ante boss practice (an ablation; off by default) & plateau LR halving
    boss_practice_prob: float = 0.0
    boss_practice_min_ante: int = 5
    boss_practice_capacity: int = 4096
    boss_practice_warmup: int = 128
    boss_practice_max_replays: int = 12
    boss_practice_capture_prob: float = 0.35
    lr_plateau_patience: int = 0
    lr_min_scale: float = 0.125


def _unwrap_model(model: Any) -> BalatroEntityNet:
    """Return the underlying `BalatroEntityNet` whether compiled or eager."""
    return getattr(model, "_orig_mod", model)


class RolloutBuffer:
    """Host-pinned rollout storage for `(T, N)` trajectories."""

    def __init__(self, t_steps: int, n_envs: int, *, pin_memory: bool = False) -> None:
        self.t_steps = t_steps
        self.n_envs = n_envs
        kw = {"pin_memory": pin_memory}

        self.global_feats = torch.zeros((t_steps, n_envs, D_GLOBAL), dtype=torch.float32, **kw)
        self.tok_valid = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.bool, **kw)
        self.tok_kind = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_center = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_slot = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_feats = torch.zeros(
            (t_steps, n_envs, MAX_TOKENS, D_TOKEN), dtype=torch.float32, **kw
        )
        # Store play_previews in bf16 on CUDA to halve RAM & PCIe transfer (2.67 GB -> 1.33 GB).
        prev_dtype = torch.bfloat16 if pin_memory else torch.float32
        self.play_previews = torch.zeros(
            (t_steps, n_envs, NUM_SUBSETS, D_PREVIEW), dtype=prev_dtype, **kw
        )
        self.action_mask = torch.zeros((t_steps, n_envs, ACTION_DIM), dtype=torch.bool, **kw)
        self.is_macro = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)

        self.actions = torch.zeros((t_steps, n_envs), dtype=torch.int64, **kw)
        self.log_probs = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.v_tac = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.v_mac = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.rewards = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.dones = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)


def _standardize_masked(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Standardize elements selected by `mask` independently; leave others untouched."""
    count = int(mask.sum().item())
    if count <= 1:
        return x
    vals = x[mask]
    mean = vals.mean()
    std = vals.std(unbiased=False).clamp(min=1e-6)
    out = x.clone()
    out[mask] = (vals - mean) / std
    return out


def ppo_update(
    model: Any,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    ema: ModelEMA,
    buf: RolloutBuffer,
    advantages: torch.Tensor,  # (T, N) on CPU
    returns: torch.Tensor,  # (T, N) on CPU
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run clipped PPO epochs with separate tactical/macro advantage norm & HL-Gauss critics."""
    raw_model = _unwrap_model(model)
    t_steps, n_envs = buf.rewards.shape
    total_b = t_steps * n_envs

    flat_is_macro = buf.is_macro.reshape(total_b)
    flat_adv = advantages.reshape(total_b)
    # AlphaDefect Section 2.3: standardize tactical & macro advantages independently.
    flat_adv = _standardize_masked(flat_adv, ~flat_is_macro)
    flat_adv = _standardize_masked(flat_adv, flat_is_macro)

    flat_ret = returns.reshape(total_b)
    flat_act = buf.actions.reshape(total_b)
    flat_old_lp = buf.log_probs.reshape(total_b)

    flat_g = buf.global_feats.reshape(total_b, D_GLOBAL)
    flat_tv = buf.tok_valid.reshape(total_b, MAX_TOKENS)
    flat_tk = buf.tok_kind.reshape(total_b, MAX_TOKENS)
    flat_tc = buf.tok_center.reshape(total_b, MAX_TOKENS)
    flat_ts = buf.tok_slot.reshape(total_b, MAX_TOKENS)
    flat_tf = buf.tok_feats.reshape(total_b, MAX_TOKENS, D_TOKEN)
    flat_pr = buf.play_previews.reshape(total_b, NUM_SUBSETS, D_PREVIEW)
    flat_mk = buf.action_mask.reshape(total_b, ACTION_DIM)

    model.train()
    mb = min(cfg.minibatch_size, total_b)
    micro = min(cfg.microbatch_size, mb)
    pg_losses: list[float] = []
    v_losses: list[float] = []
    ent_tac_list: list[float] = []
    ent_mac_list: list[float] = []
    kls: list[float] = []
    clip_fracs: list[float] = []
    early_stopped = False

    for _epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(total_b)
        for start in range(0, total_b, mb):
            mb_idx = perm[start : start + mb]
            mb_len = int(mb_idx.numel())

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            mb_kl_sum = 0.0
            mb_clip_sum = 0.0
            mb_pg_sum = 0.0
            mb_vf_sum = 0.0
            mb_tac_ent_sum = 0.0
            mb_tac_cnt = 0
            mb_mac_ent_sum = 0.0
            mb_mac_cnt = 0

            for m_start in range(0, mb_len, micro):
                idx = mb_idx[m_start : m_start + micro]
                chunk_len = int(idx.numel())
                weight = chunk_len / mb_len

                g = flat_g[idx].to(device, non_blocking=True)
                tv = flat_tv[idx].to(device, non_blocking=True)
                tk = flat_tk[idx].to(device, non_blocking=True)
                tc = flat_tc[idx].to(device, non_blocking=True)
                ts = flat_ts[idx].to(device, non_blocking=True)
                tf = flat_tf[idx].to(device, non_blocking=True)
                pr = flat_pr[idx].to(device, non_blocking=True)
                mk = flat_mk[idx].to(device, non_blocking=True)

                act = flat_act[idx].to(device, non_blocking=True)
                old_lp = flat_old_lp[idx].to(device, non_blocking=True)
                adv = flat_adv[idx].to(device, non_blocking=True)
                ret = flat_ret[idx].to(device, non_blocking=True)
                mac = flat_is_macro[idx].to(device, non_blocking=True)
                tac = ~mac

                logits, _, _, v_tac_logits, v_mac_logits = model(g, tv, tk, tc, ts, tf, pr, mk)
                log_probs_all = F.log_softmax(logits, dim=-1)
                probs_all = log_probs_all.exp()
                new_lp = log_probs_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)

                entropy = -(probs_all * log_probs_all.clamp(min=-100.0)).sum(dim=-1)

                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                with torch.no_grad():
                    mb_kl_sum += float(((ratio - 1.0) - log_ratio).sum().item())
                    mb_clip_sum += float(((ratio - 1.0).abs() > cfg.clip_eps).float().sum().item())

                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
                pg_loss = -torch.min(surr1, surr2).mean()

                v_loss_tac = raw_model.hl_gauss_loss(v_tac_logits, ret)
                v_loss_mac = raw_model.hl_gauss_loss(v_mac_logits, ret)
                v_loss = torch.where(mac, v_loss_mac, v_loss_tac).mean()

                ent_coef = torch.where(
                    mac,
                    torch.full_like(entropy, cfg.ent_coef_mac),
                    torch.full_like(entropy, cfg.ent_coef_tac),
                )
                ent_bonus = (ent_coef * entropy).mean()

                loss = (pg_loss + cfg.vf_coef * v_loss - ent_bonus) * weight
                loss.backward()

                mb_pg_sum += float(pg_loss.item()) * chunk_len
                mb_vf_sum += float(v_loss.item()) * chunk_len
                if bool(tac.any()):
                    mb_tac_ent_sum += float(entropy[tac].sum().item())
                    mb_tac_cnt += int(tac.sum().item())
                if bool(mac.any()):
                    mb_mac_ent_sum += float(entropy[mac].sum().item())
                    mb_mac_cnt += int(mac.sum().item())

            approx_kl = mb_kl_sum / mb_len
            if cfg.target_kl > 0.0 and approx_kl > 1.5 * cfg.target_kl:
                opt_muon.zero_grad(set_to_none=True)
                opt_adam.zero_grad(set_to_none=True)
                early_stopped = True
                break

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.max_grad_norm)
            opt_muon.step()
            opt_adam.step()
            ema.update(raw_model)

            pg_losses.append(mb_pg_sum / mb_len)
            v_losses.append(mb_vf_sum / mb_len)
            kls.append(approx_kl)
            clip_fracs.append(mb_clip_sum / mb_len)
            if mb_tac_cnt > 0:
                ent_tac_list.append(mb_tac_ent_sum / mb_tac_cnt)
            if mb_mac_cnt > 0:
                ent_mac_list.append(mb_mac_ent_sum / mb_mac_cnt)

        if early_stopped:
            break

    return {
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
        "ent_tac": float(np.mean(ent_tac_list)) if ent_tac_list else 0.0,
        "ent_mac": float(np.mean(ent_mac_list)) if ent_mac_list else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "early_stop": 1.0 if early_stopped else 0.0,
    }


def train(cfg: TrainConfig) -> dict[str, float]:
    """Run the full Two-Timescale SMDP PPO training loop."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    v_min, v_max = (-0.5, 8.2) if cfg.reward_mode == "milestone" else (-0.2, 1.2)
    mcfg = ModelConfig(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        d_subset=cfg.d_subset,
        value_min=v_min,
        value_max=v_max,
    )
    raw_model = BalatroEntityNet(mcfg).to(device)
    opt_muon, opt_adam = build_muon_adamw_optimizers(
        raw_model, lr_muon=cfg.lr_muon, lr_adam=cfg.lr_adam
    )
    ema = ModelEMA(raw_model, decay=cfg.ema_decay)

    global_step = 0
    update_idx = 0
    best_win_rate = -1.0
    best_eval_ante = -1.0
    evals_since_improve = 0
    lr_scale = 1.0

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        model_sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
        ema_sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["ema"].items()}
        raw_model.load_state_dict(model_sd)
        ema.module.load_state_dict(ema_sd)
        opt_muon.load_state_dict(ckpt["opt_muon"])
        opt_adam.load_state_dict(ckpt["opt_adam"])
        # Always honor the configured learning rates on resume (e.g. for LR cooldown / stage 2).
        for pg in opt_muon.param_groups:
            pg["lr"] = cfg.lr_muon
        for pg in opt_adam.param_groups:
            pg["lr"] = cfg.lr_adam
        global_step = int(ckpt.get("global_step", 0))
        update_idx = int(ckpt.get("update_idx", 0))
        # Reset best_win_rate when branching into a fresh run_dir with no best.pt yet.
        best_win_rate = (
            float(ckpt.get("best_win_rate", -1.0)) if (run_dir / "best.pt").exists() else -1.0
        )
        ema.num_updates = int(ckpt.get("ema_updates", update_idx))

    model: Any = torch.compile(raw_model) if cfg.compile else raw_model

    n_params = sum(p.numel() for p in raw_model.parameters())
    print(
        f"Training BalatroEntityNet ({n_params:,} params) on {device} | "
        f"envs={cfg.num_envs} threads={cfg.num_threads} T={cfg.rollout_steps} "
        f"B={cfg.num_envs * cfg.rollout_steps:,} previews={not cfg.zero_previews} "
        f"compile={cfg.compile} boss_practice={cfg.boss_practice_prob:.2f}"
    )

    env = FastBalatroVecEnv(
        num_envs=cfg.num_envs,
        back_keys=list(cfg.back_keys),
        stakes=list(cfg.stakes),
        seed=cfg.seed,
        num_threads=cfg.num_threads,
        max_steps=cfg.max_steps_per_ep,
        max_free_moves=cfg.max_free_moves,
        reward_mode=cfg.reward_mode,
        zero_previews=cfg.zero_previews,
        auto_reset=True,
    )
    buf = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, pin_memory=(device.type == "cuda"))

    bp_buf: BossPracticeBuffer | None = None
    if cfg.boss_practice_prob > 0.0:
        bp_buf = BossPracticeBuffer(
            capacity=cfg.boss_practice_capacity,
            min_ante=cfg.boss_practice_min_ante,
            max_replays=cfg.boss_practice_max_replays,
            seed=cfg.seed + 1337,
        )
    bp_rng = np.random.default_rng(cfg.seed + 4242)
    env_practice_sid = np.zeros(cfg.num_envs, dtype=np.int64)

    batch = env.reset()
    prev_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
    metrics_path = run_dir / "metrics.jsonl"
    steps_per_update = cfg.num_envs * cfg.rollout_steps
    last_metrics: dict[str, float] = {}

    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print(
                f"\n[signal] Received signal {signum}; finishing current update "
                f"and saving latest.pt cleanly...",
                flush=True,
            )

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    try:
        while global_step < cfg.total_steps and not stop_requested:
            t_roll_start = time.perf_counter()
            ep_wins: list[float] = []
            ep_antes: list[float] = []
            ep_rounds: list[float] = []
            practice_wins: list[float] = []

            model.eval()
            with torch.inference_mode():
                for t in range(cfg.rollout_steps):
                    # Copy current obs into rollout buffer.
                    buf.global_feats[t].copy_(torch.from_numpy(batch.global_feats))
                    buf.tok_valid[t].copy_(torch.from_numpy(batch.tok_valid))
                    buf.tok_kind[t].copy_(torch.from_numpy(batch.tok_kind))
                    buf.tok_center[t].copy_(torch.from_numpy(batch.tok_center))
                    buf.tok_slot[t].copy_(torch.from_numpy(batch.tok_slot))
                    buf.tok_feats[t].copy_(torch.from_numpy(batch.tok_feats))
                    buf.play_previews[t].copy_(torch.from_numpy(batch.play_previews))
                    buf.action_mask[t].copy_(torch.from_numpy(batch.action_mask))
                    buf.is_macro[t].copy_(torch.from_numpy(batch.is_macro))

                    g = buf.global_feats[t].to(device, non_blocking=True)
                    tv = buf.tok_valid[t].to(device, non_blocking=True)
                    tk = buf.tok_kind[t].to(device, non_blocking=True)
                    tc = buf.tok_center[t].to(device, non_blocking=True)
                    ts = buf.tok_slot[t].to(device, non_blocking=True)
                    tf = buf.tok_feats[t].to(device, non_blocking=True)
                    pr = buf.play_previews[t].to(device, non_blocking=True)
                    mk = buf.action_mask[t].to(device, non_blocking=True)

                    logits, v_tac, v_mac, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
                    log_p = F.log_softmax(logits, dim=-1)
                    probs = log_p.exp()
                    act = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    act_lp = log_p.gather(-1, act.unsqueeze(-1)).squeeze(-1)

                    buf.actions[t].copy_(act.cpu())
                    buf.log_probs[t].copy_(act_lp.cpu())
                    buf.v_tac[t].copy_(v_tac.cpu())
                    buf.v_mac[t].copy_(v_mac.cpu())

                    batch = env.step(buf.actions[t].numpy())
                    done = batch.terminated | batch.truncated
                    buf.rewards[t].copy_(torch.from_numpy(batch.rewards))
                    buf.dones[t].copy_(torch.from_numpy(done))

                    if bool(done.any()):
                        done_indices = np.flatnonzero(done)
                        for idx_i in done_indices:
                            i = int(idx_i)
                            won_i = bool(batch.ep_won[i])
                            sid_i = int(env_practice_sid[i])
                            if sid_i > 0:
                                practice_wins.append(float(won_i))
                                if bp_buf is not None:
                                    bp_buf.record_outcome(sid_i, won_i)
                                env_practice_sid[i] = 0
                            else:
                                ep_wins.append(float(won_i))
                                ep_antes.append(float(batch.ep_ante[i]))
                                ep_rounds.append(float(batch.ep_rounds[i]))

                            # Optionally start next episode from a saved late-ante state.
                            if (
                                bp_buf is not None
                                and len(bp_buf) >= cfg.boss_practice_warmup
                                and float(bp_rng.random()) < cfg.boss_practice_prob
                            ):
                                entry = bp_buf.sample()
                                if entry is not None:
                                    rseed = int(bp_rng.integers(1, 2**62))
                                    env.restore_and_encode(i, entry.snapshot_json, rseed)
                                    env_practice_sid[i] = entry.state_id

                    # Capture late-ante blind-start & shop-start snapshots from full runs.
                    if bp_buf is not None:
                        cur_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
                        antes_cur = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
                        entered_late = (
                            (~done)
                            & (env_practice_sid == 0)
                            & (antes_cur >= cfg.boss_practice_min_ante)
                            & (cur_phase != prev_phase)
                            & ((cur_phase == 1) | (cur_phase == 3))
                        )
                        if bool(entered_late.any()):
                            for idx_i in np.flatnonzero(entered_late):
                                i = int(idx_i)
                                ph = int(cur_phase[i])
                                g_i = batch.global_feats[i]
                                # For tactical blind entry, only capture at opening turn.
                                if ph == 1 and (g_i[20] > 0.0 or g_i[21] > 0.0):
                                    continue
                                is_boss = bool(g_i[13] > 0.5)
                                cap_p = (
                                    min(1.0, 2.0 * cfg.boss_practice_capture_prob)
                                    if (ph == 1 and is_boss)
                                    else cfg.boss_practice_capture_prob
                                )
                                if float(bp_rng.random()) >= cap_p:
                                    continue
                                v_est = float(
                                    buf.v_mac[t, i].item() if ph == 3 else buf.v_tac[t, i].item()
                                )
                                bp_buf.add(
                                    env.snapshot_env(i),
                                    ante=int(antes_cur[i]),
                                    is_boss=is_boss,
                                    is_shop=(ph == 3),
                                    p_init=value_to_win_prob(v_est, reward_mode=cfg.reward_mode),
                                )
                        prev_phase = cur_phase

                # Bootstrap value at step T.
                _, next_v_tac, next_v_mac, _, _ = model(
                    torch.from_numpy(batch.global_feats).to(device),
                    torch.from_numpy(batch.tok_valid).to(device),
                    torch.from_numpy(batch.tok_kind).to(device),
                    torch.from_numpy(batch.tok_center).to(device),
                    torch.from_numpy(batch.tok_slot).to(device),
                    torch.from_numpy(batch.tok_feats).to(device),
                    torch.from_numpy(batch.play_previews).to(device),
                    torch.from_numpy(batch.action_mask).to(device),
                )
                next_v_tac_cpu = next_v_tac.cpu()
                next_v_mac_cpu = next_v_mac.cpu()
                next_is_macro_cpu = torch.from_numpy(batch.is_macro.copy())

            t_roll = time.perf_counter() - t_roll_start

            advantages, returns = compute_two_timescale_gae(
                buf.rewards,
                buf.dones,
                buf.is_macro,
                buf.v_tac,
                buf.v_mac,
                next_v_tac_cpu,
                next_v_mac_cpu,
                next_is_macro_cpu,
                gamma=cfg.gamma,
                lam_tac=cfg.lam_tac,
                lam_mac=cfg.lam_mac,
            )

            t_upd_start = time.perf_counter()
            stats = ppo_update(
                model, opt_muon, opt_adam, ema, buf, advantages, returns, cfg, device
            )
            t_upd = time.perf_counter() - t_upd_start

            global_step += steps_per_update
            update_idx += 1
            sps = steps_per_update / max(1e-6, t_roll + t_upd)

            rec: dict[str, float] = {
                "update": float(update_idx),
                "step": float(global_step),
                "sps": float(sps),
                "t_roll": float(t_roll),
                "t_upd": float(t_upd),
                "ep_count": float(len(ep_wins)),
                "train_win_rate": float(np.mean(ep_wins)) if ep_wins else 0.0,
                "train_mean_ante": float(np.mean(ep_antes)) if ep_antes else 0.0,
                "train_mean_rounds": float(np.mean(ep_rounds)) if ep_rounds else 0.0,
                "lr_muon": float(opt_muon.param_groups[0]["lr"]),
                **stats,
            }
            if bp_buf is not None:
                rec["practice_count"] = float(len(practice_wins))
                rec["practice_win_rate"] = float(np.mean(practice_wins)) if practice_wins else 0.0
                rec.update(bp_buf.stats())

            if not stop_requested and cfg.eval_every > 0 and update_idx % cfg.eval_every == 0:
                eval_stake = cfg.eval_stake if cfg.eval_stake is not None else cfg.stakes[0]
                if cfg.eval_all_decks and len(cfg.back_keys) > 1:
                    all_wins = 0
                    all_total = 0
                    all_antes: list[float] = []
                    all_rounds: list[float] = []
                    all_max_ante = 1
                    for bk in cfg.back_keys:
                        ev_b = evaluate_model(
                            ema.module,
                            split="DEV-500",
                            limit=cfg.eval_seeds,
                            back=bk,
                            stake=eval_stake,
                            batch_envs=min(cfg.eval_batch_envs, cfg.eval_seeds),
                            num_threads=cfg.num_threads,
                            max_free_moves=cfg.max_free_moves,
                            zero_previews=cfg.zero_previews,
                            device=device,
                        )
                        all_wins += ev_b.win_ci.wins
                        all_total += ev_b.n_seeds
                        all_antes.append(ev_b.mean_ante)
                        all_rounds.append(ev_b.mean_rounds)
                        all_max_ante = max(all_max_ante, ev_b.max_ante)
                    eval_wr = all_wins / max(1, all_total)
                    eval_ante = float(np.mean(all_antes))
                    eval_rounds = float(np.mean(all_rounds))
                    print(
                        f"  [EVAL EMA DEV-500 {len(cfg.back_keys)}decks S{eval_stake} "
                        f"n={all_total}] win={100 * eval_wr:.2f}% ({all_wins}/{all_total}) "
                        f"mean_ante={eval_ante:.2f} max_ante={all_max_ante} "
                        f"rounds={eval_rounds:.2f}",
                        flush=True,
                    )
                else:
                    ev = evaluate_model(
                        ema.module,
                        split="DEV-500",
                        limit=cfg.eval_seeds,
                        back=cfg.back_keys[0],
                        stake=eval_stake,
                        batch_envs=min(cfg.eval_batch_envs, cfg.eval_seeds),
                        num_threads=cfg.num_threads,
                        max_free_moves=cfg.max_free_moves,
                        zero_previews=cfg.zero_previews,
                        device=device,
                    )
                    eval_wr = ev.win_ci.rate
                    eval_ante = ev.mean_ante
                    eval_rounds = ev.mean_rounds
                    print(
                        f"  [EVAL EMA DEV-500 {cfg.back_keys[0]} S{eval_stake} n={ev.n_seeds}] "
                        f"win={ev.win_ci.format_pct()} "
                        f"mean_ante={ev.mean_ante:.2f} max_ante={ev.max_ante} "
                        f"rounds={ev.mean_rounds:.2f}",
                        flush=True,
                    )

                rec["eval_win_rate"] = eval_wr
                rec["eval_mean_ante"] = eval_ante
                rec["eval_mean_rounds"] = eval_rounds

                improved = (eval_wr > best_win_rate) or (
                    eval_wr == best_win_rate and eval_ante > best_eval_ante
                )
                if improved:
                    best_win_rate = eval_wr
                    best_eval_ante = eval_ante
                    evals_since_improve = 0
                    _save_ckpt(
                        run_dir / "best.pt",
                        model,
                        ema,
                        opt_muon,
                        opt_adam,
                        global_step,
                        update_idx,
                        best_win_rate,
                        mcfg,
                    )
                else:
                    evals_since_improve += 1
                    if (
                        cfg.lr_plateau_patience > 0
                        and evals_since_improve >= cfg.lr_plateau_patience
                        and lr_scale > cfg.lr_min_scale + 1e-9
                    ):
                        lr_scale = max(cfg.lr_min_scale, lr_scale * 0.5)
                        evals_since_improve = 0
                        for pg in opt_muon.param_groups:
                            pg["lr"] = cfg.lr_muon * lr_scale
                        for pg in opt_adam.param_groups:
                            pg["lr"] = cfg.lr_adam * lr_scale
                        print(
                            f"  [LR PLATEAU] Halving LR -> scale={lr_scale:.3f} "
                            f"(muon={cfg.lr_muon * lr_scale:.2e}, "
                            f"adam={cfg.lr_adam * lr_scale:.2e})",
                            flush=True,
                        )

            if cfg.save_every > 0 and update_idx % cfg.save_every == 0:
                _save_ckpt(
                    run_dir / "latest.pt",
                    model,
                    ema,
                    opt_muon,
                    opt_adam,
                    global_step,
                    update_idx,
                    best_win_rate,
                    mcfg,
                )

            if cfg.log_every > 0 and update_idx % cfg.log_every == 0:
                bp_str = ""
                if bp_buf is not None:
                    bp_str = (
                        f" | bp={int(rec['bp_size'])} "
                        f"p_win={100 * rec['practice_win_rate']:.1f}%"
                        f"(n={int(rec['practice_count'])})"
                    )
                print(
                    f"upd={update_idx:5d} step={global_step:10,d} sps={sps:6,.0f} "
                    f"(roll={t_roll:.2f}s upd={t_upd:.2f}s) | "
                    f"ante={rec['train_mean_ante']:.2f} rnd={rec['train_mean_rounds']:.2f} "
                    f"win={100 * rec['train_win_rate']:.1f}% (n={int(rec['ep_count'])}) | "
                    f"pg={stats['pg_loss']:+.4f} vf={stats['v_loss']:.3f} "
                    f"kl={stats['approx_kl']:.4f} "
                    f"ent=({stats['ent_tac']:.2f}/{stats['ent_mac']:.2f}){bp_str}",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
            last_metrics = rec

        _save_ckpt(
            run_dir / "latest.pt",
            model,
            ema,
            opt_muon,
            opt_adam,
            global_step,
            update_idx,
            best_win_rate,
            mcfg,
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    return last_metrics


def _save_ckpt(
    path: Path,
    model: Any,
    ema: ModelEMA,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    global_step: int,
    update_idx: int,
    best_win_rate: float,
    mcfg: ModelConfig,
) -> None:
    raw_model = _unwrap_model(model)
    torch.save(
        {
            "model": raw_model.state_dict(),
            "ema": ema.module.state_dict(),
            "opt_muon": opt_muon.state_dict(),
            "opt_adam": opt_adam.state_dict(),
            "global_step": global_step,
            "update_idx": update_idx,
            "ema_updates": ema.num_updates,
            "best_win_rate": best_win_rate,
            "model_config": asdict(mcfg),
        },
        path,
    )


ALL_BACK_KEYS: tuple[str, ...] = (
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
)


def _parse_backs(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return ALL_BACK_KEYS
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _parse_stakes(raw: str) -> tuple[int, ...]:
    if raw.strip().lower() == "all":
        return (1, 2, 3, 4, 5, 6, 7, 8)
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def main() -> None:
    p = argparse.ArgumentParser(description="Train Balatro Entity Transformer with SMDP PPO.")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--backs", default="b_red", help="Comma-separated back keys or 'all'")
    p.add_argument("--stakes", default="1", help="Comma-separated stakes 1..8 or 'all'")
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--minibatch-size", type=int, default=2048)
    p.add_argument("--microbatch-size", type=int, default=512)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--lr-muon", type=float, default=1.0e-3)
    p.add_argument("--lr-adam", type=float, default=5.0e-4)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--ent-tac", type=float, default=0.003)
    p.add_argument("--ent-mac", type=float, default=0.005)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--reward-mode", choices=("milestone", "win_only"), default="milestone")
    p.add_argument("--zero-previews", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--run-dir", default="runs/default")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-seeds", type=int, default=64)
    p.add_argument("--eval-batch-envs", type=int, default=64)
    p.add_argument("--eval-stake", type=int, default=None)
    p.add_argument("--eval-all-decks", action="store_true")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None)
    p.add_argument("--boss-practice-prob", type=float, default=0.0)
    p.add_argument("--boss-practice-min-ante", type=int, default=5)
    p.add_argument("--boss-practice-capacity", type=int, default=4096)
    p.add_argument("--boss-practice-warmup", type=int, default=128)
    p.add_argument("--boss-practice-max-replays", type=int, default=12)
    p.add_argument("--boss-practice-capture-prob", type=float, default=0.35)
    p.add_argument("--lr-plateau-patience", type=int, default=0)
    p.add_argument("--lr-min-scale", type=float, default=0.125)
    args = p.parse_args()

    cfg = TrainConfig(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        rollout_steps=args.rollout_steps,
        back_keys=_parse_backs(args.backs),
        stakes=_parse_stakes(args.stakes),
        total_steps=args.total_steps,
        minibatch_size=args.minibatch_size,
        microbatch_size=args.microbatch_size,
        ppo_epochs=args.ppo_epochs,
        d_model=args.d_model,
        n_layers=args.n_layers,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        vf_coef=args.vf_coef,
        ent_coef_tac=args.ent_tac,
        ent_coef_mac=args.ent_mac,
        ema_decay=args.ema_decay,
        reward_mode=args.reward_mode,
        zero_previews=args.zero_previews,
        compile=args.compile,
        run_dir=args.run_dir,
        eval_every=args.eval_every,
        eval_seeds=args.eval_seeds,
        eval_batch_envs=args.eval_batch_envs,
        eval_stake=args.eval_stake,
        eval_all_decks=args.eval_all_decks,
        save_every=args.save_every,
        seed=args.seed,
        resume=args.resume,
        boss_practice_prob=args.boss_practice_prob,
        boss_practice_min_ante=args.boss_practice_min_ante,
        boss_practice_capacity=args.boss_practice_capacity,
        boss_practice_warmup=args.boss_practice_warmup,
        boss_practice_max_replays=args.boss_practice_max_replays,
        boss_practice_capture_prob=args.boss_practice_capture_prob,
        lr_plateau_patience=args.lr_plateau_patience,
        lr_min_scale=args.lr_min_scale,
    )
    train(cfg)


if __name__ == "__main__":
    main()
