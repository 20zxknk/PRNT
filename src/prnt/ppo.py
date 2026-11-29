"""Core AlphaDefect RL primitives: Two-Timescale SMDP GAE, Muon+AdamW, and EMA."""

from __future__ import annotations

import copy
from collections.abc import Iterable

import torch
import torch.nn as nn


def compute_two_timescale_gae(
    rewards: torch.Tensor,  # (T, N)
    dones: torch.Tensor,  # (T, N) bool: episode ended after step t
    is_macro: torch.Tensor,  # (T, N) bool: True for shop/blind_select/pack/round_eval
    v_tac: torch.Tensor,  # (T, N)
    v_mac: torch.Tensor,  # (T, N)
    next_v_tac: torch.Tensor,  # (N,)
    next_v_mac: torch.Tensor,  # (N,)
    next_is_macro: torch.Tensor,  # (N,) bool
    *,
    gamma: float = 1.0,
    lam_tac: float = 0.95,
    lam_mac: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute AlphaDefect Two-Timescale SMDP GAE advantages and value targets.

    - Tactical steps (in-blind Play/Discard/Swap) run standard GAE cut & bootstrapped at the
      next macro boundary (Shop / RoundEval / BlindSelect), never decaying across shops.
    - Macro steps (Shop / BlindSelect / Pack / RoundEval) form an SMDP chain skipping directly
      over intervening in-blind tactical steps, accumulating their rewards into a single macro
      reward R_k so Ante 1 shop decisions stay ~15-20 ticks from Ante 8 instead of 200+.

    Returns `(advantages, returns)` both of shape `(T, N)` float32.
    """
    t_steps, n_envs = rewards.shape
    device = rewards.device
    advantages = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)
    returns = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)

    # ---- 1) Macro SMDP chain ----
    acc_reward = torch.zeros(n_envs, dtype=torch.float32, device=device)
    next_macro_v = torch.where(next_is_macro, next_v_mac, next_v_tac).clone()
    gae_mac = torch.zeros(n_envs, dtype=torch.float32, device=device)

    for t in reversed(range(t_steps)):
        not_done = (~dones[t]).float()
        # If episode ended at step t, nothing after t belongs to this episode.
        acc_reward = acc_reward * not_done
        next_macro_v = next_macro_v * not_done
        gae_mac = gae_mac * not_done

        mac = is_macro[t]
        r_t = rewards[t]

        # On macro steps: total macro reward = r_t + accumulated intervening blind rewards.
        macro_r = r_t + acc_reward
        delta_mac = macro_r + gamma * next_macro_v - v_mac[t]
        new_gae_mac = delta_mac + gamma * lam_mac * gae_mac

        advantages[t] = torch.where(mac, new_gae_mac, advantages[t])
        returns[t] = torch.where(mac, new_gae_mac + v_mac[t], returns[t])

        # Update running state: macro steps reset accumulator & advance next_macro_v;
        # tactical steps accumulate their rewards into the preceding macro step.
        acc_reward = torch.where(mac, torch.zeros_like(acc_reward), acc_reward + r_t)
        next_macro_v = torch.where(mac, v_mac[t], next_macro_v)
        gae_mac = torch.where(mac, new_gae_mac, gae_mac)

    # ---- 2) Tactical (in-blind) chain ----
    next_tac_v = torch.where(next_is_macro, next_v_mac, next_v_tac).clone()
    gae_tac = torch.zeros(n_envs, dtype=torch.float32, device=device)

    for t in reversed(range(t_steps)):
        not_done = (~dones[t]).float()
        next_tac_v = next_tac_v * not_done
        gae_tac = gae_tac * not_done

        tac = ~is_macro[t]
        delta_tac = rewards[t] + gamma * next_tac_v - v_tac[t]
        new_gae_tac = delta_tac + gamma * lam_tac * gae_tac

        advantages[t] = torch.where(tac, new_gae_tac, advantages[t])
        returns[t] = torch.where(tac, new_gae_tac + v_tac[t], returns[t])

        # At macro boundary, cut tactical trace & bootstrap blind's final step from v_mac.
        next_tac_v = torch.where(tac, v_tac[t], v_mac[t])
        gae_tac = torch.where(tac, new_gae_tac, torch.zeros_like(gae_tac))

    return advantages, returns


def _newton_schulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization for Muon (Jordan et al., 2024)."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer (Momentum + Newton-Schulz orthogonalization) for hidden 2D weight matrices."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1.5e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(beta).add_(g)
                update = g.add(buf, alpha=beta) if nesterov else buf
                ortho = _newton_schulz5(update, steps=ns_steps)
                # RMS-aligned scaling so Muon lr is invariant to matrix aspect ratio.
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.add_(ortho, alpha=-lr * scale)
        return loss


def build_muon_adamw_optimizers(
    model: nn.Module,
    *,
    lr_muon: float = 1.0e-3,
    lr_adam: float = 5.0e-4,
) -> tuple[Muon, torch.optim.AdamW]:
    """Split hidden 2D Transformer matrices (Muon) vs embeddings/heads/norms (AdamW)."""
    muon_params: list[nn.Parameter] = []
    adam_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("blocks.") and p.ndim == 2 and "norm" not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)
    opt_muon = Muon(muon_params, lr=lr_muon)
    opt_adam = torch.optim.AdamW(
        adam_params, lr=lr_adam, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
    )
    return opt_muon, opt_adam


class ModelEMA:
    """Exponential Moving Average copy of a model with warmup for low-churn greedy evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for p_ema, p in zip(self.module.parameters(), model.parameters(), strict=True):
            p_ema.lerp_(p, 1.0 - d)
        for b_ema, b in zip(self.module.buffers(), model.buffers(), strict=True):
            b_ema.copy_(b)
