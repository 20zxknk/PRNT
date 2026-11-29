"""Tests for the Entity Transformer, two-timescale GAE, Muon+AdamW, PPO update, and evaluation."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from prnt.env import ACTION_DIM, FastBalatroVecEnv
from prnt.evaluate import evaluate_model
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.ppo import (
    ModelEMA,
    build_muon_adamw_optimizers,
    compute_two_timescale_gae,
)
from prnt.train import TrainConfig, train


def test_two_timescale_smdp_gae_skips_in_blind_decay() -> None:
    """Shop decision before a 20-step blind must see win reward with zero tactical decay."""
    t_steps = 22
    # Step 0: Shop (macro)
    # Steps 1..20: Playing blind (tactical, 20 steps), winning +4.0 on step 20
    # Step 21: RoundEval / Shop (macro, done)
    rewards = torch.zeros((t_steps, 1))
    rewards[20, 0] = 4.0  # Blind won inside tactical chain!
    dones = torch.zeros((t_steps, 1), dtype=torch.bool)
    dones[21, 0] = True
    is_macro = torch.zeros((t_steps, 1), dtype=torch.bool)
    is_macro[0, 0] = True
    is_macro[21, 0] = True

    v_tac = torch.zeros((t_steps, 1))
    v_mac = torch.zeros((t_steps, 1))
    next_v_tac = torch.zeros(1)
    next_v_mac = torch.zeros(1)
    next_is_macro = torch.zeros(1, dtype=torch.bool)

    adv, ret = compute_two_timescale_gae(
        rewards,
        dones,
        is_macro,
        v_tac,
        v_mac,
        next_v_tac,
        next_v_mac,
        next_is_macro,
        gamma=1.0,
        lam_tac=0.95,
        lam_mac=0.95,
    )

    # Under standard single-timescale GAE, step 0 would get 4.0 * 0.95^20 = 1.43.
    # Under Two-Timescale SMDP GAE, step 0 gets the FULL +4.0 accumulated into R_0
    assert abs(float(adv[0, 0]) - 4.0) < 1e-5
    assert abs(float(ret[0, 0]) - 4.0) < 1e-5
    # Tactical step 20 gets +4.0 directly; step 19 gets 4.0 * 0.95.
    assert abs(float(adv[20, 0]) - 4.0) < 1e-5
    assert abs(float(adv[19, 0]) - 3.8) < 1e-5


def test_tactical_gae_cuts_and_bootstraps_at_macro_boundary() -> None:
    """Tactical GAE inside blind 1 must bootstrap from the shop's v_mac, not leak blind 2's GAE."""
    # Step 0: Tactical (final play of blind 1, earns +0.02)
    # Step 1: Macro (Shop, v_mac = 1.5)
    # Step 2: Tactical (blind 2, earns +4.0, done)
    rewards = torch.tensor([[0.02], [0.0], [4.0]])
    dones = torch.tensor([[False], [False], [True]])
    is_macro = torch.tensor([[False], [True], [False]])
    v_tac = torch.tensor([[0.5], [0.0], [1.0]])
    v_mac = torch.tensor([[0.0], [1.5], [0.0]])

    adv, ret = compute_two_timescale_gae(
        rewards,
        dones,
        is_macro,
        v_tac,
        v_mac,
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(1, dtype=torch.bool),
        gamma=1.0,
        lam_tac=0.95,
        lam_mac=0.95,
    )

    # Step 0 bootstraps cleanly from v_mac[1] = 1.5 -> delta = 0.02 + 1.5 - 0.5 = 1.02
    assert abs(float(adv[0, 0]) - 1.02) < 1e-5
    assert abs(float(ret[0, 0]) - 1.52) < 1e-5
    # Macro step 1 accumulates blind 2's +4.0 -> adv = 4.0 - 1.5 = 2.5
    assert abs(float(adv[1, 0]) - 2.5) < 1e-5


def test_entity_net_forward_masking_and_muon_split() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_subset=32)
    model = BalatroEntityNet(cfg).to(device)

    env = FastBalatroVecEnv(num_envs=4, num_threads=2, seed=0)
    batch = env.reset()

    g = torch.from_numpy(batch.global_feats).to(device)
    tv = torch.from_numpy(batch.tok_valid).to(device)
    tk = torch.from_numpy(batch.tok_kind).to(device)
    tc = torch.from_numpy(batch.tok_center).to(device)
    ts = torch.from_numpy(batch.tok_slot).to(device)
    tf = torch.from_numpy(batch.tok_feats).to(device)
    pr = torch.from_numpy(batch.play_previews).to(device)
    mk = torch.from_numpy(batch.action_mask).to(device)

    logits, v_tac, v_mac, vt_log, vm_log = model(g, tv, tk, tc, ts, tf, pr, mk)
    assert logits.shape == (4, ACTION_DIM)
    assert logits.dtype == torch.float32
    assert v_tac.shape == (4,)
    assert v_mac.shape == (4,)
    assert torch.all(torch.isfinite(logits))

    # Verify HL-Gauss critic init bias centers E[V_tac] and E[V_mac] near 0.0 (not +3.85).
    assert abs(float(v_tac.mean().item())) < 0.05
    assert abs(float(v_mac.mean().item())) < 0.05

    # Verify conservative negative prior on free-move heads (still trainable with non-zero prob).
    assert float(model.swap_joker_head[-1].bias.item()) == -2.0
    assert float(model.swap_hand_head[-1].bias.item()) == -2.0
    assert torch.allclose(model.meta_head[-1].bias[7:9], torch.full((2,), -2.0, device=device))

    probs = F.softmax(logits, dim=-1)
    # Illegal actions must have strictly zero probability.
    assert float(probs[~mk].max().item()) == 0.0
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4, device=device), atol=1e-5)

    # Verify Muon + AdamW partition covers 100% of parameters without overlap.
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    assert opt_adam.param_groups[0]["eps"] == 1e-8
    m_ids = {id(p) for grp in opt_muon.param_groups for p in grp["params"]}
    a_ids = {id(p) for grp in opt_adam.param_groups for p in grp["params"]}
    all_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert m_ids.isdisjoint(a_ids)
    assert m_ids | a_ids == all_ids
    assert len(m_ids) > 0

    # Verify ModelEMA warmup discards step-0 init rapidly instead of clinging to cold init.
    tiny = torch.nn.Linear(4, 2, bias=False)
    torch.nn.init.zeros_(tiny.weight)
    ema_test = ModelEMA(tiny, decay=0.995)
    with torch.no_grad():
        tiny.weight.fill_(1.0)
    for _ in range(10):
        ema_test.update(tiny)
    assert float(ema_test.module.weight.mean().item()) > 0.8

    # Verify HL-Gauss loss + backward + optimizer + EMA step cleanly.
    ema = ModelEMA(model, decay=0.99)
    loss = model.hl_gauss_loss(vt_log, torch.ones(4, device=device)).mean() + logits.sum() * 0.0
    loss.backward()
    opt_muon.step()
    opt_adam.step()
    ema.update(model)


def test_hl_gauss_critic_init_centered_at_zero() -> None:
    """HL-Gauss critic heads must initialize near E[V] ≈ 0.0 for milestone & win-only ranges."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = FastBalatroVecEnv(num_envs=8, num_threads=2, seed=1)
    batch = env.reset()
    g = torch.from_numpy(batch.global_feats).to(device)
    tv = torch.from_numpy(batch.tok_valid).to(device)
    tk = torch.from_numpy(batch.tok_kind).to(device)
    tc = torch.from_numpy(batch.tok_center).to(device)
    ts = torch.from_numpy(batch.tok_slot).to(device)
    tf = torch.from_numpy(batch.tok_feats).to(device)
    pr = torch.from_numpy(batch.play_previews).to(device)
    mk = torch.from_numpy(batch.action_mask).to(device)

    for v_min, v_max in ((-0.5, 8.2), (-0.2, 1.2)):
        cfg = ModelConfig(
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            d_subset=32,
            value_min=v_min,
            value_max=v_max,
        )
        model = BalatroEntityNet(cfg).to(device).eval()
        with torch.inference_mode():
            _, v_tac, v_mac, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
        assert abs(float(v_tac.mean().item())) < 0.05
        assert abs(float(v_mac.mean().item())) < 0.05


def test_smoke_train_and_evaluate(tmp_path: Path) -> None:
    """Run 2 end-to-end PPO updates + EMA checkpoint + batched DEV-500 evaluation."""
    cfg = TrainConfig(
        num_envs=16,
        num_threads=2,
        rollout_steps=32,
        total_steps=1024,  # 2 updates of B=512
        minibatch_size=256,
        ppo_epochs=2,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        run_dir=str(tmp_path / "smoke_run"),
        log_every=1,
        eval_every=2,
        eval_seeds=8,
        save_every=2,
    )
    metrics = train(cfg)
    assert metrics["step"] == 1024.0
    assert (tmp_path / "smoke_run" / "latest.pt").exists()
    assert (tmp_path / "smoke_run" / "metrics.jsonl").exists()

    # Load saved EMA weights and verify batched evaluation runs cleanly.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(tmp_path / "smoke_run" / "latest.pt", map_location=device, weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["ema"])
    ev = evaluate_model(model, split="DEV-500", limit=8, batch_envs=8, num_threads=2, device=device)
    assert ev.n_seeds == 8
    assert ev.mean_ante >= 1.0
