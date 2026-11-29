"""AlphaDefect-inspired Entity Transformer for Balatro (`FastBalatroVecEnv`).

Design principles:
- Shared Pre-Norm Entity Transformer trunk running in `bf16` on CUDA.
- Entity tokens combine kind embedding + center ID embedding + static content table projection
  + zone slot embedding (ordered for Hand & Jokers; slot-invariant for Shop/Consumables/Packs)
  + dynamic per-instance feature projection.
- Learned static structural attention bias (zeroed for unordered shop/pack zones, active for
  ordered Hand & Joker adjacency for Blueprint/Brainstorm/Ceremonial Dagger).
- All policy logits, subset/pointer heads, `log_softmax`, and HL-Gauss value heads run in `fp32`
  to prevent `bf16` PPO importance-ratio spikes.
- 100% pure RL: learned SwapJoker/SwapHand pair heads, zero hand-coded gameplay strategy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from prnt.env import (
    ACTION_DIM,
    CONTENT_ROWS,
    D_CONTENT,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    HAND_WINDOW,
    MAX_TOKENS,
    load_content_table,
    load_subset_table,
)

NUM_KINDS = 8  # 0=pad .. 7=pack_card
NUM_SLOTS = 17  # 0=unordered (-1 shifted by +1), 1..16 = ordered slot 0..15

# Token slice boundaries matching crates/balatro-fast/src/constants.rs
HAND_SLICE = slice(0, 16)
JOKER_SLICE = slice(16, 28)
CONSUMABLE_SLICE = slice(28, 34)
SHOP_CARD_SLICE = slice(34, 40)
VOUCHER_SLICE = slice(40, 44)
BOOSTER_SLICE = slice(44, 48)
PACK_SLICE = slice(48, 54)


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    d_subset: int = 64
    num_value_bins: int = 64
    value_min: float = -0.5
    value_max: float = 7.5
    use_bf16_trunk: bool = True


class EntityTransformerBlock(nn.Module):
    """Pre-Norm Transformer block using Flash/SDPA attention with additive structural bias."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, S, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class BalatroEntityNet(nn.Module):
    """Shared Entity Transformer with specialized semantic action heads & dual HL-Gauss critics."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        d = self.cfg.d_model
        ds = self.cfg.d_subset

        # Static buffers from Rust engine.
        content_np = load_content_table()
        sub_mem_np, sub_lens_np = load_subset_table()
        # Mean-pooling weights for the 637 subsets over the 10-card window.
        sub_mean = sub_mem_np / sub_lens_np[:, None].astype("float32")
        # Complement weights for the kept cards after discarding a subset (normalized dynamically).
        self.register_buffer("content_table", torch.from_numpy(content_np))  # (C, 32)
        self.register_buffer("subset_mean_w", torch.from_numpy(sub_mean))  # (637, 10)
        self.register_buffer("subset_mem", torch.from_numpy(sub_mem_np))  # (637, 10)

        # HL-Gauss value bin centers.
        edges = torch.linspace(self.cfg.value_min, self.cfg.value_max, self.cfg.num_value_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("value_bin_edges", edges)
        self.register_buffer("value_bin_centers", centers)
        bin_w = (self.cfg.value_max - self.cfg.value_min) / self.cfg.num_value_bins
        self.value_sigma = float(0.75 * bin_w)

        # Entity token encoders.
        self.kind_emb = nn.Embedding(NUM_KINDS, d)
        self.center_emb = nn.Embedding(CONTENT_ROWS, d, padding_idx=0)
        self.content_proj = nn.Linear(D_CONTENT, d, bias=False)
        self.slot_emb = nn.Embedding(NUM_SLOTS, d, padding_idx=0)
        self.feat_proj = nn.Sequential(
            nn.Linear(D_TOKEN, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(D_GLOBAL, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.in_norm = nn.LayerNorm(d)

        # Learned relative-slot bias for Joker-Joker (offsets -11..+11) and Hand-Hand (-15..+15).
        # Unordered zones (Shop/Consumables/Vouchers/Boosters/Pack) get zero positional bias.
        self.joker_rel_bias = nn.Parameter(torch.zeros(self.cfg.n_heads, 23))
        self.hand_rel_bias = nn.Parameter(torch.zeros(self.cfg.n_heads, 31))

        # Transformer encoder stack.
        self.blocks = nn.ModuleList(
            [
                EntityTransformerBlock(d, self.cfg.n_heads, self.cfg.d_ff)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d)

        # ---- Specialized Policy Heads (always evaluated in fp32) ----
        # 1) Play subset head (637): combines pooled subset cards + exact preview features + cls.
        self.play_sub_proj = nn.Linear(d, ds)
        self.play_prev_proj = nn.Linear(D_PREVIEW, ds)
        self.play_cls_proj = nn.Linear(d, ds, bias=False)
        self.play_out = nn.Linear(ds, 1)

        # 2) Discard subset head (637): combines discarded card pool + kept card pool + cls.
        self.disc_sub_proj = nn.Linear(d, ds)
        self.disc_kept_proj = nn.Linear(d, ds, bias=False)
        self.disc_cls_proj = nn.Linear(d, ds, bias=False)
        self.disc_out = nn.Linear(ds, 1)

        # 3) Global meta head (9 actions: SelectBlind..SortHandSuit) + Target Confirm/Cancel (2).
        self.meta_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 9),
        )
        self.target_ctrl_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),
        )

        # 4) Entity pointer heads (conditioned on [token, cls]).
        self.buy_shop_head = self._make_pointer_head(d, 2)  # BuyCard + BuyAndUse
        self.voucher_head = self._make_pointer_head(d, 1)
        self.booster_head = self._make_pointer_head(d, 1)
        self.pack_head = self._make_pointer_head(d, 1)
        self.sell_joker_head = self._make_pointer_head(d, 1)
        self.consumable_head = self._make_pointer_head(d, 2)  # SellConsumable + UseConsumable
        self.target_card_head = self._make_pointer_head(d, 1)

        # 5) Pure-RL learned ordering heads (conditioned on adjacent pair [left, right, cls]).
        self.swap_joker_head = nn.Sequential(
            nn.Linear(3 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.swap_hand_head = nn.Sequential(
            nn.Linear(3 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # ---- Dual-Phase Distributional Value Heads (HL-Gauss, fp32) ----
        self.v_tac_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, self.cfg.num_value_bins),
        )
        self.v_mac_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, self.cfg.num_value_bins),
        )

        self._init_weights()

    @staticmethod
    def _make_pointer_head(d: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, out_dim),
        )

    def _init_weights(self) -> None:
        # Small orthogonal / near-zero init on policy output layers keeps initial entropy high.
        for mod in (
            self.play_out,
            self.disc_out,
            self.meta_head[-1],
            self.target_ctrl_head[-1],
            self.buy_shop_head[-1],
            self.voucher_head[-1],
            self.booster_head[-1],
            self.pack_head[-1],
            self.sell_joker_head[-1],
            self.consumable_head[-1],
            self.target_card_head[-1],
            self.swap_joker_head[-1],
            self.swap_hand_head[-1],
        ):
            nn.init.orthogonal_(mod.weight, gain=0.01)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

        # Conservative negative prior on free-move actions (SwapJoker, SwapHand, SortHand) so
        # rarely-visited ordering heads don't outrank NextRound when BuyCard pushes NextRound down;
        # PPO remains 100% free to raise them whenever Joker/Hand ordering increases win rate.
        with torch.no_grad():
            self.swap_joker_head[-1].bias.fill_(-2.0)
            self.swap_hand_head[-1].bias.fill_(-2.0)
            self.meta_head[-1].bias[7:9].fill_(-2.0)

        # Initialize HL-Gauss critic output heads centered at target=0.0 so E[V_init] ≈ 0.0
        # instead of uniform midpoint (~+3.85), avoiding artificial negative terminal TD errors.
        zero_probs = self.hl_gauss_probs(torch.zeros(1)).squeeze(0)
        init_bias = torch.log(zero_probs.clamp(min=1e-6))
        for v_head in (self.v_tac_head[-1], self.v_mac_head[-1]):
            nn.init.orthogonal_(v_head.weight, gain=0.01)
            with torch.no_grad():
                v_head.bias.copy_(init_bias)

    def _build_structural_bias(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build static `(1, H, 55, 55)` relative-position bias for ordered Hand and Joker zones."""
        h = self.cfg.n_heads
        bias = torch.zeros((1, h, MAX_TOKENS + 1, MAX_TOKENS + 1), device=device, dtype=dtype)
        # Hand tokens sit at sequence positions 1..17
        h_idx = torch.arange(16, device=device)
        h_rel = (h_idx[:, None] - h_idx[None, :]) + 15  # 0..30
        bias[0, :, 1:17, 1:17] = self.hand_rel_bias[:, h_rel].to(dtype)
        # Joker tokens sit at sequence positions 17..29
        j_idx = torch.arange(12, device=device)
        j_rel = (j_idx[:, None] - j_idx[None, :]) + 11  # 0..22
        bias[0, :, 17:29, 17:29] = self.joker_rel_bias[:, j_rel].to(dtype)
        return bias

    def encode(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the Entity Transformer trunk and return `(cls, ent)` in `fp32`."""
        b = global_feats.shape[0]
        device = global_feats.device
        use_bf16 = self.cfg.use_bf16_trunk and device.type == "cuda"

        center_idx = tok_center.long().clamp(0, CONTENT_ROWS - 1)
        kind_idx = tok_kind.long().clamp(0, NUM_KINDS - 1)
        slot_idx = (tok_slot.long() + 1).clamp(0, NUM_SLOTS - 1)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            content_vec = self.content_table[center_idx]  # (B, 54, 32)
            ent_in = (
                self.kind_emb(kind_idx)
                + self.center_emb(center_idx)
                + self.content_proj(content_vec)
                + self.slot_emb(slot_idx)
                + self.feat_proj(tok_feats)
            )
            cls_in = self.global_proj(global_feats).unsqueeze(1)  # (B, 1, D)
            x = self.in_norm(torch.cat([cls_in, ent_in], dim=1))  # (B, 55, D)

            # Build additive SDPA mask: structural bias + -inf on invalid key tokens.
            attn_bias = self._build_structural_bias(device, x.dtype)  # (1, H, 55, 55)
            valid_seq = torch.cat(
                [torch.ones((b, 1), device=device, dtype=torch.bool), tok_valid], dim=1
            )  # (B, 55)
            pad_bias = torch.zeros((b, 1, 1, MAX_TOKENS + 1), device=device, dtype=x.dtype)
            pad_bias = pad_bias.masked_fill(~valid_seq[:, None, None, :], float("-inf"))
            full_bias = attn_bias + pad_bias

            for blk in self.blocks:
                x = blk(x, full_bias)
            x = self.out_norm(x)

        # Strictly upcast trunk outputs to fp32 for policy/value heads.
        x_fp32 = x.float()
        return x_fp32[:, 0], x_fp32[:, 1:]

    def forward(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
        play_previews: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(masked_logits, v_tac, v_mac, v_tac_logits, v_mac_logits)` in fp32."""
        cls, ent = self.encode(global_feats, tok_valid, tok_kind, tok_center, tok_slot, tok_feats)
        b, _, d = ent.shape

        # ---- 1) Play & Discard Subset Heads (637 each) ----
        # Project hand_win (B, 10, D) -> (B, 10, ds) BEFORE subset pooling: mathematically
        # identical to pooling in D then projecting, while cutting VRAM & FLOPs by 4x
        # Run 637-subset hidden MLP in bf16 on CUDA, then upcast logits strictly to fp32.
        use_bf16 = self.cfg.use_bf16_trunk and global_feats.device.type == "cuda"
        with torch.autocast(
            device_type=global_feats.device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            hand_win = ent[:, :HAND_WINDOW]  # (B, 10, D)
            hand_play_p = self.play_sub_proj(hand_win)  # (B, 10, ds)
            sub_dtype = hand_play_p.dtype
            sub_mean_w = self.subset_mean_w.to(sub_dtype)
            sub_mem = self.subset_mem.to(sub_dtype)
            hand_win_valid = tok_valid[:, :HAND_WINDOW].to(sub_dtype)  # (B, 10)

            play_sub_emb = torch.einsum("sn,bnd->bsd", sub_mean_w, hand_play_p)  # (B, 637, ds)
            play_h = F.silu(
                play_sub_emb
                + self.play_prev_proj(play_previews.to(sub_dtype))
                + self.play_cls_proj(cls).unsqueeze(1)
            )
            play_logits = self.play_out(play_h).squeeze(-1)  # (B, 637)

            # Kept-card embeddings after discarding subset s (also projected in ds=64 first).
            hand_disc_p = self.disc_sub_proj(hand_win)  # (B, 10, ds)
            hand_kept_p = self.disc_kept_proj(hand_win)  # (B, 10, ds)
            disc_sub_emb = torch.einsum("sn,bnd->bsd", sub_mean_w, hand_disc_p)
            kept_valid_sum = (hand_kept_p * hand_win_valid.unsqueeze(-1)).sum(dim=1, keepdim=True)
            kept_sub_sum = torch.einsum("sn,bnd->bsd", sub_mem, hand_kept_p)
            n_valid = hand_win_valid.sum(dim=1, keepdim=True)  # (B, 1)
            sub_lens = sub_mem.sum(dim=1, keepdim=False).unsqueeze(0)  # (1, 637)
            kept_cnt = (n_valid - sub_lens).clamp(min=1.0).unsqueeze(-1)  # (B, 637, 1)
            kept_emb = (kept_valid_sum - kept_sub_sum) / kept_cnt

            disc_h = F.silu(disc_sub_emb + kept_emb + self.disc_cls_proj(cls).unsqueeze(1))
            disc_logits = self.disc_out(disc_h).squeeze(-1)  # (B, 637)

        play_logits = play_logits.float()
        disc_logits = disc_logits.float()

        # ---- 2) Global Meta Actions (9) ----
        meta_logits = self.meta_head(cls)  # (B, 9)

        # ---- 3) Entity Pointer Heads ----
        def score_zone(zone_slice: slice, head: nn.Module) -> torch.Tensor:
            z = ent[:, zone_slice]  # (B, K, D)
            c = cls.unsqueeze(1).expand(-1, z.shape[1], -1)
            return head(torch.cat([z, c], dim=-1))

        shop_pair = score_zone(SHOP_CARD_SLICE, self.buy_shop_head)  # (B, 6, 2)
        buy_shop_logits = shop_pair[:, :, 0]  # (B, 6)
        buy_and_use_logits = shop_pair[:, :, 1]  # (B, 6)
        voucher_logits = score_zone(VOUCHER_SLICE, self.voucher_head).squeeze(-1)  # (B, 4)
        booster_logits = score_zone(BOOSTER_SLICE, self.booster_head).squeeze(-1)  # (B, 4)
        pack_logits = score_zone(PACK_SLICE, self.pack_head).squeeze(-1)  # (B, 6)
        sell_joker_logits = score_zone(JOKER_SLICE, self.sell_joker_head).squeeze(-1)  # (B, 12)
        cons_pair = score_zone(CONSUMABLE_SLICE, self.consumable_head)  # (B, 6, 2)
        sell_cons_logits = cons_pair[:, :, 0]  # (B, 6)
        use_cons_logits = cons_pair[:, :, 1]  # (B, 6)

        # ---- 4) Pure-RL Learned Ordering Heads (adjacent pairs) ----
        jokers = ent[:, JOKER_SLICE]  # (B, 12, D)
        c_j = cls.unsqueeze(1).expand(b, 11, d)
        swap_joker_logits = self.swap_joker_head(
            torch.cat([jokers[:, :-1], jokers[:, 1:], c_j], dim=-1)
        ).squeeze(-1)  # (B, 11)

        hand_all = ent[:, HAND_SLICE]  # (B, 16, D)
        c_h = cls.unsqueeze(1).expand(b, 15, d)
        swap_hand_logits = self.swap_hand_head(
            torch.cat([hand_all[:, :-1], hand_all[:, 1:], c_h], dim=-1)
        ).squeeze(-1)  # (B, 15)

        # ---- 5) Consumable Target Selection (16 cards + Confirm + Cancel) ----
        target_card_logits = score_zone(HAND_SLICE, self.target_card_head).squeeze(-1)  # (B, 16)
        target_ctrl_logits = self.target_ctrl_head(cls)  # (B, 2)

        raw_logits = torch.cat(
            [
                play_logits,  # 637
                disc_logits,  # 637
                meta_logits,  # 9
                buy_shop_logits,  # 6
                buy_and_use_logits,  # 6
                voucher_logits,  # 4
                booster_logits,  # 4
                pack_logits,  # 6
                sell_joker_logits,  # 12
                sell_cons_logits,  # 6
                use_cons_logits,  # 6
                swap_joker_logits,  # 11
                swap_hand_logits,  # 15
                target_card_logits,  # 16
                target_ctrl_logits,  # 2
            ],
            dim=-1,
        )
        assert raw_logits.shape[-1] == ACTION_DIM

        # Strict fp32 legality masking.
        masked_logits = raw_logits.masked_fill(~action_mask, -1e9)

        # Dual-phase HL-Gauss value heads.
        v_tac_logits = self.v_tac_head(cls)
        v_mac_logits = self.v_mac_head(cls)
        v_tac = (F.softmax(v_tac_logits, dim=-1) * self.value_bin_centers).sum(dim=-1)
        v_mac = (F.softmax(v_mac_logits, dim=-1) * self.value_bin_centers).sum(dim=-1)

        return masked_logits, v_tac, v_mac, v_tac_logits, v_mac_logits

    def hl_gauss_probs(self, targets: torch.Tensor) -> torch.Tensor:
        """Convert scalar targets into HL-Gauss smoothed categorical probabilities."""
        t = targets.clamp(self.cfg.value_min, self.cfg.value_max).unsqueeze(-1)  # (..., 1)
        edges = self.value_bin_edges
        cdf = 0.5 * (1.0 + torch.erf((edges - t) / (self.value_sigma * (2.0**0.5))))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def hl_gauss_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute HL-Gauss smoothed categorical cross-entropy loss (Farebrother et al., 2024)."""
        probs = self.hl_gauss_probs(targets)
        log_p = F.log_softmax(logits, dim=-1)
        return -(probs * log_p).sum(dim=-1)
