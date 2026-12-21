"""SNCM components extracted from train_xsum.py."""

import math
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import GPT2TokenizerFast

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from sncm.checkpoints import (
    load_stage1_checkpoint as load_stage1_checkpoint,
)
from sncm.masking import prefix_pad_bias
from sncm.sampling import (
    sample_logits as sample_logits,
)

IN_VOCAB_SIZE = 50304
EOS_ID = 50256
PAD_ID = 50257
SUMMARY_LEN = 48
PREFIX_LEN = 256
LEVELS = [4, 6, 10, 14, 20, 26, 32, 40, 48]  # K=9, sum=200
S1_EMBED_DIM = 256
S1_CODEBOOK_V = 2048
S1_N_HEADS = 4
S1_DEC_LAYERS = 2
S2_N_EMBD = 384
S2_N_LAYER = 6
S2_N_HEAD = 6
S2_DROPOUT = 0.1


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_tokenizer():
    tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    return tok


def decode_summary_ids(tok, ids):
    """Decode summary token IDs, truncating at EOS or PAD."""
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    out = []
    for t in ids:
        if t == EOS_ID or t == PAD_ID or t >= 50257:
            break
        out.append(int(t))
    return tok.decode(out, skip_special_tokens=True).strip()


def build_stage1_vqvae(variant: str, restart_threshold: float = 0.0, clean_ste: bool = False):
    if variant == "baseline":
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant == "hybrid_signed":
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": ["ema"] * 6 + ["omp"] * 3,
            "sparsity": 1,
            "signed": True,
            "clean_ste": bool(clean_ste),
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant == "b4_gainshape":
        # Track B B4 (RESULT3.md SSB): same 6 EMA + 3 fine levels as hybrid_signed, but the
        # fine levels use an EMA-direction codebook + per-token gain ("ema_gain") instead of
        # a gradient-trained OMP dictionary -- isolates the gain-shape mechanism alone.
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": ["ema"] * 6 + ["ema_gain"] * 3,
            "sparsity": 1,
            "clean_ste": bool(clean_ste),
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant == "b1_spherical":
        # Track B B1 (RESULT3.md SSB): pure cosine geometry on *all* levels (the plan's own
        # "L6-L8 or all levels" wording) -- unit-sphere EMA direction + one usage-weighted
        # scale per level, no per-token gain, no gradient training. Zero Stage 2 changes:
        # this is still a drop-in `MultiscaleResidualVectorQuantizer` with one idx per
        # position, so XSumNextConceptGenerator treats it exactly like `baseline`.
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "spherical": True,
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant == "b3_taperedv":
        # Track B B3 (RESULT3.md SSB): tapered per-level codebook size -- coarse levels get
        # fewer codes (they're badly underused at flat V=2048 in every other Track B variant,
        # e.g. b1_spherical's L0/L1 util of 0.7%/6.7%), fine levels get more (they're near
        # saturated at V=2048, e.g. b1_spherical's L6-L8 util of 86-91%) -- plus dead-code
        # revival (RESULT2.md SS22.5) on L2-L8 only, sparing the root levels L0-L1 exactly as
        # SS22.5's root-sparing lesson requires (naive uniform revival over-activated the root
        # and hurt Stage 2's unconditional prediction problem there).
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "restart_threshold": [0.0, 0.0] + [0.01] * 7,
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant == "b2_gradtrained":
        # Track B B2 (RESULT3.md SSB): same 6 EMA + 3 fine levels (L6-L8) as hybrid_signed,
        # but the fine levels keep Euclidean 1-NN selection and no per-token gain -- only
        # the codebook update rule changes, from EMA to gradient-trained (via the existing
        # commitment/codebook vq_loss terms). Isolates ingredient #1 (gradient training)
        # alone. Zero Stage 2 changes: still a drop-in `MultiscaleResidualVectorQuantizer`
        # with one idx per position, so XSumNextConceptGenerator treats it like `baseline`.
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "grad_trained_levels": [6, 7, 8],
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant == "b5_combined":
        # Track B B5 (RESULT3.md SSB): the one ingredient *pair* not yet tested individually
        # -- gradient-trained codebook (B2) + cosine/signed-correlation selection (B1)
        # together on the same L6-L8 split as hybrid_signed, still with no per-token gain
        # (direct embedding lookup, ingredient #3 absent). B1 alone was ~baseline-neutral,
        # B2 alone was the worst variant tested (codebook collapse), B4 (cosine+gain, no
        # gradient) hurt free-running generation despite the best Stage 1 reconstruction --
        # this completes the combinatorial picture before concluding that `hybrid_signed`'s
        # win needs its specific closed-form combination of all three. Zero Stage 2 changes:
        # still a drop-in `MultiscaleResidualVectorQuantizer` with one idx per position.
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "spherical": [6, 7, 8],
            "grad_trained_levels": [6, 7, 8],
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant == "b6_taperedv_hybrid":
        # Track B follow-up (TRACK_B.md SS"Candidate follow-ups"): does B3's sizing/revival
        # fix compound with `hybrid_signed`'s actual OMP mechanism, or does OMP's own fine
        # levels already implicitly solve the capacity-allocation problem B3 fixes for EMA?
        # Exact hybrid_signed_v4 recipe (6 EMA + 3 signed OMP s=1, clean_ste=True) with B3's
        # tapered vocab_sizes (set below, alongside baseline's) and root-sparing revival
        # (L0-L1 exempt, L2-L8 -- both EMA and OMP levels -- get real revival).
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": ["ema"] * 6 + ["omp"] * 3,
            "sparsity": 1,
            "signed": True,
            "clean_ste": bool(clean_ste),
            "restart_threshold": [0.0, 0.0] + [0.01] * 7,
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    else:
        raise ValueError(f"Unknown variant: {variant}")

    common = dict(
        in_vocab_size=IN_VOCAB_SIZE,
        context_length=SUMMARY_LEN,
        compression_factor=1,
        embed_dim=S1_EMBED_DIM,
        n_layers=S1_N_HEADS,
        dec_layers=S1_DEC_LAYERS,
        dropout=0.1,
        pre_quant_groupnorm=8,
        use_qk_norm=True,
    )
    if variant in ("b3_taperedv", "b6_taperedv_hybrid"):
        vocab_sizes = [512, 512, 1024, 1024, 2048, 2048, 4096, 4096, 4096]
        assert len(vocab_sizes) == len(LEVELS)
    else:
        vocab_sizes = [S1_CODEBOOK_V] * len(LEVELS)
    model = VQVAE(
        **common,
        vqvae_vocab_size=vocab_sizes,
        vector_quantizer_config=OmegaConf.create(vq_cfg),
    )
    return model, common, vocab_sizes, vq_cfg


def vq_level_kinds(vq):
    if hasattr(vq, "kinds"):
        return list(vq.kinds)
    return ["ema"] * len(vq.levels)


@torch.no_grad()
def vq_encode_targets(vq, z):
    """Returns list of K per-level targets: idx (B, L_i) for EMA, (support (B, L_i, 1), alpha (B, L_i, 1)) for OMP."""
    if hasattr(vq, "z_to_mixed"):
        return vq.z_to_mixed(z)
    idx = vq.z_to_idx(z)
    out = []
    pos = 0
    for lv in vq.levels:
        out.append(idx[:, pos:pos + lv])
        pos += lv
    return out


@torch.no_grad()
def vq_targets_to_ncm_input(vq, targets):
    if hasattr(vq, "mixed_to_ncm_input"):
        return vq.mixed_to_ncm_input(targets)
    idx = torch.cat(targets, dim=1)
    return vq.idx_to_ncm_input(idx)


@torch.no_grad()
def vq_step_z_hat(vq, z_hat, level_idx, pred):
    """Accumulate one level's prediction into z_hat (B, L, D) and return (new_z_hat, next_level_input_or_None)."""
    L = vq.levels[-1]
    kinds = vq_level_kinds(vq)
    kind = kinds[level_idx]
    if hasattr(vq, "units"):
        unit = vq.units[level_idx]
        if kind == "ema":
            q_BLC = unit.embedding(pred)
        else:
            support, alpha = pred
            D = F.normalize(unit.dictionary, p=2, dim=-1)
            q_BLC = (alpha.unsqueeze(-1) * D[support]).sum(dim=2)
        quantized = vq._upsample(q_BLC, L) if level_idx != len(vq.levels) - 1 else q_BLC
    else:
        q_BLC = vq.embeddings[level_idx](pred)
        quantized = vq._up_to_full(q_BLC, level_idx, L) if level_idx != len(vq.levels) - 1 else q_BLC

    quantized = vq._apply_quant_resi(quantized, level_idx)
    z_hat = z_hat + quantized
    if level_idx < len(vq.levels) - 1:
        next_in = vq._downsample(z_hat, vq.levels[level_idx + 1])
    else:
        next_in = None
    return z_hat, next_in


class _BlockCfg:
    def __init__(self, n_embd, n_head, dropout):
        self.n_embd = n_embd
        self.n_head = n_head
        self.bias = True
        self.dropout = dropout
        self.use_qk_norm = True


class XSumNextConceptGenerator(nn.Module):
    """Conditional multiscale Next-Concept Transformer for XSum summarization.

    Handles both pure-EMA (`baseline`) and hybrid EMA+signed-OMP (`hybrid_signed`)
    Stage 1 quantizers with identical backbone, prefix projection, attention mask, and RoPE.
    """

    def __init__(self, vqvae_embed_dim, levels, level_kinds, codebook_v,
                 prefix_len=PREFIX_LEN, n_embd=S2_N_EMBD, n_layer=S2_N_LAYER,
                 n_head=S2_N_HEAD, dropout=S2_DROPOUT, ctx_dim=768):
        super().__init__()
        self.levels = list(levels)
        self.level_kinds = list(level_kinds)
        # Track B B3 (RESULT3.md SSB): codebook_v may be a single int (flat V, every other
        # variant) or a per-level list (tapered V) -- broadcast ints for backward compat.
        if isinstance(codebook_v, (list, tuple)):
            self.codebook_v_per_level = [int(v) for v in codebook_v]
        else:
            self.codebook_v_per_level = [int(codebook_v)] * len(self.levels)
        self.prefix_len = int(prefix_len)
        self.n_embd = int(n_embd)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)

        # Project frozen GPT-2 article hidden states into generator space
        self.ctx_proj = nn.Linear(ctx_dim, n_embd, bias=True)
        self.ctx_ln = LayerNorm(n_embd, bias=True)

        # Target concept projection + level embeddings + learned L0 queries
        self.wte = nn.Linear(vqvae_embed_dim, n_embd, bias=True)
        self.wle = nn.Embedding(len(self.levels), n_embd)
        self.l0_query = nn.Parameter(torch.zeros(1, self.levels[0], vqvae_embed_dim))
        nn.init.trunc_normal_(self.l0_query, std=0.02)

        cfg = _BlockCfg(n_embd=n_embd, n_head=n_head, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(n_layer)])
        self.ln_f = LayerNorm(n_embd, bias=True)

        # Per-level RoPE: prefix [0..P-1], each target level reset [0..L_k-1]
        head_dim = n_embd // n_head
        pos_full = torch.cat(
            [torch.arange(self.prefix_len, dtype=torch.long)]
            + [torch.arange(lv, dtype=torch.long) for lv in self.levels]
        )
        cos_full, sin_full = precompute_rope_cos_sin(pos_full, head_dim, 100000)
        self.register_buffer("rope_cos", cos_full, persistent=False)
        self.register_buffer("rope_sin", sin_full, persistent=False)

        for k, lv in enumerate(self.levels):
            pos_k = torch.cat([
                torch.arange(self.prefix_len, dtype=torch.long),
                torch.arange(lv, dtype=torch.long),
            ])
            ck, sk = precompute_rope_cos_sin(pos_k, head_dim, 100000)
            self.register_buffer(f"rope_cos_gen_{k}", ck, persistent=False)
            self.register_buffer(f"rope_sin_gen_{k}", sk, persistent=False)

        # Block-diagonal attention mask:
        # - Prefix tokens attend bidirectionally to prefix tokens only
        # - Target level k tokens attend to prefix tokens + level k tokens
        T = sum(self.levels)
        P = self.prefix_len
        level_id_target = torch.cat([
            torch.full((lv,), i, dtype=torch.long) for i, lv in enumerate(self.levels)
        ])
        self.register_buffer("level_id_target", level_id_target, persistent=False)

        same_level = level_id_target[:, None] == level_id_target[None, :]
        top_left = torch.zeros(P, P)
        top_right = torch.full((P, T), float("-inf"))
        bottom_left = torch.zeros(T, P)
        bottom_right = torch.where(same_level, torch.zeros(()), torch.full((), float("-inf")))
        full_mask = torch.cat([
            torch.cat([top_left, top_right], dim=1),
            torch.cat([bottom_left, bottom_right], dim=1),
        ], dim=0).view(1, 1, P + T, P + T)
        self.register_buffer("attn_mask", full_mask.contiguous(), persistent=False)

        # Output heads: per-level vocab logits (+ scalar alpha head on any non-"ema" level,
        # i.e. "omp" or "ema_gain" -- both predict a support index plus a scalar gain).
        self.code_heads = nn.ModuleList([
            nn.Linear(n_embd, v) for v in self.codebook_v_per_level
        ])
        self.alpha_heads = nn.ModuleList([
            nn.Identity() if kind == "ema" else nn.Linear(n_embd, 1)
            for kind in self.level_kinds
        ])

        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    _prefix_pad_bias = staticmethod(prefix_pad_bias)

    def forward(self, prefix_ctx, x_target, prefix_pad_mask=None):
        """Teacher-forced forward across all K levels in parallel."""
        h_prefix = self.ctx_ln(self.ctx_proj(prefix_ctx))
        h_target = self.wte(x_target) + self.wle(self.level_id_target)
        h = self.drop(torch.cat([h_prefix, h_target], dim=1))

        mask = self.attn_mask
        if prefix_pad_mask is not None:
            mask = mask + self._prefix_pad_bias(prefix_pad_mask, h.shape[1], mask.dtype, h.device)

        rope = (self.rope_cos, self.rope_sin)
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=rope)
        h = self.ln_f(h)[:, self.prefix_len:, :]

        outputs = []
        pos = 0
        for i, lv in enumerate(self.levels):
            hi = h[:, pos:pos + lv, :]
            logits = self.code_heads[i](hi)
            if self.level_kinds[i] != "ema":
                alpha = self.alpha_heads[i](hi)  # (B, lv, 1)
                outputs.append((logits, alpha))
            else:
                outputs.append(logits)
            pos += lv
        return outputs

    @torch.no_grad()
    def forward_single_level(self, h_prefix, x_level, level_idx, prefix_pad_mask=None):
        """Fast block-diagonal single-level inference (attends only to prefix + current level)."""
        P = self.prefix_len
        lv = self.levels[level_idx]
        lv_emb = self.wle.weight[level_idx].view(1, 1, -1)
        h_cur = self.wte(x_level) + lv_emb
        h = torch.cat([h_prefix, h_cur], dim=1)

        # Build (1, 1, P+lv, P+lv) mask: prefix sees prefix, current level sees prefix + itself
        mask = torch.zeros(1, 1, P + lv, P + lv, dtype=h.dtype, device=h.device)
        mask[:, :, :P, P:] = float("-inf")
        if prefix_pad_mask is not None:
            mask = mask + self._prefix_pad_bias(prefix_pad_mask, P + lv, mask.dtype, h.device)

        cos = getattr(self, f"rope_cos_gen_{level_idx}")
        sin = getattr(self, f"rope_sin_gen_{level_idx}")
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        h_out = self.ln_f(h)[:, P:, :]
        logits = self.code_heads[level_idx](h_out)
        if self.level_kinds[level_idx] != "ema":
            return logits, self.alpha_heads[level_idx](h_out)
        return logits


@torch.no_grad()
def encode_prefix_with_gpt2(gpt2, prefix_ids, device):
    """Run frozen GPT-2 on padded article token IDs -> (B, P, 768) float tensor + pad_mask."""
    pad_mask = (prefix_ids == PAD_ID)
    safe_ids = prefix_ids.masked_fill(pad_mask, EOS_ID)
    attn_mask = (~pad_mask).long()
    # Guard all-pad row
    all_pad = attn_mask.sum(dim=1) == 0
    if all_pad.any():
        attn_mask[all_pad, 0] = 1
    use_amp = (device.type in ("mps", "cuda"))
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        h = gpt2(input_ids=safe_ids, attention_mask=attn_mask).last_hidden_state
    return h.float(), pad_mask


@torch.no_grad()
def generate_summaries_batch(gen, frozen_s1, gpt2, prefix_ids, device,
                             temperature=0.0, top_p=0.9, return_stages=False, seed=0):
    """Autoregressive coarse-to-fine conditional summarization for a batch of articles."""
    gen.eval()
    B = prefix_ids.shape[0]
    prefix_ids = prefix_ids.long().to(device)
    prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, prefix_ids, device)
    h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))

    g_cpu = torch.Generator(device=device if device.type != "mps" else "cpu")
    g_cpu.manual_seed(seed)

    z_hat = torch.zeros(B, SUMMARY_LEN, frozen_s1.embed_dim, device=device)
    cur_in = gen.l0_query.expand(B, -1, -1)
    stage_token_ids = []

    use_amp = (device.type in ("mps", "cuda"))
    for li in range(len(LEVELS)):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = gen.forward_single_level(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
        if gen.level_kinds[li] != "ema":
            logits, alpha_pred = out
            # Sample on CPU if MPS generator is unsupported
            if temperature > 0.0 and device.type == "mps":
                idx = sample_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(device)
            else:
                idx = sample_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
            # Both signed=True OMP and ema_gain enforce non-negative coefficients; clamp
            # softly >= 0 during inference.
            pred = (idx.unsqueeze(-1), alpha_pred.float().clamp_min(0.0))
        else:
            logits = out
            if temperature > 0.0 and device.type == "mps":
                idx = sample_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(device)
            else:
                idx = sample_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
            pred = idx

        z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
        if return_stages or li == len(LEVELS) - 1:
            dec_logits = frozen_s1.decoder(z_hat)
            tok_ids = dec_logits.argmax(dim=-1).cpu()
            stage_token_ids.append(tok_ids)
        if next_in is not None:
            cur_in = next_in

    if return_stages:
        return stage_token_ids  # list of 9 tensors of shape (B, 48)
    return stage_token_ids[-1]  # final (B, 48)


def text_health_metrics(texts):
    """Compute unigram token entropy H, word repeat rate, and char repeat rate."""
    all_words = []
    word_rep_hits, word_rep_total = 0, 0
    char_rep_hits, char_rep_total = 0, 0
    for s in texts:
        ws = s.lower().split()
        all_words.extend(ws)
        for a, b in zip(ws, ws[1:]):
            word_rep_total += 1
            if a == b:
                word_rep_hits += 1
        for a, b in zip(s, s[1:]):
            char_rep_total += 1
            if a == b:
                char_rep_hits += 1
    cnt = Counter(all_words)
    tot = max(sum(cnt.values()), 1)
    H = -sum((c / tot) * math.log(c / tot) for c in cnt.values())
    return {
        "word_entropy_H": round(H, 4),
        "word_repeat_rate": round(word_rep_hits / max(word_rep_total, 1), 4),
        "char_repeat_rate": round(char_rep_hits / max(char_rep_total, 1), 4),
        "avg_words": round(len(all_words) / max(len(texts), 1), 2),
    }
