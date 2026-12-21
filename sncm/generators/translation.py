"""SNCM components extracted from train_wmt14_fren_v2.py."""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from sncm.generators.multi_atom import (
    CoupledMultiAtomHead,
    IndependentMultiAtomHead,
    SharedCoupledMultiAtomHead,
    _BlockCfg,
    vq_encode_targets,
    vq_level_kinds,
)
from sncm.generators.multi_atom import (
    get_normalized_dicts as get_normalized_dicts,
)
from sncm.checkpoints import load_stage1_checkpoint as load_stage1_checkpoint
from sncm.generators.multi_atom import pick_device as pick_device, sync_device as sync_device, text_health_metrics as text_health_metrics
from sncm.masking import prefix_pad_bias

QWEN_MODEL_ID = "Qwen/Qwen3-0.6B"
IN_VOCAB_SIZE = 151680
PREFIX_LEN = 96
TARGET_LEN = 64
S1_EMBED_DIM = 384
S1_CODEBOOK_V = 4096
S1_N_HEADS = 6
S1_DEC_LAYERS = 1
S1_PRE_QUANT_DROPOUT = 0.25
S1_FINE_DROP_PROB = 0.5
S1_FINE_DROP_MIN_KEEP = 1
WMT14_FREN_BASE_URL = (
    "https://huggingface.co/datasets/wmt/wmt14/resolve/refs%2Fconvert%2Fparquet/fr-en"
)


V2_VARIANTS = {
    "k7_s4": {
        "levels": [1, 4, 8, 16, 28, 44, 64],
        "kinds": ["ema"] * 5 + ["omp"] * 2,
        "sparsity": 4,
        "head_mode": "coupled",
    },
    "k11_ema": {
        "levels": [1, 4, 8, 14, 20, 26, 32, 40, 48, 56, 64],
        "kinds": ["ema"] * 11,
        "sparsity": 1,
        "head_mode": "independent",
    },
    "k8_s2_v2k": {
        "levels": [1, 4, 8, 14, 22, 32, 48, 64],
        "kinds": ["ema"] * 6 + ["omp"] * 2,
        "sparsity": 2,
        "head_mode": "coupled",
        "vocab_sizes": [4096] * 6 + [2048] * 2,
    },
}


def get_qwen_tokenizer():
    tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.convert_tokens_to_ids("<|endoftext|>")
    if eos_id is None or pad_id is None or eos_id < 0 or pad_id < 0:
        raise RuntimeError(f"Failed to resolve Qwen3 special tokens: eos={eos_id}, pad={pad_id}")
    if eos_id >= IN_VOCAB_SIZE or pad_id >= IN_VOCAB_SIZE:
        raise RuntimeError(f"Special token IDs exceed IN_VOCAB_SIZE={IN_VOCAB_SIZE}")
    p_fr = tok("Bonjour le monde", add_special_tokens=False)["input_ids"]
    p_en = tok("Hello world", add_special_tokens=False)["input_ids"]
    if len(p_fr) < 2 or len(p_en) < 2:
        raise RuntimeError(f"Qwen3 tokenizer failed sanity probe: fr={p_fr!r}, en={p_en!r}")
    return tok, int(eos_id), int(pad_id)


def decode_qwen_ids(tok, ids, eos_id: int, pad_id: int) -> str:
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if eos_id in ids:
        ids = ids[: ids.index(eos_id)]
    ids = [int(t) for t in ids if int(t) not in (eos_id, pad_id)]
    return tok.decode(ids, skip_special_tokens=True).strip()


def build_v2_stage1(variant: str, coherence_thresh: float = 0.60):
    spec = V2_VARIANTS[variant]
    levels = list(spec["levels"])
    kinds = list(spec["kinds"])
    sparsity = int(spec["sparsity"])

    l1_cfg = {
        "learned_l1_sampling": True,
        "learned_l1_cascade": True,
        "learned_l1_cascade_base": 4,
        "learned_l1_cascade_norm": True,
        "learned_l1_cascade_norm_final": True,
    }
    aux_cfg = {
        "fine_drop": {
            "prob": S1_FINE_DROP_PROB,
            "min_keep": S1_FINE_DROP_MIN_KEEP,
        }
    }
    qr_cfg = {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False}

    if all(k == "ema" for k in kinds):
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.0,
            "quant_resi": qr_cfg,
            "aux": aux_cfg,
            "levels": {"use_manual_levels": True, "manual_levels": levels},
            **l1_cfg,
        }
    else:
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": kinds,
            "sparsity": sparsity,
            "signed": True,
            "pursuit": "cholesky_omp",
            "coherence_thresh": float(coherence_thresh),
            "clean_ste": True,
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.0,
            "quant_resi": qr_cfg,
            "aux": aux_cfg,
            "levels": {"use_manual_levels": True, "manual_levels": levels},
            **l1_cfg,
        }

    common = dict(
        in_vocab_size=IN_VOCAB_SIZE,
        context_length=TARGET_LEN,
        compression_factor=1,
        embed_dim=S1_EMBED_DIM,
        n_layers=S1_N_HEADS,
        dec_layers=S1_DEC_LAYERS,
        dropout=0.1,
        pre_quant_groupnorm=8,
        pre_quant_dropout=S1_PRE_QUANT_DROPOUT,
        use_qk_norm=True,
    )
    vocab_sizes = list(spec.get("vocab_sizes", [S1_CODEBOOK_V] * len(levels)))
    model = VQVAE(
        **common,
        vqvae_vocab_size=vocab_sizes,
        vector_quantizer_config=OmegaConf.create(vq_cfg),
    )
    return model, common, vocab_sizes, vq_cfg


@torch.no_grad()
def vq_step_z_hat_v2(vq, z_hat, level_idx, pred):
    """Cascade-aware latent update using _up_to_full (supports learned_l1_cascade)."""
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


@torch.no_grad()
def vq_step_z_hat_from_emb_v2(vq, z_hat, level_idx, q_BLC):
    """Cascade-aware latent update from a pre-computed continuous embedding q_BLC (soft decisions)."""
    L = vq.levels[-1]
    quantized = vq._up_to_full(q_BLC, level_idx, L) if level_idx != len(vq.levels) - 1 else q_BLC
    quantized = vq._apply_quant_resi(quantized, level_idx)
    z_hat = z_hat + quantized
    if level_idx < len(vq.levels) - 1:
        next_in = vq._downsample(z_hat, vq.levels[level_idx + 1])
    else:
        next_in = None
    return z_hat, next_in


class WMT14OptionAGenerator(nn.Module):
    """Standalone Option A NCM Translator (zero external LM at train or inference).

    French source token IDs (Qwen3 151,680 vocab) pass through a trainable
    prefix_wte (initialized from Qwen3 PCA-384) -> Linear(384, n_embd) -> LayerNorm,
    then enter the 12L bidirectional prefix stack alongside block-diagonal target levels.
    """

    def __init__(
        self,
        in_vocab_size: int,
        vqvae_embed_dim: int,
        levels: list[int],
        level_kinds: list[str],
        codebook_v: int | list[int],
        sparsity: int = 4,
        head_mode: str = "coupled",
        prefix_len: int = PREFIX_LEN,
        n_embd: int = 768,
        n_layer: int = 12,
        n_head: int = 12,
        dropout: float = 0.10,
    ):
        super().__init__()
        if head_mode not in ("coupled", "shared_coupled", "independent"):
            raise ValueError(f"Unsupported head_mode: {head_mode!r}")
        self.in_vocab_size = int(in_vocab_size)
        self.vqvae_embed_dim = int(vqvae_embed_dim)
        self.levels = list(levels)
        self.level_kinds = list(level_kinds)
        if isinstance(codebook_v, (list, tuple)):
            if len(codebook_v) != len(self.levels):
                raise ValueError(f"codebook_v length {len(codebook_v)} != len(levels) {len(self.levels)}")
            self.codebook_vs = [int(v) for v in codebook_v]
        else:
            self.codebook_vs = [int(codebook_v)] * len(self.levels)
        self.codebook_v = self.codebook_vs[0]
        self.sparsity = int(sparsity)
        self.head_mode = head_mode
        self.prefix_len = int(prefix_len)
        self.n_embd = int(n_embd)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)

        self.prefix_wte = nn.Embedding(self.in_vocab_size, self.vqvae_embed_dim)
        self.prefix_proj = nn.Linear(self.vqvae_embed_dim, n_embd, bias=True)
        self.prefix_ln = LayerNorm(n_embd, bias=True)

        self.wte = nn.Linear(self.vqvae_embed_dim, n_embd, bias=True)
        self.wle = nn.Embedding(len(self.levels), n_embd)
        self.l0_query = nn.Parameter(torch.zeros(1, self.levels[0], self.vqvae_embed_dim))
        nn.init.trunc_normal_(self.l0_query, std=0.02)

        cfg = _BlockCfg(n_embd=n_embd, n_head=n_head, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(n_layer)])
        self.ln_f = LayerNorm(n_embd, bias=True)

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

        heads = []
        for kind, v_i in zip(self.level_kinds, self.codebook_vs):
            if kind == "ema":
                heads.append(nn.Linear(n_embd, v_i))
            else:
                if head_mode == "coupled":
                    heads.append(CoupledMultiAtomHead(n_embd, vqvae_embed_dim, v_i, self.sparsity))
                elif head_mode == "shared_coupled":
                    heads.append(SharedCoupledMultiAtomHead(n_embd, vqvae_embed_dim, v_i, self.sparsity))
                else:
                    heads.append(IndependentMultiAtomHead(n_embd, v_i, self.sparsity))
        self.level_heads = nn.ModuleList(heads)

        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def encode_prefix_tokens(self, prefix_ids: torch.Tensor) -> torch.Tensor:
        return self.prefix_ln(self.prefix_proj(self.prefix_wte(prefix_ids)))

    _prefix_pad_bias = staticmethod(prefix_pad_bias)

    def forward(
        self,
        prefix_ids,
        x_target,
        targets,
        dicts_norm,
        prefix_pad_mask=None,
        coherence_thresh: float = 1.0,
        return_hidden: bool = False,
    ):
        h_prefix = self.encode_prefix_tokens(prefix_ids)
        h_target = self.wte(x_target) + self.wle(self.level_id_target)
        h = self.drop(torch.cat([h_prefix, h_target], dim=1))

        mask = self.attn_mask
        if prefix_pad_mask is not None:
            mask = mask + self._prefix_pad_bias(prefix_pad_mask, h.shape[1], mask.dtype, h.device)

        rope = (self.rope_cos, self.rope_sin)
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=rope)
        h = self.ln_f(h)[:, self.prefix_len :, :]

        outputs = []
        h_levels = []
        pos = 0
        for i, lv in enumerate(self.levels):
            hi = h[:, pos : pos + lv, :]
            if return_hidden:
                h_levels.append(hi)
            if self.level_kinds[i] == "omp":
                tgt_sup, _ = targets[i]
                logits_list, alpha_pred = self.level_heads[i].forward_teacher_forced(
                    hi, tgt_sup, dicts_norm[i], coherence_thresh=coherence_thresh
                )
                outputs.append((logits_list, alpha_pred))
            else:
                outputs.append(self.level_heads[i](hi))
            pos += lv
        if return_hidden:
            return outputs, h_levels
        return outputs

    @torch.no_grad()
    def prefix_kv(self, h, pad_mask):
        """Compute the bidirectional source once, local to this generation."""
        bias = self._prefix_pad_bias(pad_mask, self.prefix_len, h.dtype, h.device)
        rope = (self.rope_cos_gen_0, self.rope_sin_gen_0)
        cache = []
        for block in self.blocks:
            h, kv = block(h, attn_mask=bias, rope_cos_sin=rope, return_kv=True)
            cache.append(kv)
        return cache

    def forward_single_level_hidden(self, h_prefix, x_level, level_idx, prefix_pad_mask=None,
                                    prefix_kv=None):
        P = self.prefix_len
        lv = self.levels[level_idx]
        lv_emb = self.wle.weight[level_idx].view(1, 1, -1)
        h_cur = self.wte(x_level) + lv_emb
        rope = (getattr(self, f"rope_cos_gen_{level_idx}"), getattr(self, f"rope_sin_gen_{level_idx}"))
        if prefix_kv is not None:
            bias = self._prefix_pad_bias(prefix_pad_mask, P + lv, h_cur.dtype, h_cur.device)
            for block, kv in zip(self.blocks, prefix_kv, strict=True):
                h_cur = block(h_cur, attn_mask=bias, rope_cos_sin=rope, past_kv=kv)
            return self.ln_f(h_cur)

        h = torch.cat([h_prefix, h_cur], dim=1)

        mask = torch.zeros(1, 1, P + lv, P + lv, dtype=h.dtype, device=h.device)
        mask[:, :, :P, P:] = float("-inf")
        if prefix_pad_mask is not None:
            mask = mask + self._prefix_pad_bias(prefix_pad_mask, P + lv, mask.dtype, h.device)

        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=rope)
        return self.ln_f(h)[:, P:, :]


def _pair_exclusions(dictionary, threshold):
    """Precompute the second slot mask for a fixed two-atom dictionary."""
    chosen = torch.eye(dictionary.shape[0], dtype=torch.bool, device=dictionary.device)
    if threshold >= 1.0:
        return chosen.byte()
    blocked = chosen | ((dictionary @ dictionary.T).abs() >= threshold)
    return torch.where(blocked.all(dim=1, keepdim=True), chosen, blocked).byte()


@torch.no_grad()
def _sample_omp_soft(head, h_out, D_norm, soft_temp: float, coherence_thresh: float):
    """Expected atom mixture per OMP slot for Coupled/SharedCoupled/Independent heads."""
    B_h, L_h, _ = h_out.shape
    device = h_out.device
    V = head.vocab_size
    D_fp32 = D_norm.float()
    chosen_atoms = []
    soft_atoms = []
    chosen_mask = torch.zeros(B_h, L_h, V, dtype=torch.bool, device=device)
    selected_mask = torch.zeros(B_h, L_h, V, dtype=torch.bool, device=device)

    is_shared = isinstance(head, SharedCoupledMultiAtomHead)
    is_coupled = isinstance(head, CoupledMultiAtomHead)
    state = h_out
    running_sum = None

    static_pair = torch.onnx.is_in_onnx_export() and head.sparsity == 2
    for k in range(head.sparsity):
        if is_shared:
            se = head.slot_emb.weight[k].view(1, 1, -1).expand(B_h, L_h, -1).to(h_out.dtype)
            if k == 0:
                hk = state + se
            else:
                mean_d = running_sum / float(k)
                cond = torch.cat([state, chosen_atoms[-1], mean_d, se], dim=-1)
                state = state + head.step_cond(cond)
                hk = state
            logits_k = head.code_head(hk).float()
        elif is_coupled:
            if k == 0:
                hk = h_out
            else:
                cond = torch.cat([h_out] + chosen_atoms, dim=-1)
                hk = h_out + head.slot_conds[k - 1](cond)
            logits_k = head.code_heads[k](hk).float()
        else:
            logits_k = head.code_heads[k](h_out).float()

        if k > 0 and static_pair:
            logits_k = logits_k.masked_fill(pair_mask, float("-inf"))
        elif k > 0:
            exhausted = selected_mask.all(dim=-1, keepdim=True)
            eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
            logits_k = logits_k.masked_fill(eff_mask, float("-inf"))

        probs_k = (logits_k / soft_temp).softmax(dim=-1)
        soft_atoms.append(probs_k @ D_fp32)

        idx_k = logits_k.argmax(dim=-1)
        d_k_fp32 = D_fp32[idx_k]
        d_k = d_k_fp32.to(h_out.dtype)
        chosen_atoms.append(d_k)
        running_sum = d_k if running_sum is None else (running_sum + d_k)

        if static_pair and k == 0:
            pair_mask = _pair_exclusions(D_fp32, coherence_thresh)[idx_k].bool()
        elif k + 1 < head.sparsity:
            picked = idx_k.unsqueeze(-1) == torch.arange(V, device=device)
            chosen_mask = chosen_mask | picked
            selected_mask = selected_mask | picked
            if coherence_thresh < 1.0:
                sim = torch.matmul(d_k_fp32, D_fp32.t()).abs()
                selected_mask = selected_mask | (sim >= coherence_thresh)

    if is_coupled or is_shared:
        parts = [h_out] + chosen_atoms + CoupledMultiAtomHead._pairwise_cos(chosen_atoms)
        alp = head.alpha_head(torch.cat(parts, dim=-1)).float().clamp_min(0.0)
    else:
        alp = head.alpha_head(h_out).float().clamp_min(0.0)
    return sum(alp[..., k : k + 1] * soft_atoms[k] for k in range(head.sparsity))


@torch.no_grad()
def _sample_omp_with_cfg(
    head,
    h_cond,
    h_uncond,
    D_norm,
    soft_omp: bool,
    soft_temp: float,
    coherence_thresh: float,
    cfg_scale: float,
):
    """OMP slot sampling supporting soft/hard mixtures and optional CFG on atom logits."""
    if cfg_scale == 0.0 or h_uncond is None:
        if soft_omp:
            return _sample_omp_soft(head, h_cond, D_norm, soft_temp, coherence_thresh), True
        sup, alp = head.sample_level(
            h_cond,
            D_norm,
            temperature=0.0,
            coherence_thresh=coherence_thresh,
            clamp_nonneg=True,
        )
        return (sup, alp), False

    B_h, L_h, _ = h_cond.shape
    device = h_cond.device
    V = head.vocab_size
    D_fp32 = D_norm.float()
    chosen_atoms = []
    soft_atoms = []
    chosen_idx = []
    chosen_mask = torch.zeros(B_h, L_h, V, dtype=torch.bool, device=device)
    selected_mask = torch.zeros(B_h, L_h, V, dtype=torch.bool, device=device)

    is_shared = isinstance(head, SharedCoupledMultiAtomHead)
    is_coupled = isinstance(head, CoupledMultiAtomHead)
    state_c = h_cond
    state_u = h_uncond
    running_sum = None

    for k in range(head.sparsity):
        if is_shared:
            se = head.slot_emb.weight[k].view(1, 1, -1).expand(B_h, L_h, -1).to(h_cond.dtype)
            if k == 0:
                hk_c = state_c + se
                hk_u = state_u + se
            else:
                mean_d = running_sum / float(k)
                state_c = state_c + head.step_cond(torch.cat([state_c, chosen_atoms[-1], mean_d, se], dim=-1))
                state_u = state_u + head.step_cond(torch.cat([state_u, chosen_atoms[-1], mean_d, se], dim=-1))
                hk_c, hk_u = state_c, state_u
            logits_c = head.code_head(hk_c).float()
            logits_u = head.code_head(hk_u).float()
        elif is_coupled:
            if k == 0:
                hk_c, hk_u = h_cond, h_uncond
            else:
                hk_c = h_cond + head.slot_conds[k - 1](torch.cat([h_cond] + chosen_atoms, dim=-1))
                hk_u = h_uncond + head.slot_conds[k - 1](torch.cat([h_uncond] + chosen_atoms, dim=-1))
            logits_c = head.code_heads[k](hk_c).float()
            logits_u = head.code_heads[k](hk_u).float()
        else:
            logits_c = head.code_heads[k](h_cond).float()
            logits_u = head.code_heads[k](h_uncond).float()

        logits_k = logits_c + cfg_scale * (logits_c - logits_u)

        if k > 0:
            exhausted = selected_mask.all(dim=-1, keepdim=True)
            eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
            logits_k = logits_k.masked_fill(eff_mask, float("-inf"))

        if soft_omp:
            probs_k = (logits_k / soft_temp).softmax(dim=-1)
            soft_atoms.append(probs_k @ D_fp32)

        idx_k = logits_k.argmax(dim=-1)
        chosen_idx.append(idx_k)
        d_k_fp32 = D_fp32[idx_k]
        d_k = d_k_fp32.to(h_cond.dtype)
        chosen_atoms.append(d_k)
        running_sum = d_k if running_sum is None else (running_sum + d_k)

        if k + 1 < head.sparsity:
            chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
            selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
            if coherence_thresh < 1.0:
                sim = torch.matmul(d_k_fp32, D_fp32.t()).abs()
                selected_mask |= sim >= coherence_thresh

    if is_coupled or is_shared:
        parts = [h_cond] + chosen_atoms + CoupledMultiAtomHead._pairwise_cos(chosen_atoms)
        alp = head.alpha_head(torch.cat(parts, dim=-1)).float().clamp_min(0.0)
    else:
        alp = head.alpha_head(h_cond).float().clamp_min(0.0)

    if soft_omp:
        return sum(alp[..., k : k + 1] * soft_atoms[k] for k in range(head.sparsity)), True
    return (torch.stack(chosen_idx, dim=-1), alp), False


@torch.no_grad()
def generate_v2_batch(
    gen: WMT14OptionAGenerator,
    frozen_s1,
    prefix_ids: torch.Tensor,
    pad_id: int,
    device,
    dicts_norm,
    soft_ema: bool = True,
    soft_ema_temp: float = 1.0,
    soft_omp: bool = False,
    soft_omp_temp: float = 0.5,
    coherence_thresh: float = 0.60,
    hard_l0: bool = False,
    cfg_scale: float = 0.0,
    cfg_omp: bool = True,
    eos_id: int | None = None,
    return_trajectory: bool = False,
    cache_prefix: bool = False,
):
    gen.eval()
    vq = frozen_s1.vq
    B = prefix_ids.shape[0]
    L_out = vq.levels[-1]
    prefix_ids = prefix_ids.long().to(device)
    pad_mask = prefix_ids == pad_id
    use_amp = device.type in ("cuda", "mps")
    cfg_scale = float(cfg_scale)
    if cfg_scale < 0.0:
        raise ValueError(f"cfg_scale must be non-negative, got {cfg_scale}")
    if cfg_scale > 0.0 and eos_id is None:
        raise ValueError("eos_id is required when cfg_scale > 0.0")

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        h_prefix = gen.encode_prefix_tokens(prefix_ids)
        prefix_kv = gen.prefix_kv(h_prefix, pad_mask) if cache_prefix else None

    h_uncond_prefix = None
    uncond_pad_mask = None
    if cfg_scale > 0.0:
        uncond_ids = torch.full_like(prefix_ids, pad_id)
        uncond_ids[:, 0] = int(eos_id)
        uncond_pad_mask = uncond_ids == pad_id
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_uncond_prefix = gen.encode_prefix_tokens(uncond_ids)

    z_hat = torch.zeros(B, L_out, frozen_s1.embed_dim, device=device)
    cur_in = gen.l0_query.expand(B, -1, -1)
    traj_ids: list[torch.Tensor] = []

    for li in range(len(gen.levels)):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask, prefix_kv=prefix_kv)
            h_u = (
                gen.forward_single_level_hidden(h_uncond_prefix, cur_in, li, prefix_pad_mask=uncond_pad_mask)
                if h_uncond_prefix is not None
                else None
            )
        h_out = h_out.float()
        if h_u is not None:
            h_u = h_u.float()
        if gen.level_kinds[li] == "omp":
            eff_cfg = cfg_scale if cfg_omp else 0.0
            res, is_emb = _sample_omp_with_cfg(
                gen.level_heads[li],
                h_out,
                h_u,
                dicts_norm[li],
                soft_omp=soft_omp,
                soft_temp=soft_omp_temp,
                coherence_thresh=coherence_thresh,
                cfg_scale=eff_cfg,
            )
            if is_emb:
                z_hat, next_in = vq_step_z_hat_from_emb_v2(vq, z_hat, li, res)
            else:
                z_hat, next_in = vq_step_z_hat_v2(vq, z_hat, li, res)
        else:
            logits = gen.level_heads[li](h_out).float()
            if h_u is not None:
                logits_u = gen.level_heads[li](h_u).float()
                logits = logits + cfg_scale * (logits - logits_u)
            use_soft_here = soft_ema and not (hard_l0 and li == 0)
            if use_soft_here:
                probs = (logits / soft_ema_temp).softmax(dim=-1)
                emb_w = (
                    vq.units[li].embedding.weight.float()
                    if hasattr(vq, "units")
                    else vq.embeddings[li].weight.float()
                )
                q_BLC = probs @ emb_w
                z_hat, next_in = vq_step_z_hat_from_emb_v2(vq, z_hat, li, q_BLC)
            else:
                pred = logits.argmax(dim=-1)
                z_hat, next_in = vq_step_z_hat_v2(vq, z_hat, li, pred)
        if return_trajectory:
            traj_ids.append(frozen_s1.decoder(z_hat).argmax(dim=-1).cpu())
        if next_in is not None:
            cur_in = next_in

    if return_trajectory:
        return traj_ids[-1], traj_ids
    return frozen_s1.decoder(z_hat).argmax(dim=-1).cpu()


@torch.no_grad()
def preencode_targets(frozen_s1, train_tgt, device, level_kinds, sparsity, chunk_size=1024):
    n = train_tgt.shape[0]
    levels = list(frozen_s1.vq.levels)
    bufs = []
    for lv, kd in zip(levels, level_kinds):
        if kd == "omp":
            bufs.append((
                torch.empty((n, lv, sparsity), dtype=torch.int16),
                torch.empty((n, lv, sparsity), dtype=torch.float16),
            ))
        else:
            bufs.append(torch.empty((n, lv), dtype=torch.int16))

    use_amp = device.type in ("cuda", "mps")
    t0 = time.time()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        s = train_tgt[start:end].long().to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = frozen_s1.encode_z(s)
        tgts = vq_encode_targets(frozen_s1.vq, z.float())
        for li, kd in enumerate(level_kinds):
            if kd == "omp":
                sup, alp = tgts[li]
                bufs[li][0][start:end] = sup.cpu().to(torch.int16)
                bufs[li][1][start:end] = alp.cpu().to(torch.float16)
            else:
                bufs[li][start:end] = tgts[li].cpu().to(torch.int16)
        if (start // chunk_size) % 500 == 0 and start > 0:
            print(f"  [preencode] {end:,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[preencode] Encoded {n:,} English targets in {time.time()-t0:.1f}s", flush=True)
    return bufs


def _slice_cached_targets(cached_targets, level_kinds, idx, device):
    out = []
    for li, kd in enumerate(level_kinds):
        if kd == "omp":
            sup_b, alp_b = cached_targets[li]
            out.append((
                sup_b[idx].long().to(device, non_blocking=True),
                alp_b[idx].float().to(device, non_blocking=True),
            ))
        else:
            out.append(cached_targets[li][idx].long().to(device, non_blocking=True))
    return out
