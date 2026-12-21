"""SNCM components extracted from train_tinystories_large.py."""

import math
import os
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from sncm.artifacts import ROOT
from sncm.checkpoints import (
    load_stage1_checkpoint as load_stage1_checkpoint,
)
from tokenization.bpe_tokenizer import BPETokenizer

TOK_DIR = os.path.join(ROOT, "artifacts", "tinystories")
IN_VOCAB_SIZE = 8192
EOS_ID = 0
PAD_ID = 1
CONTEXT_LEN = 128
LEVELS = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]  # K=12, sum=641
S1_EMBED_DIM = 256
S1_CODEBOOK_V = 2048
S1_OMP_CODEBOOK_V = 512  # smaller per-level dict for "omp"-kind levels in hybrid_signed_omp512
S1_N_LAYERS = 4
S1_DEC_LAYERS = 4
S2_N_EMBD = 384
S2_N_LAYER = 6
S2_N_HEAD = 6
S2_DROPOUT = 0.05


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_bpe_tokenizer():
    cfg = OmegaConf.load(os.path.join(TOK_DIR, "config.yaml")).tokenizer.pre_tokenizer
    cfg.vocab_file_path = os.path.join(TOK_DIR, cfg.vocab_file_path)
    cfg.merges_file_path = os.path.join(TOK_DIR, cfg.merges_file_path)
    return BPETokenizer.from_config(cfg)


def build_stage1_vqvae(variant: str):
    if variant in ("baseline", "baseline_depth"):
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.005 if variant == "baseline_depth" else 0.0,
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
        if variant == "baseline_depth":
            vq_cfg["aux"] = {"fine_drop": {"prob": 0.25, "min_keep": 3}}
    elif variant in (
        "hybrid_signed",
        "hybrid_signed_depth",
        "hybrid_signed_omp512",
        "hybrid_signed_omp512_depth",
        "hybrid_signed_omp1024",
    ):
        is_depth = variant.endswith("_depth")
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": ["ema"] * 8 + ["omp"] * 4,
            "sparsity": 1,
            "signed": True,
            "clean_ste": True,
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.005 if is_depth else 0.0,
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
        if is_depth:
            # RESULT2.md §22.4 depth fix: combine EMA dead-code revival (restart_threshold=0.005,
            # scaled by level inside HybridMultiscaleQuantizer) with fine-level dropout (25% of
            # training steps decode from a random prefix L2..L10) to prevent L2-L4 starvation.
            vq_cfg["aux"] = {"fine_drop": {"prob": 0.25, "min_keep": 3}}
    else:
        raise ValueError(f"Unknown variant: {variant}")

    common = dict(
        in_vocab_size=IN_VOCAB_SIZE,
        context_length=CONTEXT_LEN,
        compression_factor=1,
        embed_dim=S1_EMBED_DIM,
        n_layers=S1_N_LAYERS,
        dec_layers=S1_DEC_LAYERS,
        dropout=0.0,
        pre_quant_groupnorm=8,
        use_qk_norm=True,
    )
    if variant in ("hybrid_signed_omp512", "hybrid_signed_omp512_depth"):
        vocab_sizes = [S1_CODEBOOK_V] * 8 + [S1_OMP_CODEBOOK_V] * 4
    elif variant == "hybrid_signed_omp1024":
        vocab_sizes = [S1_CODEBOOK_V] * 8 + [1024] * 4
    else:
        vocab_sizes = [S1_CODEBOOK_V] * len(LEVELS)
    model = VQVAE(
        **common,
        vqvae_vocab_size=vocab_sizes,
        vector_quantizer_config=OmegaConf.create(vq_cfg),
    )
    return model, common, vocab_sizes, vq_cfg


def vq_level_kinds(vq):
    return list(vq.kinds) if hasattr(vq, "kinds") else ["ema"] * len(vq.levels)


@torch.no_grad()
def vq_encode_targets(vq, z):
    if hasattr(vq, "z_to_mixed"):
        return vq.z_to_mixed(z)
    idx = vq.z_to_idx(z)
    out, pos = [], 0
    for lv in vq.levels:
        out.append(idx[:, pos : pos + lv])
        pos += lv
    return out


@torch.no_grad()
def vq_targets_to_ncm_input(vq, targets):
    if hasattr(vq, "mixed_to_ncm_input"):
        return vq.mixed_to_ncm_input(targets)
    return vq.idx_to_ncm_input(torch.cat(targets, dim=1))


@torch.no_grad()
def vq_step_z_hat(vq, z_hat, level_idx, pred):
    L = vq.levels[-1]
    kind = vq_level_kinds(vq)[level_idx]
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
    next_in = vq._downsample(z_hat, vq.levels[level_idx + 1]) if level_idx < len(vq.levels) - 1 else None
    return z_hat, next_in


class _BlockCfg:
    def __init__(self, n_embd, n_head, dropout):
        self.n_embd = n_embd
        self.n_head = n_head
        self.bias = True
        self.dropout = dropout
        self.use_qk_norm = True


class LargeTSNextConceptGenerator(nn.Module):
    """6L/384d/6H block-diagonal multiscale Next-Concept Generator for Large TinyStories."""

    def __init__(
        self,
        vqvae_embed_dim,
        levels,
        level_kinds,
        codebook_v,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
    ):
        super().__init__()
        self.levels = list(levels)
        self.level_kinds = list(level_kinds)
        self.codebook_vs = (
            [int(v) for v in codebook_v] if isinstance(codebook_v, (list, tuple))
            else [int(codebook_v)] * len(self.levels)
        )
        self.n_embd = int(n_embd)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)

        self.wte = nn.Linear(vqvae_embed_dim, n_embd, bias=True)
        self.wle = nn.Embedding(len(self.levels), n_embd)
        self.l0_query = nn.Parameter(torch.zeros(1, self.levels[0], vqvae_embed_dim))
        nn.init.trunc_normal_(self.l0_query, std=0.02)

        cfg = _BlockCfg(n_embd=n_embd, n_head=n_head, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(n_layer)])
        self.ln_f = LayerNorm(n_embd, bias=True)

        head_dim = n_embd // n_head
        pos_full = torch.cat(
            [torch.zeros(1, dtype=torch.long)] + [torch.arange(lv, dtype=torch.long) for lv in self.levels]
        )
        cos_full, sin_full = precompute_rope_cos_sin(pos_full, head_dim, 100000)
        self.register_buffer("rope_cos", cos_full, persistent=False)
        self.register_buffer("rope_sin", sin_full, persistent=False)

        for k, lv in enumerate(self.levels):
            pos_k = torch.cat([torch.zeros(1, dtype=torch.long), torch.arange(lv, dtype=torch.long)])
            ck, sk = precompute_rope_cos_sin(pos_k, head_dim, 100000)
            self.register_buffer(f"rope_cos_gen_{k}", ck, persistent=False)
            self.register_buffer(f"rope_sin_gen_{k}", sk, persistent=False)

        level_id_target = torch.cat([torch.full((lv,), i, dtype=torch.long) for i, lv in enumerate(self.levels)])
        self.register_buffer("level_id_target", level_id_target, persistent=False)

        level_id_full = torch.cat([torch.full((1,), -1, dtype=torch.long), level_id_target])
        same_level = level_id_full[:, None] == level_id_full[None, :]
        is_prefix_col = level_id_full == -1
        can_attend = same_level | is_prefix_col[None, :]
        attn_mask = torch.where(can_attend, torch.zeros(()), torch.full((), float("-inf")))
        self.register_buffer("attn_mask", attn_mask.view(1, 1, *attn_mask.shape).contiguous(), persistent=False)

        self.code_heads = nn.ModuleList([nn.Linear(n_embd, v) for v in self.codebook_vs])
        self.alpha_heads = nn.ModuleList([
            nn.Linear(n_embd, 1) if kind == "omp" else nn.Identity()
            for kind in self.level_kinds
        ])

        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def forward(self, prefix_emb, x_target):
        h_prefix = self.wte(prefix_emb)
        h_target = self.wte(x_target) + self.wle(self.level_id_target)
        h = self.drop(torch.cat([h_prefix, h_target], dim=1))
        rope = (self.rope_cos, self.rope_sin)
        for blk in self.blocks:
            h = blk(h, attn_mask=self.attn_mask, rope_cos_sin=rope)
        h = self.ln_f(h)[:, 1:, :]

        outputs, pos = [], 0
        for i, lv in enumerate(self.levels):
            hi = h[:, pos : pos + lv, :]
            logits = self.code_heads[i](hi)
            if self.level_kinds[i] == "omp":
                outputs.append((logits, self.alpha_heads[i](hi)))
            else:
                outputs.append(logits)
            pos += lv
        return outputs

    @torch.no_grad()
    def forward_single_level(self, h_prefix, x_level, level_idx):
        lv = self.levels[level_idx]
        lv_emb = self.wle.weight[level_idx].view(1, 1, -1)
        h = torch.cat([h_prefix, self.wte(x_level) + lv_emb], dim=1)
        # Prefix attends only to prefix; current level attends to prefix + itself
        mask = torch.zeros(1, 1, 1 + lv, 1 + lv, dtype=h.dtype, device=h.device)
        mask[:, :, 0, 1:] = float("-inf")
        cos = getattr(self, f"rope_cos_gen_{level_idx}")
        sin = getattr(self, f"rope_sin_gen_{level_idx}")
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        h_out = self.ln_f(h)[:, 1:, :]
        logits = self.code_heads[level_idx](h_out)
        if self.level_kinds[level_idx] == "omp":
            return logits, self.alpha_heads[level_idx](h_out)
        return logits


def sample_logits(logits, temperature=1.0, top_p=1.0, generator=None):
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        remove = cum - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        flat_p = probs.reshape(-1, probs.shape[-1])
        sampled_sorted = torch.multinomial(flat_p, 1, generator=generator).view(*probs.shape[:-1], 1)
        return sorted_idx.gather(-1, sampled_sorted).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    flat_p = probs.reshape(-1, probs.shape[-1])
    return torch.multinomial(flat_p, 1, generator=generator).view(*probs.shape[:-1])


@torch.no_grad()
def generate_stories_batch(gen, frozen_s1, batch_size, device, temperature=1.0, top_p=1.0, return_stages=False, seed=42):
    gen.eval()
    prefix_id = torch.full((batch_size, 1), PAD_ID, dtype=torch.long, device=device)
    prefix_emb = frozen_s1.encoder.wte(prefix_id)
    h_prefix = gen.wte(prefix_emb)

    g_rng = torch.Generator(device="cpu").manual_seed(int(seed))
    z_hat = torch.zeros(batch_size, CONTEXT_LEN, frozen_s1.embed_dim, device=device)
    cur_in = gen.l0_query.expand(batch_size, -1, -1)
    stage_ids = []
    use_amp = device.type in ("mps", "cuda")

    for li in range(len(LEVELS)):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = gen.forward_single_level(h_prefix, cur_in, li)
        if gen.level_kinds[li] == "omp":
            logits, alpha_pred = out
            idx = sample_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_rng).to(device)
            pred = (idx.unsqueeze(-1), alpha_pred.float().clamp_min(0.0))
        else:
            logits = out
            idx = sample_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_rng).to(device)
            pred = idx

        z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
        if return_stages or li == len(LEVELS) - 1:
            stage_ids.append(frozen_s1.decoder(z_hat).argmax(dim=-1).cpu())
        if next_in is not None:
            cur_in = next_in

    return stage_ids if return_stages else stage_ids[-1]


def decode_story_ids(bpe_tok, ids):
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    clean = []
    for t in ids:
        if t == EOS_ID or t == PAD_ID:
            break
        clean.append(int(t))
    return bpe_tok.decode(clean, skip_special_tokens=True).strip()


def story_health_metrics(texts, raw_id_rows):
    entropies = []
    word_reps, char_reps, word_counts = [], [], []
    for text, ids in zip(texts, raw_id_rows):
        clean_ids = []
        for t in ids.tolist():
            if t == EOS_ID or t == PAD_ID:
                break
            clean_ids.append(t)
        if clean_ids:
            cnt = Counter(clean_ids)
            n = len(clean_ids)
            entropies.append(-sum((c / n) * math.log(c / n) for c in cnt.values()))
        else:
            entropies.append(0.0)
        ws = text.lower().split()
        word_counts.append(len(ws))
        if len(ws) >= 2:
            word_reps.append(sum(1 for a, b in zip(ws, ws[1:]) if a == b) / (len(ws) - 1))
        else:
            word_reps.append(0.0)
        st = text.strip()
        if len(st) >= 2:
            char_reps.append(sum(1 for a, b in zip(st, st[1:]) if a == b) / (len(st) - 1))
        else:
            char_reps.append(0.0)
    return {
        "mean_entropy_H": round(float(np.mean(entropies)), 4),
        "word_repeat_rate": round(float(np.mean(word_reps)), 4),
        "char_repeat_rate": round(float(np.mean(char_reps)), 4),
        "avg_words": round(float(np.mean(word_counts)), 2),
    }
