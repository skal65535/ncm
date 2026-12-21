"""SNCM components extracted from train_xsum_omp_s2.py."""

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
SCHEDULES = {
    "k9": {
        "levels": [4, 6, 10, 14, 20, 26, 32, 40, 48],
        "kinds": ["ema"] * 6 + ["omp"] * 3,
    },
    "k6": {
        "levels": [4, 8, 14, 22, 34, 48],
        "kinds": ["ema"] * 3 + ["omp"] * 3,
    },
    "k6_ema": {
        "levels": [4, 8, 14, 22, 34, 48],
        "kinds": ["ema"] * 6,
    },
    "k5": {
        "levels": [4, 10, 18, 30, 48],
        "kinds": ["ema"] * 3 + ["omp"] * 2,
    },
    "k5_ema": {
        "levels": [4, 10, 18, 30, 48],
        "kinds": ["ema"] * 5,
    },
    "k4": {
        "levels": [4, 12, 26, 48],
        "kinds": ["ema"] * 2 + ["omp"] * 2,
    },
    "k4_ema": {
        "levels": [4, 12, 26, 48],
        "kinds": ["ema"] * 4,
    },
}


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


def sync_device(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def get_tokenizer():
    return GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)


def decode_summary_ids(tok, ids):
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    out = []
    for t in ids:
        if t == EOS_ID or t == PAD_ID or t >= 50257:
            break
        out.append(int(t))
    return tok.decode(out, skip_special_tokens=True).strip()


def build_stage1_vqvae(
    schedule: str = "k9",
    sparsity: int = 2,
    pursuit: str = "cholesky_omp",
    coherence_thresh: float = 0.60,
    restart_threshold: float = 0.0,
    clean_ste: bool = True,
):
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown schedule: {schedule}")
    levels = list(SCHEDULES[schedule]["levels"])
    kinds = list(SCHEDULES[schedule]["kinds"])

    if all(k == "ema" for k in kinds):
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": levels},
        }
    else:
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": kinds,
            "sparsity": int(sparsity),
            "signed": True,
            "pursuit": str(pursuit),
            "coherence_thresh": float(coherence_thresh),
            "clean_ste": bool(clean_ste),
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": levels},
        }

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
    vocab_sizes = [S1_CODEBOOK_V] * len(levels)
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


class CoupledMultiAtomHead(nn.Module):
    """Lightweight intra-level sequential micro-head for s >= 1 OMP levels.

    Slot 0: h -> logits_0
    Slot k (k >= 1): h_k = h + MLP([h, d_{i_0}, ..., d_{i_{k-1}}]) -> logits_k
    Alpha: MLP([h, d_{i_0}, ..., d_{i_{s-1}}, pairwise_cos]) -> (alpha_0, ..., alpha_{s-1})

    Adds zero extra Transformer passes while conditioning every subsequent atom and
    the amplitude vector on the exact previously selected dictionary atoms.
    """

    def __init__(self, n_embd: int, vq_dim: int, vocab_size: int, sparsity: int):
        super().__init__()
        self.n_embd = int(n_embd)
        self.vq_dim = int(vq_dim)
        self.vocab_size = int(vocab_size)
        self.sparsity = int(sparsity)

        self.code_heads = nn.ModuleList([
            nn.Linear(n_embd, vocab_size) for _ in range(self.sparsity)
        ])
        self.slot_conds = nn.ModuleList([
            nn.Sequential(
                LayerNorm(n_embd + k * vq_dim, bias=True),
                nn.Linear(n_embd + k * vq_dim, n_embd),
                nn.SiLU(),
                nn.Linear(n_embd, n_embd),
            )
            for k in range(1, self.sparsity)
        ])
        n_pairs = self.sparsity * (self.sparsity - 1) // 2
        alpha_in = n_embd + self.sparsity * vq_dim + n_pairs
        self.alpha_head = nn.Sequential(
            LayerNorm(alpha_in, bias=True),
            nn.Linear(alpha_in, n_embd // 2),
            nn.SiLU(),
            nn.Linear(n_embd // 2, self.sparsity),
        )

    @staticmethod
    def _pairwise_cos(atoms_list):
        pairs = []
        s = len(atoms_list)
        for a in range(s):
            for b in range(a + 1, s):
                pairs.append((atoms_list[a] * atoms_list[b]).sum(dim=-1, keepdim=True))
        return pairs

    def forward_teacher_forced(self, h, tgt_support, D_norm, coherence_thresh: float = 1.0):
        """Returns (logits_list[s], alpha_pred (B, L, s)).

        Masks already-selected ground-truth atoms (and coherent neighbors when
        `coherence_thresh < 1.0`) in slots k >= 1 to match inference.
        """
        logits_list = []
        chosen_atoms = []
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        use_coh = coherence_thresh < 1.0
        if use_coh:
            chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
            selected_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
            D_fp32 = D_norm.float()
        for k in range(self.sparsity):
            if k == 0:
                hk = h
            else:
                cond = torch.cat([h] + chosen_atoms, dim=-1)
                hk = h + self.slot_conds[k - 1](cond)
            logits_k = self.code_heads[k](hk)
            if k > 0:
                if use_coh:
                    exhausted = selected_mask.all(dim=-1, keepdim=True)
                    eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
                    # Never mask the ground-truth label due to floating-point boundary ties
                    eff_mask = eff_mask.scatter(-1, tgt_support[..., k:k + 1], False)
                    logits_k = logits_k.masked_fill(eff_mask, -1e9)
                else:
                    prev_ids = tgt_support[..., :k]  # (B, L, k)
                    logits_k = logits_k.scatter(-1, prev_ids, -1e9)
            logits_list.append(logits_k)
            idx_k = tgt_support[..., k]
            d_k = D_norm[idx_k].to(h.dtype)  # (B, L, vq_dim)
            chosen_atoms.append(d_k)
            if use_coh and k + 1 < self.sparsity:
                with torch.no_grad():
                    chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                    selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                    sim = torch.matmul(D_fp32[idx_k], D_fp32.t()).abs()
                    selected_mask |= (sim >= coherence_thresh)

        parts = [h] + chosen_atoms + self._pairwise_cos(chosen_atoms)
        alpha_pred = self.alpha_head(torch.cat(parts, dim=-1))  # (B, L, s)
        return logits_list, alpha_pred

    @torch.no_grad()
    def sample_level(
        self, h, D_norm, temperature=0.0, top_p=0.9, generator=None,
        coherence_thresh=1.0, clamp_nonneg=True, tail_temperature=None,
    ):
        """Autoregressively samples slots 0..s-1 within the level, then predicts alpha.

        When `tail_temperature` is set (e.g. 0.0), slot 0 uses `temperature` while
        refinement slots 1..s-1 use `tail_temperature`.
        """
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        chosen_ids = []
        chosen_atoms = []
        chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        selected_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        D_fp32 = D_norm.float()

        for k in range(self.sparsity):
            if k == 0:
                hk = h
            else:
                cond = torch.cat([h] + chosen_atoms, dim=-1)
                hk = h + self.slot_conds[k - 1](cond)
            logits_k = self.code_heads[k](hk).float()
            if k > 0:
                exhausted = selected_mask.all(dim=-1, keepdim=True)
                eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
                logits_k = logits_k.masked_fill(eff_mask, float("-inf"))

            temp_k = temperature if (k == 0 or tail_temperature is None) else float(tail_temperature)
            if temp_k > 0.0 and device.type == "mps":
                idx_k = sample_logits(logits_k.cpu(), temperature=temp_k, top_p=top_p, generator=generator).to(device)
            else:
                idx_k = sample_logits(logits_k, temperature=temp_k, top_p=top_p, generator=generator)

            chosen_ids.append(idx_k)
            d_k_fp32 = D_fp32[idx_k]  # (B, L, vq_dim)
            chosen_atoms.append(d_k_fp32.to(h.dtype))

            if k + 1 < self.sparsity:
                chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                if coherence_thresh < 1.0:
                    sim = torch.matmul(d_k_fp32, D_fp32.t()).abs()
                    selected_mask |= (sim >= coherence_thresh)

        support = torch.stack(chosen_ids, dim=-1)  # (B, L, s)
        parts = [h] + chosen_atoms + self._pairwise_cos(chosen_atoms)
        alpha_pred = self.alpha_head(torch.cat(parts, dim=-1)).float()
        if clamp_nonneg:
            alpha_pred = alpha_pred.clamp_min(0.0)
        return support, alpha_pred


class SharedCoupledMultiAtomHead(nn.Module):
    """Parameter-lean recurrent intra-level coupled head for arbitrary s >= 1.

    Uses ONE shared vocabulary classifier across all s slots (all slots draw from the
    same dictionary) plus a recurrent residual state updated with the previously chosen
    atom and running mean atom:
      h_0 = h + slot_emb[0] -> shared_code_head(h_0)
      h_k = h_{k-1} + MLP([h_{k-1}, d_{k-1}, mean(d_{0..k-1}), slot_emb[k]])
    Alpha head uses [h, d_0..d_{s-1}, pairwise_cos] just like CoupledMultiAtomHead.
    """

    def __init__(self, n_embd: int, vq_dim: int, vocab_size: int, sparsity: int):
        super().__init__()
        self.n_embd = int(n_embd)
        self.vq_dim = int(vq_dim)
        self.vocab_size = int(vocab_size)
        self.sparsity = int(sparsity)

        self.code_head = nn.Linear(n_embd, vocab_size)
        self.slot_emb = nn.Embedding(self.sparsity, n_embd)
        nn.init.normal_(self.slot_emb.weight, mean=0.0, std=0.02)

        step_in = n_embd + 2 * vq_dim + n_embd
        self.step_cond = nn.Sequential(
            LayerNorm(step_in, bias=True),
            nn.Linear(step_in, n_embd),
            nn.SiLU(),
            nn.Linear(n_embd, n_embd),
        )
        n_pairs = self.sparsity * (self.sparsity - 1) // 2
        alpha_in = n_embd + self.sparsity * vq_dim + n_pairs
        self.alpha_head = nn.Sequential(
            LayerNorm(alpha_in, bias=True),
            nn.Linear(alpha_in, n_embd // 2),
            nn.SiLU(),
            nn.Linear(n_embd // 2, self.sparsity),
        )

    def forward_teacher_forced(self, h, tgt_support, D_norm, coherence_thresh: float = 1.0):
        logits_list = []
        chosen_atoms = []
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        use_coh = coherence_thresh < 1.0
        if use_coh:
            chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
            selected_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
            D_fp32 = D_norm.float()
        state = h
        running_sum = None
        for k in range(self.sparsity):
            se = self.slot_emb.weight[k].view(1, 1, -1).expand(B, L, -1).to(h.dtype)
            if k == 0:
                hk = state + se
            else:
                mean_d = running_sum / float(k)
                cond = torch.cat([state, chosen_atoms[-1], mean_d, se], dim=-1)
                state = state + self.step_cond(cond)
                hk = state
            logits_k = self.code_head(hk)
            if k > 0:
                if use_coh:
                    exhausted = selected_mask.all(dim=-1, keepdim=True)
                    eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
                    eff_mask = eff_mask.scatter(-1, tgt_support[..., k:k + 1], False)
                    logits_k = logits_k.masked_fill(eff_mask, -1e9)
                else:
                    prev_ids = tgt_support[..., :k]
                    logits_k = logits_k.scatter(-1, prev_ids, -1e9)
            logits_list.append(logits_k)
            idx_k = tgt_support[..., k]
            d_k = D_norm[idx_k].to(h.dtype)
            chosen_atoms.append(d_k)
            running_sum = d_k if running_sum is None else (running_sum + d_k)
            if use_coh and k + 1 < self.sparsity:
                with torch.no_grad():
                    chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                    selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                    sim = torch.matmul(D_fp32[idx_k], D_fp32.t()).abs()
                    selected_mask |= (sim >= coherence_thresh)

        parts = [h] + chosen_atoms + CoupledMultiAtomHead._pairwise_cos(chosen_atoms)
        alpha_pred = self.alpha_head(torch.cat(parts, dim=-1))
        return logits_list, alpha_pred

    @torch.no_grad()
    def sample_level(
        self, h, D_norm, temperature=0.0, top_p=0.9, generator=None,
        coherence_thresh=1.0, clamp_nonneg=True, tail_temperature=None,
    ):
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        chosen_ids = []
        chosen_atoms = []
        chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        selected_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        D_fp32 = D_norm.float()
        state = h
        running_sum = None

        for k in range(self.sparsity):
            se = self.slot_emb.weight[k].view(1, 1, -1).expand(B, L, -1).to(h.dtype)
            if k == 0:
                hk = state + se
            else:
                mean_d = running_sum / float(k)
                cond = torch.cat([state, chosen_atoms[-1], mean_d, se], dim=-1)
                state = state + self.step_cond(cond)
                hk = state
            logits_k = self.code_head(hk).float()
            if k > 0:
                exhausted = selected_mask.all(dim=-1, keepdim=True)
                eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
                logits_k = logits_k.masked_fill(eff_mask, float("-inf"))

            temp_k = temperature if (k == 0 or tail_temperature is None) else float(tail_temperature)
            if temp_k > 0.0 and device.type == "mps":
                idx_k = sample_logits(logits_k.cpu(), temperature=temp_k, top_p=top_p, generator=generator).to(device)
            else:
                idx_k = sample_logits(logits_k, temperature=temp_k, top_p=top_p, generator=generator)

            chosen_ids.append(idx_k)
            d_k_fp32 = D_fp32[idx_k]
            d_k = d_k_fp32.to(h.dtype)
            chosen_atoms.append(d_k)
            running_sum = d_k if running_sum is None else (running_sum + d_k)

            if k + 1 < self.sparsity:
                chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                if coherence_thresh < 1.0:
                    sim = torch.matmul(d_k_fp32, D_fp32.t()).abs()
                    selected_mask |= (sim >= coherence_thresh)

        support = torch.stack(chosen_ids, dim=-1)
        parts = [h] + chosen_atoms + CoupledMultiAtomHead._pairwise_cos(chosen_atoms)
        alpha_pred = self.alpha_head(torch.cat(parts, dim=-1)).float()
        if clamp_nonneg:
            alpha_pred = alpha_pred.clamp_min(0.0)
        return support, alpha_pred


class IndependentMultiAtomHead(nn.Module):
    """Ablation control: independent linear heads for all s slots and alpha from h alone."""

    def __init__(self, n_embd: int, vocab_size: int, sparsity: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.sparsity = int(sparsity)
        self.code_heads = nn.ModuleList([
            nn.Linear(n_embd, vocab_size) for _ in range(self.sparsity)
        ])
        self.alpha_head = nn.Linear(n_embd, self.sparsity)

    def forward_teacher_forced(self, h, tgt_support, D_norm, coherence_thresh: float = 1.0):
        del tgt_support, D_norm, coherence_thresh
        logits_list = [head(h) for head in self.code_heads]
        alpha_pred = self.alpha_head(h)
        return logits_list, alpha_pred

    @torch.no_grad()
    def sample_level(
        self, h, D_norm, temperature=0.0, top_p=0.9, generator=None,
        coherence_thresh=1.0, clamp_nonneg=True, tail_temperature=None,
    ):
        del D_norm, coherence_thresh
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        chosen_ids = []
        chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        for k in range(self.sparsity):
            logits_k = self.code_heads[k](h).float()
            if k > 0:
                logits_k = logits_k.masked_fill(chosen_mask, float("-inf"))
            temp_k = temperature if (k == 0 or tail_temperature is None) else float(tail_temperature)
            if temp_k > 0.0 and device.type == "mps":
                idx_k = sample_logits(logits_k.cpu(), temperature=temp_k, top_p=top_p, generator=generator).to(device)
            else:
                idx_k = sample_logits(logits_k, temperature=temp_k, top_p=top_p, generator=generator)
            chosen_ids.append(idx_k)
            if k + 1 < self.sparsity:
                chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
        support = torch.stack(chosen_ids, dim=-1)
        alpha_pred = self.alpha_head(h).float()
        if clamp_nonneg:
            alpha_pred = alpha_pred.clamp_min(0.0)
        return support, alpha_pred


class MultiAtomXSumGenerator(nn.Module):
    """Conditional Next-Concept Generator supporting arbitrary schedules, s >= 1 OMP,
    and coupled vs. independent intra-level multi-atom heads."""

    def __init__(
        self,
        vqvae_embed_dim,
        levels,
        level_kinds,
        codebook_v,
        sparsity=2,
        head_mode="coupled",
        prefix_len=PREFIX_LEN,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
        ctx_dim=768,
    ):
        super().__init__()
        if head_mode not in ("coupled", "shared_coupled", "independent"):
            raise ValueError(
                f"head_mode must be 'coupled', 'shared_coupled', or 'independent', got {head_mode!r}"
            )
        self.levels = list(levels)
        self.level_kinds = list(level_kinds)
        self.codebook_v = int(codebook_v)
        self.sparsity = int(sparsity)
        self.head_mode = head_mode
        self.prefix_len = int(prefix_len)
        self.n_embd = int(n_embd)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)

        self.ctx_proj = nn.Linear(ctx_dim, n_embd, bias=True)
        self.ctx_ln = LayerNorm(n_embd, bias=True)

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

        # Output heads per level
        heads = []
        for kind in self.level_kinds:
            if kind == "ema":
                heads.append(nn.Linear(n_embd, self.codebook_v))
            else:
                if head_mode == "coupled":
                    heads.append(CoupledMultiAtomHead(n_embd, vqvae_embed_dim, self.codebook_v, self.sparsity))
                elif head_mode == "shared_coupled":
                    heads.append(SharedCoupledMultiAtomHead(n_embd, vqvae_embed_dim, self.codebook_v, self.sparsity))
                else:
                    heads.append(IndependentMultiAtomHead(n_embd, self.codebook_v, self.sparsity))
        self.level_heads = nn.ModuleList(heads)

        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    _prefix_pad_bias = staticmethod(prefix_pad_bias)

    def forward(
        self, prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=None,
        coherence_thresh: float = 1.0, return_hidden: bool = False,
    ):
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
        h_levels = []
        pos = 0
        for i, lv in enumerate(self.levels):
            hi = h[:, pos:pos + lv, :]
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
    def forward_single_level_hidden(self, h_prefix, x_level, level_idx, prefix_pad_mask=None):
        P = self.prefix_len
        lv = self.levels[level_idx]
        lv_emb = self.wle.weight[level_idx].view(1, 1, -1)
        h_cur = self.wte(x_level) + lv_emb
        h = torch.cat([h_prefix, h_cur], dim=1)

        mask = torch.zeros(1, 1, P + lv, P + lv, dtype=h.dtype, device=h.device)
        mask[:, :, :P, P:] = float("-inf")
        if prefix_pad_mask is not None:
            mask = mask + self._prefix_pad_bias(prefix_pad_mask, P + lv, mask.dtype, h.device)

        cos = getattr(self, f"rope_cos_gen_{level_idx}")
        sin = getattr(self, f"rope_sin_gen_{level_idx}")
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        return self.ln_f(h)[:, P:, :]


@torch.no_grad()
def encode_prefix_with_gpt2(gpt2, prefix_ids, device):
    pad_mask = (prefix_ids == PAD_ID)
    safe_ids = prefix_ids.masked_fill(pad_mask, EOS_ID)
    attn_mask = (~pad_mask).long()
    all_pad = attn_mask.sum(dim=1) == 0
    if all_pad.any():
        attn_mask[all_pad, 0] = 1
    use_amp = (device.type in ("mps", "cuda"))
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        h = gpt2(input_ids=safe_ids, attention_mask=attn_mask).last_hidden_state
    return h.float(), pad_mask


@torch.no_grad()
def get_normalized_dicts(vq):
    kinds = vq_level_kinds(vq)
    out = []
    for li, k in enumerate(kinds):
        if k == "omp":
            out.append(F.normalize(vq.units[li].dictionary.detach().float(), p=2, dim=-1))
        else:
            out.append(None)
    return out


@torch.no_grad()
def generate_summaries_batch(
    gen, frozen_s1, gpt2, prefix_ids, device, dicts_norm,
    temperature=0.0, top_p=0.9, seed=0, coherence_thresh=1.0, clamp_nonneg=True,
    tail_temperature=None,
):
    gen.eval()
    B = prefix_ids.shape[0]
    prefix_ids = prefix_ids.long().to(device)
    prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, prefix_ids, device)
    h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))

    g_cpu = torch.Generator(device=device if device.type != "mps" else "cpu")
    g_cpu.manual_seed(seed)

    z_hat = torch.zeros(B, SUMMARY_LEN, frozen_s1.embed_dim, device=device)
    cur_in = gen.l0_query.expand(B, -1, -1)

    use_amp = (device.type in ("mps", "cuda"))
    for li in range(len(gen.levels)):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
        if gen.level_kinds[li] == "omp":
            sup, alp = gen.level_heads[li].sample_level(
                h_out, dicts_norm[li],
                temperature=temperature, top_p=top_p, generator=g_cpu,
                coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
                tail_temperature=tail_temperature,
            )
            pred = (sup, alp)
        else:
            logits = gen.level_heads[li](h_out)
            if temperature > 0.0 and device.type == "mps":
                idx = sample_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(device)
            else:
                idx = sample_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
            pred = idx

        z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
        if next_in is not None:
            cur_in = next_in

    dec_logits = frozen_s1.decoder(z_hat)
    return dec_logits.argmax(dim=-1).cpu()


def text_health_metrics(texts):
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


@torch.no_grad()
def reconstruct_teacher_forced_z_hat(
    gen, vq, h_levels, outputs, dicts_norm, coherence_thresh: float = 1.0, clamp_nonneg: bool = True
):
    """Reconstruct z_hat from teacher-forced per-level hidden states cleanly.

    For OMP levels, runs greedy `sample_level` on `h_levels[li]` so every slot is
    distinct, coherence-masked, and paired with `alpha_pred` conditioned on the actual
    predicted atoms (never mixing argmax support with GT-conditioned alpha).
    """
    B = h_levels[0].shape[0]
    L_out = vq.levels[-1]
    z_hat_pred = torch.zeros(B, L_out, vq.embed_dim, device=h_levels[0].device, dtype=torch.float32)
    for li in range(len(gen.levels)):
        if gen.level_kinds[li] == "omp":
            sup_g, alp_g = gen.level_heads[li].sample_level(
                h_levels[li], dicts_norm[li],
                temperature=0.0, coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
            )
            z_hat_pred, _ = vq_step_z_hat(vq, z_hat_pred, li, (sup_g, alp_g))
        else:
            pred_idx = outputs[li].argmax(-1)
            z_hat_pred, _ = vq_step_z_hat(vq, z_hat_pred, li, pred_idx)
    return z_hat_pred
