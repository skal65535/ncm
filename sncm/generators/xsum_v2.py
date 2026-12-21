"""SNCM components extracted from train_xsum_v2_12l.py."""

from __future__ import annotations

import os
import time

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from sncm.artifacts import ROOT
from sncm.artifacts import (
    maybe_push as maybe_push,
)
from sncm.generators.multi_atom import (
    CoupledMultiAtomHead,
    SharedCoupledMultiAtomHead,
    vq_encode_targets,
)
from sncm.generators.xsum import (
    EOS_ID,
    IN_VOCAB_SIZE,
    PAD_ID,
    PREFIX_LEN,
    SUMMARY_LEN,
    _BlockCfg,
)

VARIANTS = {
    "k6_s2_v1k": {
        "levels": [4, 8, 14, 22, 34, 48],
        "kinds": ["ema", "ema", "ema", "ema", "omp", "omp"],
        "vocab_sizes": [2048, 2048, 2048, 2048, 1024, 1024],
        "sparsity": 2,
        "head_mode": "shared_coupled",
    },
}


S1_EMBED_DIM = 256
S1_N_HEADS = 4
S1_DEC_LAYERS = 2
S1_PRE_QUANT_DROPOUT = 0.20
S1_FINE_DROP_PROB = 0.50
S1_FINE_DROP_MIN_KEEP = 1


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def build_stage1_model(
    variant: str,
    coherence_thresh: float = 0.60,
    pca_path: str | None = None,
    fine_drop_prob: float = S1_FINE_DROP_PROB,
    pre_quant_dropout: float = S1_PRE_QUANT_DROPOUT,
):
    spec = VARIANTS[variant]
    levels = list(spec["levels"])
    kinds = list(spec["kinds"])
    vocab_sizes = list(spec["vocab_sizes"])
    sparsity = int(spec["sparsity"])

    aux_cfg = {
        "fine_drop": {
            "prob": float(fine_drop_prob),
            "min_keep": S1_FINE_DROP_MIN_KEEP,
        }
    }
    qr_cfg = {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False}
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
        pre_quant_dropout=float(pre_quant_dropout),
        use_qk_norm=True,
    )
    model = VQVAE(
        **common,
        vqvae_vocab_size=vocab_sizes,
        vector_quantizer_config=OmegaConf.create(vq_cfg),
    )
    if pca_path is None:
        pca_path = os.path.join(ROOT, "artifacts", "xsum_exp", "gpt2_wte_pca256.pt")
    if pca_path and os.path.exists(pca_path):
        init_w = torch.load(pca_path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.encoder.wte.weight.copy_(init_w.to(model.encoder.wte.weight.dtype))
            model.decoder.output_layer.weight.copy_(init_w.to(model.decoder.output_layer.weight.dtype))
        print(f"[stage1] Initialized encoder.wte & decoder.output_layer from {pca_path}", flush=True)
    return model, common, vocab_sizes, vq_cfg


def load_stage1_v2(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = VQVAE(
        **ckpt["common"],
        vqvae_vocab_size=ckpt["vocab_sizes"],
        vector_quantizer_config=OmegaConf.create(ckpt["vq_cfg"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, ckpt


class XSumV2Generator(nn.Module):
    """12L Next-Concept Generator with per-level vocab_sizes and prefix-dropout CFG support."""

    def __init__(
        self,
        vqvae_embed_dim: int,
        levels: list[int],
        level_kinds: list[str],
        codebook_vs: list[int],
        sparsity: int = 2,
        head_mode: str = "shared_coupled",
        prefix_len: int = PREFIX_LEN,
        n_embd: int = 768,
        n_layer: int = 12,
        n_head: int = 12,
        dropout: float = 0.15,
        ctx_dim: int = 768,
    ):
        super().__init__()
        self.levels = list(levels)
        self.level_kinds = list(level_kinds)
        self.codebook_vs = list(codebook_vs)
        self.sparsity = int(sparsity)
        self.head_mode = head_mode
        self.prefix_len = int(prefix_len)
        self.n_embd = int(n_embd)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)

        self.ctx_proj = nn.Linear(ctx_dim, n_embd, bias=True)
        self.ctx_ln = LayerNorm(n_embd, bias=True)
        self.null_ctx = nn.Parameter(torch.zeros(1, 1, n_embd))
        nn.init.trunc_normal_(self.null_ctx, std=0.02)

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
            self.register_buffer(f"rope_cos_lvl_{k}", ck, persistent=False)
            self.register_buffer(f"rope_sin_lvl_{k}", sk, persistent=False)

        total_len = self.prefix_len + sum(self.levels)
        block_ids = [0] * self.prefix_len
        for li, lv in enumerate(self.levels):
            block_ids.extend([li + 1] * lv)
        b_t = torch.tensor(block_ids, dtype=torch.long)
        # Block-diagonal attention mask (exact parity with forward_single_level_hidden):
        # - Prefix (block 0) attends bidirectionally to prefix only
        # - Target level k (block k+1) attends to prefix (block 0) + level k itself
        allowed = (b_t[:, None] == b_t[None, :]) | (b_t[None, :] == 0)
        mask_f = torch.where(allowed, 0.0, float("-inf")).view(1, 1, total_len, total_len)
        self.register_buffer("train_attn_mask", mask_f, persistent=False)

        self.level_heads = nn.ModuleList()
        for kind, v_i in zip(self.level_kinds, self.codebook_vs):
            if kind == "omp":
                if head_mode == "shared_coupled":
                    self.level_heads.append(
                        SharedCoupledMultiAtomHead(n_embd, vqvae_embed_dim, v_i, sparsity=self.sparsity)
                    )
                else:
                    self.level_heads.append(
                        CoupledMultiAtomHead(n_embd, vqvae_embed_dim, v_i, sparsity=self.sparsity)
                    )
            else:
                self.level_heads.append(nn.Linear(n_embd, v_i, bias=True))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def encode_prefix(self, prefix_ctx: torch.Tensor, drop_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ctx_ln(self.ctx_proj(prefix_ctx))
        if drop_mask is not None and drop_mask.any():
            null = self.null_ctx.expand_as(h)
            h = torch.where(drop_mask.view(-1, 1, 1), null, h)
        return h

    def _build_mask(self, base_mask, prefix_pad_mask, total_len):
        if prefix_pad_mask is None:
            return base_mask
        B = prefix_pad_mask.shape[0]
        safe = prefix_pad_mask.clone()
        all_pad = safe.all(dim=1)
        if all_pad.any():
            safe[all_pad, 0] = False
        bias = torch.zeros((B, 1, 1, total_len), dtype=base_mask.dtype, device=base_mask.device)
        bias[:, :, :, : self.prefix_len] = torch.where(safe[:, None, None, :], float("-inf"), 0.0)
        return base_mask + bias

    def forward(self, prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=None, drop_mask=None, coherence_thresh=0.60):
        B = x_target.shape[0]
        h_pref = self.encode_prefix(prefix_ctx, drop_mask=drop_mask)
        if drop_mask is not None and drop_mask.any() and prefix_pad_mask is not None:
            eff_pad = prefix_pad_mask.clone()
            eff_pad[drop_mask] = False
        else:
            eff_pad = prefix_pad_mask

        lvl_emb_list = []
        for li, lv in enumerate(self.levels):
            lvl_emb_list.append(self.wle.weight[li].view(1, 1, -1).expand(B, lv, -1))
        h_tgt = self.wte(x_target) + torch.cat(lvl_emb_list, dim=1)
        h = self.drop(torch.cat([h_pref, h_tgt], dim=1))

        total_len = self.prefix_len + sum(self.levels)
        mask = self._build_mask(self.train_attn_mask, eff_pad, total_len)
        rope = (self.rope_cos, self.rope_sin)
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=rope)
        h = self.ln_f(h)

        outputs = []
        offset = self.prefix_len
        for li, lv in enumerate(self.levels):
            h_li = h[:, offset : offset + lv, :]
            offset += lv
            if self.level_kinds[li] == "omp":
                tgt_sup, _ = targets[li]
                outputs.append(
                    self.level_heads[li].forward_teacher_forced(
                        h_li, tgt_sup, dicts_norm[li], coherence_thresh=coherence_thresh
                    )
                )
            else:
                outputs.append(self.level_heads[li](h_li))
        return outputs

    def forward_single_level_hidden(self, h_prefix, cur_in, level_idx: int, prefix_pad_mask=None):
        lv = cur_in.shape[1]
        h_lvl = self.wte(cur_in) + self.wle.weight[level_idx].view(1, 1, -1)
        h = torch.cat([h_prefix, h_lvl], dim=1)
        total_len = self.prefix_len + lv
        base = torch.zeros((1, 1, total_len, total_len), dtype=torch.float32, device=h.device)
        base[:, :, : self.prefix_len, self.prefix_len :] = float("-inf")
        mask = self._build_mask(base, prefix_pad_mask, total_len)
        cos = getattr(self, f"rope_cos_lvl_{level_idx}")
        sin = getattr(self, f"rope_sin_lvl_{level_idx}")
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        h = self.ln_f(h)
        return h[:, self.prefix_len :, :]


def _sample_omp_v2(head, h_cond, h_uncond, dict_norm, soft_omp: bool, soft_temp: float, coherence_thresh: float, cfg_scale: float):
    B_h, L_h, _ = h_cond.shape
    D_fp32 = dict_norm.float()
    V = D_fp32.shape[0]
    chosen_atoms, soft_atoms, chosen_idx = [], [], []
    chosen_mask = torch.zeros(B_h, L_h, V, dtype=torch.bool, device=h_cond.device)
    selected_mask = torch.zeros(B_h, L_h, V, dtype=torch.bool, device=h_cond.device)
    is_shared = hasattr(head, "slot_emb")
    state_c, state_u, running_sum = h_cond, h_uncond, None

    for k in range(head.sparsity):
        if is_shared:
            se = head.slot_emb.weight[k].view(1, 1, -1).expand(B_h, L_h, -1).to(h_cond.dtype)
            if k == 0:
                hk_c = state_c + se
                hk_u = (state_u + se) if state_u is not None else None
            else:
                mean_d = running_sum / float(k)
                state_c = state_c + head.step_cond(torch.cat([state_c, chosen_atoms[-1], mean_d, se], dim=-1))
                hk_c = state_c
                if state_u is not None:
                    state_u = state_u + head.step_cond(torch.cat([state_u, chosen_atoms[-1], mean_d, se], dim=-1))
                    hk_u = state_u
                else:
                    hk_u = None
            logits_c = head.code_head(hk_c).float()
            logits_u = head.code_head(hk_u).float() if hk_u is not None else None
        else:
            hk_c = h_cond if k == 0 else (h_cond + head.slot_conds[k - 1](torch.cat([h_cond] + chosen_atoms, dim=-1)))
            hk_u = (
                (h_uncond if k == 0 else (h_uncond + head.slot_conds[k - 1](torch.cat([h_uncond] + chosen_atoms, dim=-1))))
                if h_uncond is not None
                else None
            )
            logits_c = head.code_heads[k](hk_c).float()
            logits_u = head.code_heads[k](hk_u).float() if hk_u is not None else None

        logits_k = logits_c + cfg_scale * (logits_c - logits_u) if (logits_u is not None and cfg_scale > 0.0) else logits_c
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

    parts = [h_cond] + chosen_atoms + CoupledMultiAtomHead._pairwise_cos(chosen_atoms)
    alp = head.alpha_head(torch.cat(parts, dim=-1)).float().clamp_min(0.0)
    if soft_omp:
        return sum(alp[..., k : k + 1] * soft_atoms[k] for k in range(head.sparsity)), True
    return (torch.stack(chosen_idx, dim=-1), alp), False


def _vq_step_from_emb(vq, z_hat: torch.Tensor, level_idx: int, q_BLC: torch.Tensor):
    L = vq.levels[-1]
    quantized = vq._upsample(q_BLC, L) if level_idx != len(vq.levels) - 1 else q_BLC
    quantized = vq._apply_quant_resi(quantized, level_idx)
    z_hat = z_hat + quantized
    next_in = vq._downsample(z_hat, vq.levels[level_idx + 1]) if level_idx < len(vq.levels) - 1 else None
    return z_hat, next_in


def _collapse_ctc_xsum(tok, ids_row: torch.Tensor) -> str:
    out, prev = [], None
    for tid in ids_row.tolist():
        if tid == EOS_ID:
            break
        if tid == PAD_ID:
            continue
        if tid == prev:
            continue
        out.append(tid)
        prev = tid
    return tok.decode(out, skip_special_tokens=True).strip()


@torch.no_grad()
def preencode_targets_v2(frozen_s1, train_sums, device, sparsity: int, chunk_size: int = 512):
    n = train_sums.shape[0]
    levels = list(frozen_s1.vq.levels)
    kinds = list(frozen_s1.vq.kinds)
    bufs = []
    for lv, kd in zip(levels, kinds):
        if kd == "omp":
            bufs.append((torch.empty((n, lv, sparsity), dtype=torch.int16), torch.empty((n, lv, sparsity), dtype=torch.float16)))
        else:
            bufs.append(torch.empty((n, lv), dtype=torch.int16))
    use_amp = device.type in ("cuda", "mps")
    t0 = time.time()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        s = train_sums[start:end].long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = frozen_s1.encode_z(s)
        tgts = vq_encode_targets(frozen_s1.vq, z.float())
        for li, kd in enumerate(kinds):
            if kd == "omp":
                sup, alp = tgts[li]
                bufs[li][0][start:end] = sup.cpu().to(torch.int16)
                bufs[li][1][start:end] = alp.cpu().to(torch.float16)
            else:
                bufs[li][start:end] = tgts[li].cpu().to(torch.int16)
    print(f"[preencode] encoded {n} XSum summaries in {time.time()-t0:.1f}s", flush=True)
    return bufs


HUB_PREFIX = "showcase_12l_v2"


def ensure_xsum_data(data_repo: str) -> tuple[str, str]:
    xsum_dir = os.path.join(ROOT, "artifacts", "xsum_exp")
    os.makedirs(xsum_dir, exist_ok=True)
    needed = [
        ("xsum_exp/xsum_tokens.pt", os.path.join(xsum_dir, "xsum_tokens.pt")),
        ("xsum_exp/test_samples_500.json", os.path.join(xsum_dir, "test_samples_500.json")),
        ("xsum_exp/gpt2_wte_pca256.pt", os.path.join(xsum_dir, "gpt2_wte_pca256.pt")),
    ]
    for remote_path, local_path in needed:
        if not os.path.exists(local_path):
            print(f"[fetch] {data_repo}/{remote_path} -> {local_path}", flush=True)
            hf_hub_download(repo_id=data_repo, filename=remote_path, local_dir=os.path.join(ROOT, "artifacts"))
    return needed[0][1], needed[1][1]
