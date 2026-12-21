"""SNCM components extracted from train_tinystories_omp_showcase.py."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from sncm.generators.multi_atom import (
    SharedCoupledMultiAtomHead,
    sample_logits,
    vq_step_z_hat,
)
from sncm.generators.tinystories import (
    CONTEXT_LEN,
    IN_VOCAB_SIZE,
    PAD_ID,
)

TS_OMP_LEVELS = [1, 8, 20, 40, 76, 128]  # K=6, sum=273 (vs K=12, sum=641)
TS_OMP_KINDS = ["ema", "ema", "ema", "ema", "omp", "omp"]
S1_EMBED_DIM = 256
S1_CODEBOOK_V = 2048
S1_N_LAYERS = 4
S1_DEC_LAYERS = 4


class _BlockCfg:
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        self.n_embd = n_embd
        self.n_head = n_head
        self.bias = True
        self.dropout = dropout
        self.use_qk_norm = True


class MultiAtomTSGenerator(nn.Module):
    """Unconditional block-diagonal Next-Concept Transformer with shared_coupled multi-atom OMP heads."""

    def __init__(
        self,
        vqvae_embed_dim: int,
        levels: list[int],
        level_kinds: list[str],
        codebook_v: int = S1_CODEBOOK_V,
        sparsity: int = 4,
        n_embd: int = 768,
        n_layer: int = 12,
        n_head: int = 12,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.levels = list(levels)
        self.level_kinds = list(level_kinds)
        self.codebook_v = int(codebook_v)
        self.sparsity = int(sparsity)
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

        self.heads = nn.ModuleList([
            SharedCoupledMultiAtomHead(n_embd, vqvae_embed_dim, self.codebook_v, self.sparsity)
            if kind == "omp"
            else nn.Linear(n_embd, self.codebook_v)
            for kind in self.level_kinds
        ])

        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def forward(self, prefix_emb, x_target, targets, dicts_norm, coherence_thresh: float = 0.60):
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
            if self.level_kinds[i] == "omp":
                tgt_sup = targets[i][0]
                outputs.append(
                    self.heads[i].forward_teacher_forced(
                        hi, tgt_sup, dicts_norm[i], coherence_thresh=coherence_thresh
                    )
                )
            else:
                outputs.append(self.heads[i](hi))
            pos += lv
        return outputs

    @torch.no_grad()
    def forward_single_level_hidden(self, h_prefix, x_level, level_idx: int):
        lv = self.levels[level_idx]
        lv_emb = self.wle.weight[level_idx].view(1, 1, -1)
        h = torch.cat([h_prefix, self.wte(x_level) + lv_emb], dim=1)
        mask = torch.zeros(1, 1, 1 + lv, 1 + lv, dtype=h.dtype, device=h.device)
        mask[:, :, 0, 1:] = float("-inf")
        cos = getattr(self, f"rope_cos_gen_{level_idx}")
        sin = getattr(self, f"rope_sin_gen_{level_idx}")
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        return self.ln_f(h)[:, 1:, :]


def build_ts_omp_stage1(sparsity: int = 4, coherence_thresh: float = 0.60):
    vq_cfg = {
        "clss": "hybrid_multiscale_quantizer",
        "kinds": list(TS_OMP_KINDS),
        "sparsity": int(sparsity),
        "signed": True,
        "pursuit": "cholesky_omp",
        "coherence_thresh": float(coherence_thresh),
        "clean_ste": True,
        "decay": 0.99,
        "epsilon": 1e-5,
        "commitment_cost": 0.25,
        "restart_threshold": 0.0,
        "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
        "levels": {"use_manual_levels": True, "manual_levels": list(TS_OMP_LEVELS)},
    }
    common = dict(
        in_vocab_size=IN_VOCAB_SIZE,
        context_length=CONTEXT_LEN,
        compression_factor=1,
        embed_dim=S1_EMBED_DIM,
        n_layers=S1_N_LAYERS,
        dec_layers=S1_DEC_LAYERS,
        dropout=0.1,
        pre_quant_groupnorm=8,
        use_qk_norm=True,
    )
    vocab_sizes = [S1_CODEBOOK_V] * len(TS_OMP_LEVELS)
    model = VQVAE(
        **common,
        vqvae_vocab_size=vocab_sizes,
        vector_quantizer_config=OmegaConf.create(vq_cfg),
    )
    return model, common, vocab_sizes, vq_cfg


def load_ts_omp_stage1(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = VQVAE(
        **ckpt["common"],
        vqvae_vocab_size=ckpt["vqvae_vocab_size"],
        vector_quantizer_config=OmegaConf.create(ckpt["vq_cfg"]),
    )
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    bad = [k for k in missing + unexpected if not k.endswith("ema_usage")]
    assert not bad, f"Unexpected state_dict mismatch: {bad}"
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def load_ts_omp_stage2(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    gen = MultiAtomTSGenerator(
        vqvae_embed_dim=int(ckpt.get("vqvae_embed_dim", S1_EMBED_DIM)),
        levels=ckpt["levels"],
        level_kinds=ckpt["level_kinds"],
        codebook_v=int(ckpt.get("codebook_v", S1_CODEBOOK_V)),
        sparsity=int(ckpt.get("sparsity", 4)),
        n_embd=int(ckpt.get("n_embd", 768)),
        n_layer=int(ckpt.get("n_layer", 12)),
        n_head=int(ckpt.get("n_head", 12)),
        dropout=0.0,
    )
    gen.load_state_dict(ckpt["state_dict"], strict=True)
    gen.to(device).eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen, ckpt


@torch.no_grad()
def generate_ts_omp_batch(
    gen: MultiAtomTSGenerator,
    frozen_s1: VQVAE,
    dicts_norm,
    batch_size: int,
    device,
    temperature: float = 0.85,
    top_p: float = 0.9,
    tail_temperature: float | None = 0.0,
    coherence_thresh: float = 0.60,
    clamp_nonneg: bool = True,
    return_stages: bool = False,
    seed: int = 42,
    token_picker=None,
):
    gen.eval()
    prefix_id = torch.full((batch_size, 1), PAD_ID, dtype=torch.long, device=device)
    prefix_emb = frozen_s1.encoder.wte(prefix_id)
    h_prefix = gen.wte(prefix_emb)

    gen_dev = "cpu" if device.type == "mps" else device
    g_rng = torch.Generator(device=gen_dev).manual_seed(int(seed))
    z_hat = torch.zeros(batch_size, CONTEXT_LEN, frozen_s1.embed_dim, device=device)
    cur_in = gen.l0_query.expand(batch_size, -1, -1)
    stage_ids = []
    use_amp = device.type in ("mps", "cuda")

    for li in range(len(gen.levels)):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            hi = gen.forward_single_level_hidden(h_prefix, cur_in, li)
        if gen.level_kinds[li] == "omp":
            sup, alp = gen.heads[li].sample_level(
                hi,
                dicts_norm[li],
                temperature=temperature,
                top_p=top_p,
                generator=g_rng,
                coherence_thresh=coherence_thresh,
                clamp_nonneg=clamp_nonneg,
                tail_temperature=tail_temperature,
            )
            pred_t = (sup, alp)
        else:
            logits = gen.heads[li](hi)
            if device.type == "mps":
                pred_t = sample_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_rng).to(device)
            else:
                pred_t = sample_logits(logits, temperature=temperature, top_p=top_p, generator=g_rng)
        z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred_t)
        if next_in is not None:
            cur_in = next_in
        if return_stages or li == len(gen.levels) - 1:
            dec_logits = frozen_s1.decoder(z_hat)
            use_picker = token_picker is not None and li == len(gen.levels) - 1
            tok_ids = token_picker(dec_logits) if use_picker else dec_logits.argmax(-1).cpu()
            stage_ids.append(tok_ids)
    return stage_ids if return_stages else stage_ids[-1]
