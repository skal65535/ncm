"""Train a 12-layer d=768 depth-compressed K=6 s=4 OMP TinyStories showcase model on GPU/MPS.

Compares directly against Stanford's official 12-level (641-pos) TinyStories NCM:
  - Stage 1: K=6 ([1, 8, 20, 40, 76, 128] = 273 pos; 4 EMA + 2 s=4 signed Cholesky-OMP, coh=0.60)
             d=256, V=2048, 4+4 layers, 8192 BPE vocab (identical BPE to official NCM).
  - Stage 2: 12L d=768 12H block-diagonal unconditional Multi-Atom Next-Concept Transformer
             with shared_coupled multi-atom heads on the 2 fine OMP levels.
             2.0x fewer sequential levels (6 vs 12) and 2.35x fewer concept positions (273 vs 641).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from tokenization.bpe_tokenizer import BPETokenizer
from scripts.train_tinystories_large import (
    CONTEXT_LEN,
    EOS_ID,
    IN_VOCAB_SIZE,
    PAD_ID,
    decode_story_ids,
    story_health_metrics,
)
from scripts.train_xsum_omp_s2 import (
    SharedCoupledMultiAtomHead,
    get_normalized_dicts,
    pick_device,
    sample_logits,
    vq_encode_targets,
    vq_step_z_hat,
    vq_targets_to_ncm_input,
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


def ensure_ts_assets(repo_id: str) -> tuple[str, str]:
    ts_dir = os.path.join(ROOT, "artifacts", "ts_large")
    tok_dir = os.path.join(ROOT, "artifacts", "tinystories")
    os.makedirs(ts_dir, exist_ok=True)
    os.makedirs(tok_dir, exist_ok=True)

    tok_path = os.path.join(ts_dir, "ts_tokens.pt")
    if not os.path.exists(tok_path):
        print(f"[fetch] downloading {repo_id}/ts_omp_showcase/ts_tokens.pt -> {tok_path}", flush=True)
        hf_hub_download(repo_id, "ts_omp_showcase/ts_tokens.pt", local_dir=ts_dir)
        nested = os.path.join(ts_dir, "ts_omp_showcase", "ts_tokens.pt")
        if os.path.exists(nested) and not os.path.exists(tok_path):
            os.replace(nested, tok_path)

    for fn in ("config.yaml", "bpe_vocab_8192.pickle", "bpe_merges_8192.pickle"):
        dst = os.path.join(tok_dir, fn)
        if not os.path.exists(dst):
            print(f"[fetch] downloading hazyresearch/ncm-checkpoints/tinystories/{fn}", flush=True)
            hf_hub_download("hazyresearch/ncm-checkpoints", f"tinystories/{fn}", local_dir=tok_dir)
            nested = os.path.join(tok_dir, "tinystories", fn)
            if os.path.exists(nested) and not os.path.exists(dst):
                os.replace(nested, dst)

    return tok_path, tok_dir


def load_bpe(tok_dir: str):
    cfg = OmegaConf.load(os.path.join(tok_dir, "config.yaml")).tokenizer.pre_tokenizer
    cfg.vocab_file_path = os.path.join(tok_dir, os.path.basename(str(cfg.vocab_file_path)))
    cfg.merges_file_path = os.path.join(tok_dir, os.path.basename(str(cfg.merges_file_path)))
    return BPETokenizer.from_config(cfg)


def maybe_push(files: list[tuple[str, str]], push_repo: str | None, msg: str):
    if not push_repo:
        return
    api = HfApi()
    for local_path, repo_path in files:
        if os.path.exists(local_path):
            print(f"[push] {local_path} -> {push_repo}/{repo_path}", flush=True)
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=push_repo,
                repo_type="model",
                commit_message=msg,
            )


@torch.no_grad()
def eval_stage1(model: VQVAE, val_ids: torch.Tensor, device, n_eval: int = 1024, batch_size: int = 128):
    model.eval()
    sub = val_ids[:n_eval].long()
    nonpad_correct, nonpad_total = 0, 0
    ce_sum, n_batches = 0.0, 0
    rel_mse_list = []
    for start in range(0, sub.shape[0], batch_size):
        x = sub[start : start + batch_size].to(device)
        z = model.encode_z(x)
        targets = vq_encode_targets(model.vq, z)
        z_hat = torch.zeros_like(z)
        for li in range(len(model.vq.levels)):
            z_hat, _ = vq_step_z_hat(model.vq, z_hat, li, targets[li])
        logits = model.decoder(z_hat)
        preds = logits.argmax(-1)
        mask = x != PAD_ID
        nonpad_correct += ((preds == x) & mask).sum().item()
        nonpad_total += mask.sum().item()
        ce_sum += F.cross_entropy(logits.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1)).item()
        rel_mse_list.append(((z_hat - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item())
        n_batches += 1
    model.train()
    return {
        "content_token_acc": round(nonpad_correct / max(nonpad_total, 1), 4),
        "val_ce": round(ce_sum / max(n_batches, 1), 4),
        "rel_mse": round(float(np.mean(rel_mse_list)), 4),
    }


@torch.no_grad()
def preencode_targets(frozen_s1: VQVAE, train_ids: torch.Tensor, device, sparsity: int, chunk_size: int = 512):
    t0 = time.time()
    n = train_ids.shape[0]
    levels = list(frozen_s1.vq.levels)
    kinds = list(frozen_s1.vq.kinds)
    bufs = []
    for lv, kd in zip(levels, kinds):
        if kd == "omp":
            bufs.append((torch.empty((n, lv, sparsity), dtype=torch.int16), torch.empty((n, lv, sparsity), dtype=torch.float16)))
        else:
            bufs.append(torch.empty((n, lv), dtype=torch.int16))
    use_amp = device.type in ("mps", "cuda")
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        x = train_ids[start:end].long().to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = frozen_s1.encode_z(x)
        targets = vq_encode_targets(frozen_s1.vq, z)
        for li, kd in enumerate(kinds):
            if kd == "omp":
                sup, alp = targets[li]
                bufs[li][0][start:end] = sup.to(torch.int16).cpu()
                bufs[li][1][start:end] = alp.to(torch.float16).cpu()
            else:
                bufs[li][start:end] = targets[li].to(torch.int16).cpu()
    print(f"[preencode:ts_omp] encoded {n} stories in {time.time() - t0:.1f}s", flush=True)
    return bufs


def train_stage1(args, train_ids, val_ids, device, out_dir) -> str:
    ckpt_path = os.path.join(out_dir, "stage1_ts_omp_k6_s4.pt")
    if args.stage1_ckpt == "hf":
        if not os.path.exists(ckpt_path):
            print(f"[fetch] downloading {args.data_repo}/ts_omp_showcase/stage1_ts_omp_k6_s4.pt", flush=True)
            hf_hub_download(args.data_repo, "ts_omp_showcase/stage1_ts_omp_k6_s4.pt", local_dir=out_dir)
            nested = os.path.join(out_dir, "ts_omp_showcase", "stage1_ts_omp_k6_s4.pt")
            if os.path.exists(nested) and not os.path.exists(ckpt_path):
                os.replace(nested, ckpt_path)
        return ckpt_path
    if args.stage1_ckpt and os.path.exists(args.stage1_ckpt):
        return args.stage1_ckpt

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model, common, vocab_sizes, vq_cfg = build_ts_omp_stage1(sparsity=4, coherence_thresh=0.60)
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[ts_omp_s1] params={n_params/1e6:.2f}M levels={TS_OMP_LEVELS} steps={args.s1_steps} bs={args.batch_size}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.s1_lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(300, max(20, args.s1_steps // 15))
    use_amp = device.type in ("mps", "cuda")
    n_train = train_ids.shape[0]
    t0 = time.time()
    history = []

    for step in range(1, args.s1_steps + 1):
        lr = args.s1_lr * step / warmup if step <= warmup else args.s1_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / max(args.s1_steps - warmup, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_ids[idx].long().to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, vq_loss, _, _, _ = model(x)
            ce_loss = F.cross_entropy(logits.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1))
            loss = ce_loss + vq_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.s1_steps:
            print(f"[ts_omp_s1] step {step:5d}/{args.s1_steps} loss={loss.item():.4f} ce={ce_loss.item():.4f} vq={vq_loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        if step % max(args.s1_steps // 2, 1) == 0 or step == args.s1_steps:
            ev = eval_stage1(model, val_ids, device, n_eval=min(1024, val_ids.shape[0]))
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(f"  >>> S1 VAL step {step}: content_acc={ev['content_token_acc']*100:.2f}% val_ce={ev['val_ce']:.4f} rel_mse={ev['rel_mse']:.4f}", flush=True)

    torch.save({
        "tag": "ts_omp_k6_s4",
        "common": common,
        "vqvae_vocab_size": vocab_sizes,
        "vq_cfg": vq_cfg,
        "sparsity": 4,
        "coherence_thresh": 0.60,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "final_metrics": history[-1],
        "history": history,
        "steps": args.s1_steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }, ckpt_path)
    maybe_push(
        [(ckpt_path, "ts_omp_showcase/stage1_ts_omp_k6_s4.pt")],
        args.push_repo,
        f"Upload Stage 1 K=6 s=4 OMP TinyStories checkpoint (acc={history[-1]['content_token_acc']*100:.2f}%)",
    )
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def train_stage2(args, train_ids, val_ids, s1_path: str, bpe_tok, device, out_dir):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    frozen_s1, s1_ckpt = load_ts_omp_stage1(s1_path, device)
    levels = list(frozen_s1.vq.levels)
    level_kinds = list(frozen_s1.vq.kinds)
    sparsity = int(s1_ckpt.get("sparsity", 4))
    coh_thresh = float(s1_ckpt.get("coherence_thresh", 0.60))
    dicts_norm = get_normalized_dicts(frozen_s1.vq)
    cached_targets = preencode_targets(frozen_s1, train_ids, device, sparsity, chunk_size=args.preencode_bs)

    gen = MultiAtomTSGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=level_kinds,
        codebook_v=S1_CODEBOOK_V,
        sparsity=sparsity,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"\n[ts_omp_s2] params={n_params/1e6:.2f}M levels={levels} s={sparsity} steps={args.s2_steps} bs={args.batch_size}", flush=True)

    opt = torch.optim.AdamW(gen.parameters(), lr=args.s2_lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(500, max(20, args.s2_steps // 20))
    use_amp = device.type in ("mps", "cuda")
    n_train = train_ids.shape[0]
    t0 = time.time()
    history = []

    def eval_and_save(step_now: int):
        ids_tail = generate_ts_omp_batch(
            gen, frozen_s1, dicts_norm, batch_size=16, device=device,
            temperature=0.85, top_p=0.9, tail_temperature=0.0,
            coherence_thresh=coh_thresh, clamp_nonneg=True, seed=42,
        )
        texts = [decode_story_ids(bpe_tok, ids_tail[i]) for i in range(ids_tail.shape[0])]
        health = story_health_metrics(texts, ids_tail)
        health["step"] = step_now
        health["elapsed_s"] = round(time.time() - t0, 1)
        health["samples"] = texts[:4]
        history.append(health)
        print(
            f"  >>> S2 step {step_now}: rep={health['word_repeat_rate']*100:.1f}% "
            f"H={health['mean_entropy_H']:.2f} avg_words={health['avg_words']:.1f}",
            flush=True,
        )
        for si, st in enumerate(texts[:2]):
            print(f"      STORY #{si}: {st[:240]}", flush=True)

        ckpt_path = os.path.join(out_dir, "stage2_ts_omp_k6_s4.pt")
        res_path = os.path.join(out_dir, "stage2_ts_omp_k6_s4_results.json")
        torch.save({
            "tag": "ts_omp_k6_s4_12l",
            "stage1_ckpt": "artifacts/ts_omp_showcase/stage1_ts_omp_k6_s4.pt",
            "vqvae_embed_dim": frozen_s1.embed_dim,
            "levels": levels,
            "level_kinds": level_kinds,
            "codebook_v": S1_CODEBOOK_V,
            "sparsity": sparsity,
            "coherence_thresh": coh_thresh,
            "clamp_nonneg": True,
            "n_embd": args.n_embd,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "dropout": args.dropout,
            "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
            "final_health": health,
            "steps": step_now,
            "batch_size": args.batch_size,
            "seed": args.seed,
        }, ckpt_path)
        with open(res_path, "w") as f:
            json.dump({"variant": "ts_omp_k6_s4_12l", "n_params_M": round(n_params / 1e6, 2), "history": history}, f, indent=2)
        maybe_push(
            [
                (ckpt_path, "ts_omp_showcase/stage2_ts_omp_k6_s4.pt"),
                (res_path, "ts_omp_showcase/stage2_ts_omp_k6_s4_results.json"),
            ],
            args.push_repo,
            f"Update 12L K=6 s=4 OMP TinyStories checkpoint (step {step_now})",
        )
        gen.train()

    prefix_id = torch.full((args.batch_size, 1), PAD_ID, dtype=torch.long, device=device)
    with torch.no_grad():
        prefix_emb_fixed = frozen_s1.encoder.wte(prefix_id)

    gen.train()
    for step in range(1, args.s2_steps + 1):
        lr = args.s2_lr * step / warmup if step <= warmup else args.s2_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / max(args.s2_steps - warmup, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        targets = []
        for li, kd in enumerate(level_kinds):
            if kd == "omp":
                sup_b, alp_b = cached_targets[li]
                targets.append((
                    sup_b[batch_idx].long().to(device, non_blocking=True),
                    alp_b[batch_idx].float().to(device, non_blocking=True),
                ))
            else:
                targets.append(cached_targets[li][batch_idx].long().to(device, non_blocking=True))

        with torch.no_grad():
            ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)

        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(prefix_emb_fixed, x_target, targets, dicts_norm, coherence_thresh=coh_thresh)
            ce_loss = 0.0
            alpha_loss = 0.0
            for li in range(len(levels)):
                if level_kinds[li] == "omp":
                    logits_list, alpha_pred = outputs[li]
                    tgt_sup, tgt_alp = targets[li]
                    lv_ce = 0.0
                    for k, lk in enumerate(logits_list):
                        lv_ce = lv_ce + F.cross_entropy(lk.reshape(-1, S1_CODEBOOK_V), tgt_sup[..., k].reshape(-1))
                    ce_loss = ce_loss + lv_ce / float(len(logits_list))
                    alpha_loss = alpha_loss + F.mse_loss(alpha_pred.float(), tgt_alp.float())
                else:
                    logits = outputs[li]
                    ce_loss = ce_loss + F.cross_entropy(logits.reshape(-1, S1_CODEBOOK_V), targets[li].reshape(-1))
            loss = ce_loss + alpha_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.s2_steps:
            a_val = alpha_loss.item() if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss)
            print(f"[ts_omp_s2] step {step:5d}/{args.s2_steps} loss={loss.item():.4f} ce={ce_loss.item():.4f} alpha={a_val:.4f} lr={lr:.2e} ({time.time()-t0:.1f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.s2_steps:
            eval_and_save(step)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s1-steps", type=int, default=5000)
    p.add_argument("--s2-steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--s1-lr", type=float, default=4e-4)
    p.add_argument("--s2-lr", type=float, default=4.5e-4)
    p.add_argument("--n-layer", type=int, default=12)
    p.add_argument("--n-embd", type=int, default=768)
    p.add_argument("--n-head", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--preencode-bs", type=int, default=512)
    p.add_argument("--max-train", type=int, default=0)
    p.add_argument("--stage1-ckpt", default=None)
    p.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p.add_argument("--push-repo", default=None)
    args = p.parse_args()

    device = pick_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok_path, tok_dir = ensure_ts_assets(args.data_repo)
    data = torch.load(tok_path, map_location="cpu", weights_only=True)
    train_ids = data["train_ids"][:args.max_train] if args.max_train else data["train_ids"]
    val_ids = data["val_ids"]
    bpe_tok = load_bpe(tok_dir)

    out_dir = os.path.join(ROOT, "artifacts", "ts_omp_showcase")
    os.makedirs(out_dir, exist_ok=True)

    s1_path = train_stage1(args, train_ids, val_ids, device, out_dir)
    train_stage2(args, train_ids, val_ids, s1_path, bpe_tok, device, out_dir)
    print("[ts_omp_showcase] ALL DONE.", flush=True)


if __name__ == "__main__":
    main()
