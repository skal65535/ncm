"""Large-scale TinyStories Stage 1 & Stage 2 experiment on Apple Silicon MPS.

Scales up the RESULT2.md TinyStories comparison (baseline EMA vs. hybrid_signed
EMA 0-7 + signed=True OMP 8-11) by ~15-20x in parameters and ~100x in training data:
  - Dataset  : HuggingFace roneneldan/TinyStories (200k train + 21,990 val stories)
  - Tokenizer: Official NCM 8192-vocab BPE (artifacts/tinystories/)
  - Levels   : [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128] (K=12, sum=641)
  - Stage 1  : d=256, V_cb=2048, n_layers=4, dec_layers=4 (~22M params vs 1.5M toy)
  - Stage 2  : 6L / 384d / 6H block-diagonal Next-Concept Transformer (~20M params vs 1.5M toy)
  - Eval     : Teacher-forced code acc & rel-MSE + free-running GPT-2 (124M) & GPT-2-Medium (355M)
               Gen. PPL on N=256 samples, unigram entropy H, word/char repeat rates, and flip-rate.

Subcommands:
  prepare : Tokenize TinyStories parquets in parallel and save artifacts/ts_large/ts_tokens.pt.
  stage1  : Train Stage 1 VQ-VAE (baseline or hybrid_signed) on MPS.
  stage2  : Train Stage 2 unconditional Next-Concept Generator on MPS and evaluate Gen. PPL.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from tokenization.bpe_tokenizer import BPETokenizer

OUT_DIR = os.path.join(ROOT, "artifacts", "ts_large")
DATA_DIR = os.path.join(ROOT, "data", "tinystories", "hf", "data")
TOK_DIR = os.path.join(ROOT, "artifacts", "tinystories")

IN_VOCAB_SIZE = 8192
EOS_ID = 0
PAD_ID = 1
CONTEXT_LEN = 128
LEVELS = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]  # K=12, sum=641

# Stage 1 ("Large" Mac MPS config)
S1_EMBED_DIM = 256
S1_CODEBOOK_V = 2048
S1_OMP_CODEBOOK_V = 512  # smaller per-level dict for "omp"-kind levels in hybrid_signed_omp512
S1_N_LAYERS = 4
S1_DEC_LAYERS = 4

# Stage 2 ("Large" Mac MPS config)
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


_WORKER_TOK = None


def _init_tok_worker():
    global _WORKER_TOK
    _WORKER_TOK = load_bpe_tokenizer()


def _encode_chunk_worker(texts):
    arr = np.full((len(texts), CONTEXT_LEN), PAD_ID, dtype=np.int16)
    tok = _WORKER_TOK
    for i, t in enumerate(texts):
        ids = tok.encode(t.strip())[: CONTEXT_LEN - 1]
        seq = ids + [EOS_ID]
        arr[i, : len(seq)] = seq
    return arr


def encode_texts_parallel(texts, chunk_size=2000, n_workers=None):
    if n_workers is None:
        n_workers = max(1, min(os.cpu_count() or 4, 12))
    chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
    if n_workers == 1 or len(chunks) <= 1:
        _init_tok_worker()
        parts = [_encode_chunk_worker(c) for c in chunks]
    else:
        with mp.Pool(processes=n_workers, initializer=_init_tok_worker) as pool:
            parts = pool.map(_encode_chunk_worker, chunks)
    return torch.from_numpy(np.concatenate(parts, axis=0))


def cmd_prepare(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    train_pq = os.path.join(DATA_DIR, "train-00000-of-00004-2d5a1467fff1081b.parquet")
    val_pq = os.path.join(DATA_DIR, "validation-00000-of-00001-869c898b519ad725.parquet")
    print(f"[prepare] Reading {train_pq} and {val_pq}...", flush=True)
    tr_texts = pq.read_table(train_pq, columns=["text"])["text"].to_pylist()
    va_texts = pq.read_table(val_pq, columns=["text"])["text"].to_pylist()

    if args.max_train > 0 and len(tr_texts) > args.max_train:
        rng = random.Random(0)
        idx = list(range(len(tr_texts)))
        rng.shuffle(idx)
        tr_texts = [tr_texts[i] for i in idx[: args.max_train]]

    print(
        f"[prepare] Tokenizing train={len(tr_texts)}, val={len(va_texts)} "
        f"with 8192-BPE ({time.time() - t0:.1f}s)...",
        flush=True,
    )
    t1 = time.time()
    train_ids = encode_texts_parallel(tr_texts)
    val_ids = encode_texts_parallel(va_texts)
    print(f"[prepare] Tokenized in {time.time() - t1:.1f}s: train={tuple(train_ids.shape)}, val={tuple(val_ids.shape)}", flush=True)

    tok_path = os.path.join(OUT_DIR, "ts_tokens.pt")
    torch.save({"train_ids": train_ids, "val_ids": val_ids}, tok_path)
    print(f"[prepare] Saved {tok_path} ({os.path.getsize(tok_path)/1e6:.1f} MB)", flush=True)

    presets = [
        {"idx": i, "title": f"TinyStories Val #{i}", "text": va_texts[i].strip().replace("\n", " ")[:600]}
        for i in range(min(24, len(va_texts)))
    ]
    with open(os.path.join(OUT_DIR, "val_presets_24.json"), "w") as f:
        json.dump(presets, f, indent=2)
    print(f"[prepare] Saved val_presets_24.json", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: Large TinyStories VQ-VAE (baseline 12 EMA vs hybrid_signed 8+4)
# ---------------------------------------------------------------------------

def build_stage1_vqvae(variant: str):
    if variant == "baseline":
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.0,
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant == "hybrid_signed":
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": ["ema"] * 8 + ["omp"] * 4,
            "sparsity": 1,
            "signed": True,
            "clean_ste": True,
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.0,
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
    elif variant in ("hybrid_signed_omp512", "hybrid_signed_omp1024"):
        # Same as hybrid_signed, but the 4 "omp" levels get a smaller per-level dictionary
        # (512 or 1024 instead of 2048) to test whether the TS-L EMA/OMP flip-rate cliff
        # (RESULT2.md SS21.3) is an argmax-over-V order-statistics effect: with sparsity=1,
        # signed correlation selection is argmax over V candidate atoms, and the top-1/top-2
        # margin among V noisy correlation values shrinks as V grows, making the OMP levels
        # disproportionately more flip-sensitive to small input perturbations at V=2048 than
        # at the V=512 regime where the signed+hybrid fix was found to close 98.8% of the gap.
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": ["ema"] * 8 + ["omp"] * 4,
            "sparsity": 1,
            "signed": True,
            "clean_ste": True,
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.0,
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": list(LEVELS)},
        }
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
    if variant == "hybrid_signed_omp512":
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


def load_stage1_checkpoint(ckpt_path: str, device):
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


@torch.no_grad()
def evaluate_stage1(model, val_ids, device, n_eval=1024, batch_size=64, compute_flip=False):
    model.eval()
    for i in range(len(model.vq.levels)):
        getattr(model.vq, f"codebook_hit_{i}").zero_()

    sub = val_ids[:n_eval].long()
    all_correct, all_total = 0, 0
    nonpad_correct, nonpad_total = 0, 0
    ce_sum, n_batches = 0.0, 0
    rel_mse_list = []
    per_level_nonpad_correct = [0] * len(LEVELS)
    kinds = vq_level_kinds(model.vq)

    for start in range(0, sub.shape[0], batch_size):
        x = sub[start : start + batch_size].to(device)
        z = model.encode_z(x)
        targets = vq_encode_targets(model.vq, z)
        z_hat = torch.zeros_like(z)
        mask = x != PAD_ID
        for li in range(len(LEVELS)):
            z_hat, _ = vq_step_z_hat(model.vq, z_hat, li, targets[li])
            if kinds[li] == "ema":
                getattr(model.vq, f"codebook_hit_{li}")[targets[li].reshape(-1)] = 1
            else:
                getattr(model.vq, f"codebook_hit_{li}")[targets[li][0].reshape(-1)] = 1
            logits_li = model.decoder(z_hat)
            preds_li = logits_li.argmax(-1)
            per_level_nonpad_correct[li] += ((preds_li == x) & mask).sum().item()

        logits = logits_li
        preds = logits.argmax(-1)
        all_correct += (preds == x).sum().item()
        all_total += x.numel()
        nonpad_correct += ((preds == x) & mask).sum().item()
        nonpad_total += mask.sum().item()
        ce_sum += F.cross_entropy(logits.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1)).item()
        rel_mse = ((z_hat - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item()
        rel_mse_list.append(rel_mse)
        n_batches += 1

    per_level_util, global_util = model.vq._codebook_utilization()
    out = {
        "all_token_acc": all_correct / max(all_total, 1),
        "content_token_acc": nonpad_correct / max(nonpad_total, 1),
        "val_ce": ce_sum / max(n_batches, 1),
        "rel_mse": float(np.mean(rel_mse_list)),
        "global_codebook_util": global_util,
        "per_level_util": [round(u, 4) for u in per_level_util],
        "per_level_content_acc": [round(c / max(nonpad_total, 1), 4) for c in per_level_nonpad_correct],
    }

    if compute_flip:
        # Cascaded eps=0.05 perturbation flip-rate per level (matches RESULT2.md SS9/SS18.1)
        g = torch.Generator(device="cpu").manual_seed(123)
        sub_f = val_ids[:256].long().to(device)
        z_f = model.encode_z(sub_f)
        z_std = z_f.std().item()
        noise = torch.randn(z_f.shape, generator=g).to(device) * (0.05 * z_std)
        clean_t = vq_encode_targets(model.vq, z_f)
        noisy_t = vq_encode_targets(model.vq, z_f + noise)
        flip_rates = []
        for li in range(len(LEVELS)):
            c_id = clean_t[li] if kinds[li] == "ema" else clean_t[li][0].squeeze(-1)
            n_id = noisy_t[li] if kinds[li] == "ema" else noisy_t[li][0].squeeze(-1)
            flip_rates.append(round((c_id != n_id).float().mean().item(), 4))
        out["cascaded_flip_rate_eps005"] = flip_rates
        out["mean_flip_rate_eps005"] = round(float(np.mean(flip_rates)), 4)

    model.train()
    return out


def cmd_stage1(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"[ts-stage1] variant={args.variant} steps={args.steps} bs={args.batch_size} lr={args.lr} device={device}", flush=True)
    data = torch.load(os.path.join(OUT_DIR, "ts_tokens.pt"), map_location="cpu", weights_only=True)
    train_ids, val_ids = data["train_ids"], data["val_ids"]
    n_train = train_ids.shape[0]
    print(f"[ts-stage1] train={tuple(train_ids.shape)}, val={tuple(val_ids.shape)}", flush=True)

    model, common, vocab_sizes, vq_cfg = build_stage1_vqvae(args.variant)
    model.to(device).train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(300, max(50, args.steps // 15))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("mps", "cuda")
    t0 = time.time()
    history = []

    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_ids[idx].long().to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, vq_loss, _, _, _ = model(x)
            ce_loss = F.cross_entropy(logits.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1))
            loss = ce_loss + vq_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"[ts-stage1:{args.variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} vq={vq_loss.item():.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_stage1(
                model, val_ids, device, n_eval=1024, batch_size=64, compute_flip=(step == args.steps)
            )
            metrics["step"] = step
            metrics["elapsed_s"] = round(time.time() - t0, 1)
            history.append(metrics)
            print(
                f"  >>> VAL step {step}: content_acc={metrics['content_token_acc']*100:.2f}% "
                f"all_acc={metrics['all_token_acc']*100:.2f}% rel_mse={metrics['rel_mse']:.4f} "
                f"util={metrics['global_codebook_util']*100:.1f}%",
                flush=True,
            )

    ckpt_path = os.path.join(OUT_DIR, f"stage1_{args.variant}.pt")
    torch.save({
        "variant": args.variant,
        "common": common,
        "vqvae_vocab_size": vocab_sizes,
        "vq_cfg": vq_cfg,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "final_metrics": history[-1],
        "history": history,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
    }, ckpt_path)
    metrics_path = os.path.join(OUT_DIR, f"stage1_{args.variant}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({"variant": args.variant, "final": history[-1], "history": history}, f, indent=2)
    print(f"[ts-stage1:{args.variant}] Saved {ckpt_path} and {metrics_path}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Large TinyStories Next-Concept Generator & GPT-2 Gen. PPL Eval
# ---------------------------------------------------------------------------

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


@torch.no_grad()
def compute_gpt2_gen_ppl(texts, ref_model_name, device):
    ref_tok = GPT2TokenizerFast.from_pretrained(ref_model_name, local_files_only=True)
    ref_lm = GPT2LMHeadModel.from_pretrained(ref_model_name, local_files_only=True).to(device).eval()
    total_nll, total_toks = 0.0, 0
    for s in texts:
        if not s.strip():
            continue
        enc = ref_tok.encode(s, add_special_tokens=False)
        if len(enc) < 2:
            continue
        inp = torch.tensor([enc[:256]], dtype=torch.long, device=device)
        out = ref_lm(inp, labels=inp)
        n_pred = inp.shape[1] - 1
        total_nll += out.loss.item() * n_pred
        total_toks += n_pred
    del ref_lm
    if device.type == "mps":
        torch.mps.empty_cache()
    return round(math.exp(min(total_nll / max(total_toks, 1), 20.0)), 2)


@torch.no_grad()
def evaluate_stage2(gen, frozen_s1, bpe_tok, val_ids, device, n_samples=256, temperature=1.0, top_p=1.0, eval_medium=False):
    gen.eval()
    # 1. Teacher-forced code acc & rel_mse on val_ids[:512]
    tf_correct, tf_total = 0, 0
    per_lv_c = [0] * len(LEVELS)
    per_lv_t = [0] * len(LEVELS)
    tf_rel_mse = []
    for start in range(0, min(512, val_ids.shape[0]), 32):
        x = val_ids[start : start + 32].long().to(device)
        B = x.shape[0]
        z = frozen_s1.encode_z(x)
        targets = vq_encode_targets(frozen_s1.vq, z)
        ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
        x_target = torch.cat([gen.l0_query.expand(B, -1, -1), ncm_in], dim=1)
        prefix_emb = frozen_s1.encoder.wte(torch.full((B, 1), PAD_ID, dtype=torch.long, device=device))
        outputs = gen(prefix_emb, x_target)

        z_hat_p = torch.zeros_like(z)
        for li in range(len(LEVELS)):
            if gen.level_kinds[li] == "omp":
                logits, alpha_pred = outputs[li]
                tgt_sup, _ = targets[li]
                pred_idx = logits.argmax(-1)
                c = (pred_idx == tgt_sup.squeeze(-1)).sum().item()
                n = pred_idx.numel()
                z_hat_p, _ = vq_step_z_hat(
                    frozen_s1.vq, z_hat_p, li, (pred_idx.unsqueeze(-1), alpha_pred.clamp_min(0.0))
                )
            else:
                logits = outputs[li]
                tgt_idx = targets[li]
                pred_idx = logits.argmax(-1)
                c = (pred_idx == tgt_idx).sum().item()
                n = pred_idx.numel()
                z_hat_p, _ = vq_step_z_hat(frozen_s1.vq, z_hat_p, li, pred_idx)
            per_lv_c[li] += c
            per_lv_t[li] += n
            tf_correct += c
            tf_total += n
        tf_rel_mse.append(((z_hat_p - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item())

    # 2. Free-running generation + Gen. PPL
    all_rows, texts = [], []
    for start in range(0, n_samples, 32):
        bs = min(32, n_samples - start)
        rows = generate_stories_batch(
            gen, frozen_s1, bs, device, temperature=temperature, top_p=top_p, seed=42 + start
        )
        for row in rows:
            all_rows.append(row)
            texts.append(decode_story_ids(bpe_tok, row))

    health = story_health_metrics(texts, all_rows)
    ppl_124m = compute_gpt2_gen_ppl(texts, "gpt2", device)
    res = {
        "teacher_forced_code_acc": round(tf_correct / max(tf_total, 1), 4),
        "teacher_forced_per_level_acc": [round(c / max(t, 1), 4) for c, t in zip(per_lv_c, per_lv_t)],
        "teacher_forced_rel_mse": round(float(np.mean(tf_rel_mse)), 4),
        "gen_ppl_gpt2": ppl_124m,
        "temperature": temperature,
        "top_p": top_p,
        "n_samples": n_samples,
        **health,
        "samples": texts[:12],
    }
    if eval_medium:
        res["gen_ppl_gpt2_medium"] = compute_gpt2_gen_ppl(texts, "gpt2-medium", device)
    gen.train()
    return res


def cmd_stage2(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"[ts-stage2] variant={args.variant} steps={args.steps} bs={args.batch_size} lr={args.lr} device={device}", flush=True)
    bpe_tok = load_bpe_tokenizer()
    data = torch.load(os.path.join(OUT_DIR, "ts_tokens.pt"), map_location="cpu", weights_only=True)
    train_ids, val_ids = data["train_ids"], data["val_ids"]

    s1_path = os.path.join(OUT_DIR, f"stage1_{args.variant}.pt")
    frozen_s1, s1_ckpt = load_stage1_checkpoint(s1_path, device)
    level_kinds = vq_level_kinds(frozen_s1.vq)
    codebook_vs = list(s1_ckpt["vqvae_vocab_size"])
    print(f"[ts-stage2] Loaded frozen Stage 1 {s1_path}, kinds={level_kinds}, codebook_vs={codebook_vs}", flush=True)

    gen = LargeTSNextConceptGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=LEVELS,
        level_kinds=level_kinds,
        codebook_v=codebook_vs,
    ).to(device)
    print(f"[ts-stage2] Trainable params: {sum(p.numel() for p in gen.parameters())/1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(250, max(50, args.steps // 15))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("mps", "cuda")
    n_train = train_ids.shape[0]
    t0 = time.time()
    history = []

    gen.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_ids[batch_idx].long().to(device)

        with torch.no_grad():
            z = frozen_s1.encode_z(x)
            targets = vq_encode_targets(frozen_s1.vq, z)
            ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
            prefix_emb = frozen_s1.encoder.wte(torch.full((args.batch_size, 1), PAD_ID, dtype=torch.long, device=device))

        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(prefix_emb, x_target)
            ce_loss, alpha_loss = 0.0, 0.0
            for li in range(len(LEVELS)):
                if level_kinds[li] == "omp":
                    logits, alpha_pred = outputs[li]
                    tgt_sup, tgt_alp = targets[li]
                    ce_loss = ce_loss + F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_sup.reshape(-1))
                    alpha_loss = alpha_loss + F.mse_loss(alpha_pred.float(), tgt_alp.float())
                else:
                    logits = outputs[li]
                    tgt_idx = targets[li]
                    ce_loss = ce_loss + F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_idx.reshape(-1))
            loss = ce_loss + alpha_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            a_val = alpha_loss.item() if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss)
            print(
                f"[ts-stage2:{args.variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} alpha={a_val:.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            is_final = step == args.steps
            ev = evaluate_stage2(
                gen, frozen_s1, bpe_tok, val_ids, device,
                n_samples=256 if is_final else 64,
                temperature=1.0, top_p=1.0, eval_medium=is_final,
            )
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            med_s = f" PPL_med={ev['gen_ppl_gpt2_medium']:.1f}" if "gen_ppl_gpt2_medium" in ev else ""
            print(
                f"  >>> EVAL step {step} (T=1.0, N={ev['n_samples']}): "
                f"GenPPL={ev['gen_ppl_gpt2']:.1f}{med_s} TF_acc={ev['teacher_forced_code_acc']*100:.2f}% "
                f"TF_mse={ev['teacher_forced_rel_mse']:.4f} H={ev['mean_entropy_H']:.3f} "
                f"w_rep={ev['word_repeat_rate']*100:.1f}% c_rep={ev['char_repeat_rate']*100:.1f}%",
                flush=True,
            )

    # Also evaluate nucleus sampling (T=0.85, top_p=0.9) at end on N=256
    ev_nuc = evaluate_stage2(
        gen, frozen_s1, bpe_tok, val_ids, device,
        n_samples=256, temperature=0.85, top_p=0.9, eval_medium=True,
    )
    print(
        f"  >>> FINAL (T=0.85, top_p=0.9, N=256): "
        f"GenPPL={ev_nuc['gen_ppl_gpt2']:.1f} PPL_med={ev_nuc['gen_ppl_gpt2_medium']:.1f} "
        f"H={ev_nuc['mean_entropy_H']:.3f} w_rep={ev_nuc['word_repeat_rate']*100:.1f}%",
        flush=True,
    )

    ckpt_path = os.path.join(OUT_DIR, f"stage2_{args.variant}.pt")
    torch.save({
        "variant": args.variant,
        "stage1_ckpt": s1_path,
        "levels": list(LEVELS),
        "level_kinds": level_kinds,
        "codebook_v": codebook_vs,
        "n_embd": S2_N_EMBD,
        "n_layer": S2_N_LAYER,
        "n_head": S2_N_HEAD,
        "dropout": S2_DROPOUT,
        "vqvae_embed_dim": frozen_s1.embed_dim,
        "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
        "final_t1": history[-1],
        "final_nucleus": ev_nuc,
        "history": history,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
    }, ckpt_path)

    res_path = os.path.join(OUT_DIR, f"stage2_{args.variant}_results.json")
    with open(res_path, "w") as f:
        json.dump({
            "variant": args.variant,
            "final_t1": history[-1],
            "final_nucleus": ev_nuc,
            "history": history,
        }, f, indent=2)
    print(f"[ts-stage2:{args.variant}] Saved {ckpt_path} and {res_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare")
    pp.add_argument("--max-train", type=int, default=200000)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=["baseline", "hybrid_signed", "hybrid_signed_omp512", "hybrid_signed_omp1024"], required=True)
    p1.add_argument("--steps", type=int, default=5000)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--lr", type=float, default=5e-4)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--log-every", type=int, default=250)
    p1.add_argument("--eval-every", type=int, default=1000)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=["baseline", "hybrid_signed", "hybrid_signed_omp512", "hybrid_signed_omp1024"], required=True)
    p2.add_argument("--steps", type=int, default=5000)
    p2.add_argument("--batch-size", type=int, default=32)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--seed", type=int, default=0)
    p2.add_argument("--log-every", type=int, default=200)
    p2.add_argument("--eval-every", type=int, default=1000)

    args = p.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "stage1":
        cmd_stage1(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)


if __name__ == "__main__":
    main()
