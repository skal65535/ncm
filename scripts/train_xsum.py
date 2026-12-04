"""Large-scale XSum (BBC News summarization) Stage 1 & Stage 2 experiment on Apple Silicon MPS.

Compares:
  - baseline      : MultiscaleResidualVectorQuantizer (all 9 levels EMA)
  - hybrid_signed : HybridMultiscaleQuantizer (6 coarse EMA + 3 fine signed=True OMP, s=1)

Official XSum NCM multiscale schedule:
  context_length = 48, levels = [4, 6, 10, 14, 20, 26, 32, 40, 48] (K=9, total=200 concepts)
  pre-tokenizer  = HuggingFace gpt2 (V_in=50304, eos=50256, pad=50257)
  article prefix = 256 tokens encoded by frozen pretrained GPT-2 (124M, d=768 -> projected to 384)

Subcommands:
  prepare : Tokenize XSum train/val/test parquets and cache GPT-2 PCA-256 embedding init.
  stage1  : Train Stage 1 VQ-VAE tokenizer (d=256, V_cb=2048, dec_layers=2) on MPS.
  stage2  : Train Stage 2 conditional Next-Concept summarizer (6L/384d/6H) on MPS & eval ROUGE.
  eval    : Re-evaluate saved Stage 2 checkpoints on held-out XSum test articles (ROUGE-1/2/L).
"""
import argparse
import json
import math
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
from rouge_score import rouge_scorer
from transformers import GPT2Model, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE

OUT_DIR = os.path.join(ROOT, "artifacts", "xsum_exp")
DATA_DIR = os.path.join(ROOT, "data", "xsum", "hf", "data")

IN_VOCAB_SIZE = 50304
EOS_ID = 50256
PAD_ID = 50257
SUMMARY_LEN = 48
PREFIX_LEN = 256
LEVELS = [4, 6, 10, 14, 20, 26, 32, 40, 48]  # K=9, sum=200

# Stage 1 ("Large" Mac MPS config)
S1_EMBED_DIM = 256
S1_CODEBOOK_V = 2048
S1_N_HEADS = 4
S1_DEC_LAYERS = 2

# Stage 2 ("Large" Mac MPS config)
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


def encode_split(tok, docs, sums, prefix_len=PREFIX_LEN, sum_len=SUMMARY_LEN, chunk=4096):
    n = len(docs)
    doc_arr = np.full((n, prefix_len), PAD_ID, dtype=np.int32)
    sum_arr = np.full((n, sum_len), PAD_ID, dtype=np.int32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        d_enc = tok(docs[start:end], add_special_tokens=False, truncation=True, max_length=prefix_len)["input_ids"]
        s_enc = tok(sums[start:end], add_special_tokens=False, truncation=True, max_length=sum_len - 1)["input_ids"]
        for i, ids in enumerate(d_enc):
            if ids:
                doc_arr[start + i, :len(ids)] = ids
        for i, ids in enumerate(s_enc):
            seq = ids + [EOS_ID]
            sum_arr[start + i, :len(seq)] = seq
    return torch.from_numpy(doc_arr), torch.from_numpy(sum_arr)


def cmd_prepare(_args):
    os.makedirs(OUT_DIR, exist_ok=True)
    tok = get_tokenizer()
    t0 = time.time()
    print("[prepare] Reading XSum parquet splits...", flush=True)
    tr = pq.read_table(os.path.join(DATA_DIR, "train-00000-of-00001.parquet"))
    va = pq.read_table(os.path.join(DATA_DIR, "validation-00000-of-00001.parquet"))
    te = pq.read_table(os.path.join(DATA_DIR, "test-00000-of-00001.parquet"))

    tr_docs, tr_sums = tr["document"].to_pylist(), tr["summary"].to_pylist()
    va_docs, va_sums = va["document"].to_pylist(), va["summary"].to_pylist()
    te_docs, te_sums = te["document"].to_pylist(), te["summary"].to_pylist()
    print(f"[prepare] Loaded train={len(tr_docs)}, val={len(va_docs)}, test={len(te_docs)} ({time.time()-t0:.1f}s)", flush=True)

    t1 = time.time()
    train_doc_ids, train_sum_ids = encode_split(tok, tr_docs, tr_sums)
    val_doc_ids, val_sum_ids = encode_split(tok, va_docs, va_sums)
    test_doc_ids, test_sum_ids = encode_split(tok, te_docs, te_sums)
    print(f"[prepare] Tokenized all splits in {time.time()-t1:.1f}s", flush=True)

    tok_path = os.path.join(OUT_DIR, "xsum_tokens.pt")
    torch.save({
        "train_docs": train_doc_ids,
        "train_sums": train_sum_ids,
        "val_docs": val_doc_ids,
        "val_sums": val_sum_ids,
        "test_docs": test_doc_ids,
        "test_sums": test_sum_ids,
    }, tok_path)
    print(f"[prepare] Saved {tok_path} ({os.path.getsize(tok_path)/1e6:.1f} MB)", flush=True)

    # Save 500 held-out test articles & reference summaries for ROUGE eval and live demo
    test_meta = [
        {"id": str(te["id"][i].as_py()), "document": te_docs[i], "summary": te_sums[i]}
        for i in range(500)
    ]
    meta_path = os.path.join(OUT_DIR, "test_samples_500.json")
    with open(meta_path, "w") as f:
        json.dump(test_meta, f)
    print(f"[prepare] Saved {meta_path}", flush=True)

    # Precompute deterministic top-256 PCA projection of pretrained GPT-2 wte (50304 x 256)
    pca_path = os.path.join(OUT_DIR, "gpt2_wte_pca256.pt")
    print("[prepare] Computing top-256 SVD projection of pretrained GPT-2 wte...", flush=True)
    gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True)
    wte = gpt2.wte.weight.detach().float()  # (50257, 768)
    mean = wte.mean(dim=0, keepdim=True)
    centered = wte - mean
    # SVD on (50257, 768) -> fast (~0.4s)
    _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
    proj = centered @ Vh[:S1_EMBED_DIM].T  # (50257, 256)
    # Normalize std cleanly to 1/sqrt(d) = 0.0625
    proj = proj / proj.std().clamp_min(1e-6) * (1.0 / math.sqrt(S1_EMBED_DIM))
    full_w = torch.zeros(IN_VOCAB_SIZE, S1_EMBED_DIM, dtype=torch.float32)
    full_w[:wte.shape[0]] = proj
    torch.manual_seed(0)
    full_w[wte.shape[0]:].normal_(0.0, 1.0 / math.sqrt(S1_EMBED_DIM))
    torch.save(full_w, pca_path)
    print(f"[prepare] Saved {pca_path} shape={tuple(full_w.shape)}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: VQ-VAE Tokenizer (baseline EMA vs hybrid_signed 6 EMA + 3 OMP)
# ---------------------------------------------------------------------------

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


@torch.no_grad()
def evaluate_stage1(model, val_sums, device, n_eval=1024, batch_size=64, compute_flip=False):
    model.eval()
    # Reset codebook hit buffers to measure held-out validation utilization cleanly
    for i in range(len(model.vq.levels)):
        getattr(model.vq, f"codebook_hit_{i}").zero_()

    sub = val_sums[:n_eval].long()
    all_correct, all_total = 0, 0
    nonpad_correct, nonpad_total = 0, 0
    ce_sum, n_batches = 0.0, 0
    rel_mse_list = []
    per_level_nonpad_correct = [0] * len(LEVELS)

    for start in range(0, sub.shape[0], batch_size):
        x = sub[start:start + batch_size].to(device)
        z = model.encode_z(x)
        targets = vq_encode_targets(model.vq, z)

        # Progressive per-level reconstruction & final z_hat
        z_hat = torch.zeros_like(z)
        for li in range(len(LEVELS)):
            z_hat, _ = vq_step_z_hat(model.vq, z_hat, li, targets[li])
            # Track codebook hits
            if vq_level_kinds(model.vq)[li] == "ema":
                getattr(model.vq, f"codebook_hit_{li}")[targets[li].reshape(-1)] = 1
            else:
                getattr(model.vq, f"codebook_hit_{li}")[targets[li][0].reshape(-1)] = 1
            logits_li = model.decoder(z_hat)
            preds_li = logits_li.argmax(-1)
            mask = (x != PAD_ID)
            per_level_nonpad_correct[li] += ((preds_li == x) & mask).sum().item()

        logits = logits_li
        preds = logits.argmax(-1)
        mask = (x != PAD_ID)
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
        # Single-code perturbation flip-rate per level (on 256 samples)
        g = torch.Generator(device="cpu").manual_seed(123)
        sub_f = val_sums[:256].long().to(device)
        z_f = model.encode_z(sub_f)
        targets_f = vq_encode_targets(model.vq, z_f)
        z_hat_base = torch.zeros_like(z_f)
        for li in range(len(LEVELS)):
            z_hat_base, _ = vq_step_z_hat(model.vq, z_hat_base, li, targets_f[li])
        base_preds = model.decoder(z_hat_base).argmax(-1)
        nonpad_mask = (sub_f != PAD_ID)
        flip_rates = []
        kinds = vq_level_kinds(model.vq)
        for target_li in range(len(LEVELS)):
            # Perturb 1 random position at level target_li to a random wrong atom
            B = sub_f.shape[0]
            lv = LEVELS[target_li]
            pos_idx = torch.randint(0, lv, (B,), generator=g).to(device)
            rand_code = torch.randint(0, model.vq.vqvae_vocab_sizes[target_li], (B,), generator=g).to(device)
            z_hat_p = torch.zeros_like(z_f)
            for li in range(len(LEVELS)):
                t_li = targets_f[li]
                if li == target_li:
                    if kinds[li] == "ema":
                        t_li = t_li.clone()
                        t_li[torch.arange(B, device=device), pos_idx] = rand_code
                    else:
                        sup, alp = t_li[0].clone(), t_li[1].clone()
                        sup[torch.arange(B, device=device), pos_idx, 0] = rand_code
                        t_li = (sup, alp)
                z_hat_p, _ = vq_step_z_hat(model.vq, z_hat_p, li, t_li)
            p_preds = model.decoder(z_hat_p).argmax(-1)
            changed = ((p_preds != base_preds) & nonpad_mask).sum().item()
            flip_rates.append(round(changed / max(nonpad_mask.sum().item(), 1), 5))
        out["single_code_flip_rate_per_level"] = flip_rates

    model.train()
    return out


def cmd_stage1(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"[stage1] variant={args.variant} steps={args.steps} bs={args.batch_size} device={device}", flush=True)
    data = torch.load(os.path.join(OUT_DIR, "xsum_tokens.pt"), map_location="cpu", weights_only=True)
    train_sums = data["train_sums"]
    val_sums = data["val_sums"]
    n_train = train_sums.shape[0]
    print(f"[stage1] train_sums={tuple(train_sums.shape)}, val_sums={tuple(val_sums.shape)}", flush=True)

    model, common, vocab_sizes, vq_cfg = build_stage1_vqvae(
        args.variant, restart_threshold=args.restart_threshold, clean_ste=args.clean_ste
    )

    # Identical semantic initialization from pretrained GPT-2 PCA-256 embeddings
    pca_path = os.path.join(OUT_DIR, "gpt2_wte_pca256.pt")
    if os.path.exists(pca_path):
        init_w = torch.load(pca_path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.encoder.wte.weight.copy_(init_w)
            model.decoder.output_layer.weight.copy_(init_w)
        print(f"[stage1] Initialized encoder.wte & decoder.output_layer from {pca_path}", flush=True)

    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(300, max(50, args.steps // 15))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = (device.type in ("mps", "cuda"))
    t0 = time.time()
    history = []

    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_sums[idx].long().to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, vq_loss, _, _, _ = model(x)
            ce_loss = F.cross_entropy(logits.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1))
            loss = ce_loss + vq_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.time() - t0
            print(
                f"[stage1:{args.variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} vq={vq_loss.item():.4f} "
                f"lr={lr:.2e} ({elapsed:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_stage1(
                model, val_sums, device, n_eval=1024, batch_size=64,
                compute_flip=(step == args.steps),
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

    tag_sfx = f"_{args.tag}" if args.tag else ""
    ckpt_path = os.path.join(OUT_DIR, f"stage1_{args.variant}{tag_sfx}.pt")
    torch.save({
        "variant": args.variant,
        "tag": args.tag,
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
    metrics_path = os.path.join(OUT_DIR, f"stage1_{args.variant}{tag_sfx}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({"variant": args.variant, "tag": args.tag, "lr": args.lr, "final": history[-1], "history": history}, f, indent=2)
    print(f"[stage1:{args.variant}{tag_sfx}] Saved {ckpt_path} and {metrics_path}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Conditional Next-Concept XSum Summarizer
# ---------------------------------------------------------------------------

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

    def _prefix_pad_bias(self, prefix_pad_mask, total_len, dtype, device):
        B, P = prefix_pad_mask.shape
        # Guard against all-pad rows so softmax never sees all -inf
        safe_mask = prefix_pad_mask.clone()
        all_pad = safe_mask.all(dim=1)
        if all_pad.any():
            safe_mask[all_pad, 0] = False
        bias = torch.zeros(B, 1, 1, total_len, dtype=dtype, device=device)
        bias[:, :, :, :P] = torch.where(
            safe_mask[:, None, None, :],
            torch.tensor(float("-inf"), dtype=dtype, device=device),
            torch.tensor(0.0, dtype=dtype, device=device),
        )
        return bias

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


def sample_logits(logits, temperature=0.0, top_p=0.9, generator=None):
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


@torch.no_grad()
def evaluate_stage2(gen, frozen_s1, gpt2, tok, eval_docs, eval_sums, eval_refs,
                    device, n_eval=256, batch_size=32, temperature=0.0):
    gen.eval()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    # 1. Teacher-forced code accuracy + rel_mse on val/test
    tf_correct, tf_total = 0, 0
    tf_rel_mse = []
    per_lv_correct = [0] * len(LEVELS)
    per_lv_total = [0] * len(LEVELS)

    for start in range(0, min(n_eval, eval_docs.shape[0]), batch_size):
        d = eval_docs[start:start + batch_size].long().to(device)
        s = eval_sums[start:start + batch_size].long().to(device)
        z = frozen_s1.encode_z(s)
        targets = vq_encode_targets(frozen_s1.vq, z)
        ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
        x_target = torch.cat([gen.l0_query.expand(d.shape[0], -1, -1), ncm_in], dim=1)
        prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
        outputs = gen(prefix_ctx, x_target, prefix_pad_mask=pad_mask)

        z_hat_pred = torch.zeros_like(z)
        for li in range(len(LEVELS)):
            if gen.level_kinds[li] != "ema":
                logits, alpha_pred = outputs[li]
                tgt_sup, _ = targets[li]
                pred_idx = logits.argmax(-1)
                c = (pred_idx == tgt_sup.squeeze(-1)).sum().item()
                n = pred_idx.numel()
                z_hat_pred, _ = vq_step_z_hat(
                    frozen_s1.vq, z_hat_pred, li, (pred_idx.unsqueeze(-1), alpha_pred.clamp_min(0.0))
                )
            else:
                logits = outputs[li]
                tgt_idx = targets[li]
                pred_idx = logits.argmax(-1)
                c = (pred_idx == tgt_idx).sum().item()
                n = pred_idx.numel()
                z_hat_pred, _ = vq_step_z_hat(frozen_s1.vq, z_hat_pred, li, pred_idx)
            per_lv_correct[li] += c
            per_lv_total[li] += n
            tf_correct += c
            tf_total += n
        tf_rel_mse.append(((z_hat_pred - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item())

    # 2. Free-running conditional summarization + ROUGE-1/2/L
    preds_text = []
    for start in range(0, n_eval, batch_size):
        d = eval_docs[start:start + batch_size]
        gen_ids = generate_summaries_batch(
            gen, frozen_s1, gpt2, d, device, temperature=temperature, seed=42 + start
        )
        for row in gen_ids:
            preds_text.append(decode_summary_ids(tok, row))

    r1, r2, rL = [], [], []
    for pred, ref in zip(preds_text, eval_refs[:n_eval]):
        sc = scorer.score(ref, pred)
        r1.append(sc["rouge1"].fmeasure * 100.0)
        r2.append(sc["rouge2"].fmeasure * 100.0)
        rL.append(sc["rougeL"].fmeasure * 100.0)

    health = text_health_metrics(preds_text)
    gen.train()
    return {
        "teacher_forced_code_acc": round(tf_correct / max(tf_total, 1), 4),
        "teacher_forced_per_level_acc": [
            round(c / max(t, 1), 4) for c, t in zip(per_lv_correct, per_lv_total)
        ],
        "teacher_forced_rel_mse": round(float(np.mean(tf_rel_mse)), 4),
        "rouge1": round(float(np.mean(r1)), 2),
        "rouge2": round(float(np.mean(r2)), 2),
        "rougeL": round(float(np.mean(rL)), 2),
        "temperature": temperature,
        "n_eval": n_eval,
        **health,
        "samples": [
            {"idx": i, "ref": eval_refs[i], "pred": preds_text[i]}
            for i in range(min(10, len(preds_text)))
        ],
    }


def cmd_stage2(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"[stage2] variant={args.variant} steps={args.steps} bs={args.batch_size} device={device}", flush=True)
    tok = get_tokenizer()
    data = torch.load(os.path.join(OUT_DIR, "xsum_tokens.pt"), map_location="cpu", weights_only=True)
    train_docs, train_sums = data["train_docs"], data["train_sums"]
    test_docs, test_sums = data["test_docs"], data["test_sums"]
    with open(os.path.join(OUT_DIR, "test_samples_500.json")) as f:
        test_meta = json.load(f)
    test_refs = [m["summary"] for m in test_meta]

    tag_sfx = f"_{args.tag}" if args.tag else ""
    s1_ckpt_path = args.s1_ckpt if args.s1_ckpt else os.path.join(OUT_DIR, f"stage1_{args.variant}{tag_sfx}.pt")
    frozen_s1, s1_ckpt = load_stage1_checkpoint(s1_ckpt_path, device)
    level_kinds = vq_level_kinds(frozen_s1.vq)
    print(f"[stage2] Loaded frozen Stage 1 {s1_ckpt_path}, kinds={level_kinds}", flush=True)

    gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(device).eval()
    for p in gpt2.parameters():
        p.requires_grad_(False)

    gen = XSumNextConceptGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=LEVELS,
        level_kinds=level_kinds,
        codebook_v=list(frozen_s1.vq.vqvae_vocab_sizes),
        prefix_len=PREFIX_LEN,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"[stage2] XSumNextConceptGenerator trainable params: {n_params/1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(200, max(50, args.steps // 15))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = (device.type in ("mps", "cuda"))
    n_train = train_docs.shape[0]
    t0 = time.time()
    history = []

    gen.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        d = train_docs[batch_idx].long().to(device)
        s = train_sums[batch_idx].long().to(device)

        with torch.no_grad():
            prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            z = frozen_s1.encode_z(s)
            targets = vq_encode_targets(frozen_s1.vq, z)
            ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)

        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(prefix_ctx, x_target, prefix_pad_mask=pad_mask)
            ce_loss = 0.0
            alpha_loss = 0.0
            for li in range(len(LEVELS)):
                if level_kinds[li] != "ema":
                    logits, alpha_pred = outputs[li]
                    tgt_sup, tgt_alp = targets[li]
                    ce_loss = ce_loss + F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), tgt_sup.reshape(-1)
                    )
                    alpha_loss = alpha_loss + F.mse_loss(alpha_pred.float(), tgt_alp.float())
                else:
                    logits = outputs[li]
                    tgt_idx = targets[li]
                    ce_loss = ce_loss + F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), tgt_idx.reshape(-1)
                    )
            loss = ce_loss + alpha_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            a_val = alpha_loss.item() if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss)
            print(
                f"[stage2:{args.variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} alpha={a_val:.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = 256 if step == args.steps else 64
            ev_greedy = evaluate_stage2(
                gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
                device, n_eval=n_ev, batch_size=32, temperature=0.0,
            )
            ev_greedy["step"] = step
            ev_greedy["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev_greedy)
            print(
                f"  >>> TEST step {step} (greedy, N={n_ev}): "
                f"R1={ev_greedy['rouge1']:.2f} R2={ev_greedy['rouge2']:.2f} RL={ev_greedy['rougeL']:.2f} "
                f"TF_acc={ev_greedy['teacher_forced_code_acc']*100:.2f}% "
                f"H={ev_greedy['word_entropy_H']:.3f} rep={ev_greedy['word_repeat_rate']*100:.1f}%",
                flush=True,
            )

    # Also evaluate sampled decoding (T=0.7, top_p=0.9) at end on N=256
    ev_sampled = evaluate_stage2(
        gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
        device, n_eval=256, batch_size=32, temperature=0.7,
    )
    print(
        f"  >>> TEST final (T=0.7, N=256): "
        f"R1={ev_sampled['rouge1']:.2f} R2={ev_sampled['rouge2']:.2f} RL={ev_sampled['rougeL']:.2f} "
        f"H={ev_sampled['word_entropy_H']:.3f} rep={ev_sampled['word_repeat_rate']*100:.1f}%",
        flush=True,
    )

    ckpt_path = os.path.join(OUT_DIR, f"stage2_{args.variant}{tag_sfx}.pt")
    torch.save({
        "variant": args.variant,
        "tag": args.tag,
        "stage1_ckpt": s1_ckpt_path,
        "levels": list(LEVELS),
        "level_kinds": level_kinds,
        "codebook_v": list(frozen_s1.vq.vqvae_vocab_sizes),
        "prefix_len": PREFIX_LEN,
        "n_embd": S2_N_EMBD,
        "n_layer": S2_N_LAYER,
        "n_head": S2_N_HEAD,
        "dropout": S2_DROPOUT,
        "vqvae_embed_dim": frozen_s1.embed_dim,
        "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
        "final_greedy": history[-1],
        "final_sampled": ev_sampled,
        "history": history,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
    }, ckpt_path)

    res_path = os.path.join(OUT_DIR, f"stage2_{args.variant}{tag_sfx}_results.json")
    with open(res_path, "w") as f:
        json.dump({
            "variant": args.variant,
            "tag": args.tag,
            "stage1_ckpt": s1_ckpt_path,
            "final_greedy": history[-1],
            "final_sampled": ev_sampled,
            "history": history,
        }, f, indent=2)
    print(f"[stage2:{args.variant}{tag_sfx}] Saved {ckpt_path} and {res_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare")

    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=["baseline", "hybrid_signed", "b4_gainshape", "b1_spherical", "b2_gradtrained", "b3_taperedv", "b5_combined", "b6_taperedv_hybrid"], required=True)
    p1.add_argument("--steps", type=int, default=6000)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--log-every", type=int, default=200)
    p1.add_argument("--eval-every", type=int, default=1500)
    p1.add_argument("--tag", type=str, default="")
    p1.add_argument("--restart-threshold", type=float, default=0.0)
    p1.add_argument("--clean-ste", action="store_true")

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=["baseline", "hybrid_signed", "b4_gainshape", "b1_spherical", "b2_gradtrained", "b3_taperedv", "b5_combined", "b6_taperedv_hybrid"], required=True)
    p2.add_argument("--steps", type=int, default=3000)
    p2.add_argument("--batch-size", type=int, default=32)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--seed", type=int, default=0)
    p2.add_argument("--log-every", type=int, default=100)
    p2.add_argument("--eval-every", type=int, default=1000)
    p2.add_argument("--tag", type=str, default="")
    p2.add_argument("--s1-ckpt", type=str, default="")

    args = p.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "stage1":
        cmd_stage1(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)


if __name__ == "__main__":
    main()
