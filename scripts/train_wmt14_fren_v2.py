"""v2 WMT14 French->English Translator (Option A Standalone NCM on L40S).

Closes all 5 gaps between v1 OPUS-100 and official WMT14 De->En (25.27 BLEU):
  1. Clean corpus       : wmt/wmt14 (fr-en), 4.5M filtered pairs, canonical
                          newstest2014 test split (N=3,003, cased & lowercase BLEU).
  2. Stage 1 width/reg  : Shared Qwen3 151,680 BPE vocab, embed_dim=384, V=4096,
                          n_layers=6, dec_layers=1, pre_quant_dropout=0.25,
                          fine_drop(prob=0.5, min_keep=1), quant_resi(0.5),
                          learned_l1_cascade(base=4, norm=True) starting at L0=1.
  3. Standalone prefix  : Option A trainable prefix_wte (151,680 x 384, init from
                          Qwen3-0.6B embed_tokens PCA-384) fed directly into the
                          12L d=768 bidirectional prefix stack (zero external LM).
  4. Training budget    : 50,000 steps @ eff_bs=256 (12.8M pairs seen, ~2.8 epochs)
                          with upfront Stage 1 pre-encoding & 10% prefix dropout.
  5. Soft decisions     : Evaluates hard greedy, soft EMA (Ts=1.0), and soft
                          EMA+OMP (Ts=1.0 / Ts=0.5) at every checkpoint.

Variants:
  - k7_s4   : K=7  [1, 4, 8, 16, 28, 44, 64] (T=165), 5 EMA + 2 signed Cholesky-OMP
              s=4 (coherence_thresh=0.60, clean_ste=True, coupled head)
  - k11_ema : K=11 [1, 4, 8, 14, 20, 26, 32, 40, 48, 56, 64] (T=315), 11 EMA baseline

Subcommands:
  prepare : Download WMT14 fr-en shards, filter/dedup 4.5M train + val/test,
            build Qwen3 PCA-384 init, push to Hub.
  stage1  : Train Stage 1 VQ-VAE tokenizer(s) with fine_drop + pre_quant_dropout.
  stage2  : Train 12L d=768 Option A Stage 2 translator & eval on newstest2014.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import sacrebleu
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from omegaconf import OmegaConf
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models.common import Block, LayerNorm, precompute_rope_cos_sin  # noqa: E402
from models.vqvae import VQVAE  # noqa: E402
from train_xsum_omp_s2 import (  # noqa: E402
    CoupledMultiAtomHead,
    IndependentMultiAtomHead,
    SharedCoupledMultiAtomHead,
    _BlockCfg,
    get_normalized_dicts,
    load_stage1_checkpoint,
    pick_device,
    sample_logits,
    sync_device,
    text_health_metrics,
    vq_encode_targets,
    vq_level_kinds,
    vq_targets_to_ncm_input,
)

OUT_DIR = os.path.join(ROOT, "artifacts", "wmt14_fren_v2")
HUB_PREFIX = "wmt14_fren_v2"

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


def maybe_push(files: list[tuple[str, str]], push_repo: str | None, msg: str) -> None:
    if not push_repo:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[push] HF_TOKEN not set; skipping Hub upload.", flush=True)
        return
    api = HfApi(token=token)
    for local_path, remote_path in files:
        print(f"[push] {local_path} -> {push_repo}/{remote_path}", flush=True)
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=remote_path,
            repo_id=push_repo,
            repo_type="model",
            commit_message=msg,
        )


def ensure_file(local_path: str, remote_path: str, data_repo: str | None) -> str:
    if os.path.exists(local_path):
        return local_path
    if not data_repo:
        raise FileNotFoundError(f"Missing {local_path} and --data-repo not provided.")
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    print(f"[fetch] {data_repo}/{remote_path} -> {local_path}", flush=True)
    hf_hub_download(
        repo_id=data_repo,
        filename=remote_path,
        local_dir=os.path.join(ROOT, "artifacts"),
    )
    return local_path


def get_or_build_qwen_pca384(path: str, data_repo: str | None = None) -> torch.Tensor:
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    if data_repo:
        try:
            ensure_file(path, f"{HUB_PREFIX}/qwen3_wte_pca384.pt", data_repo)
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            print(f"[pca_init] Remote PCA fetch failed ({exc}); computing from Qwen3-0.6B...", flush=True)
    print("[pca_init] Computing Qwen3-0.6B embed_tokens PCA-384 init...", flush=True)
    t0 = time.time()
    qwen = AutoModel.from_pretrained(QWEN_MODEL_ID, dtype=torch.float32)
    with torch.no_grad():
        wte = qwen.embed_tokens.weight.float().cpu()
        del qwen
        centered = wte - wte.mean(dim=0, keepdim=True)
        # Covariance eigendecomposition on (1024, 1024) is instant (<0.2s) vs full SVD
        cov = (centered.t() @ centered) / float(centered.shape[0])
        evals, evecs = torch.linalg.eigh(cov)
        top_vecs = evecs[:, -S1_EMBED_DIM:].flip(dims=[1])  # (1024, 384)
        proj = centered @ top_vecs
        proj = proj / proj.std().clamp_min(1e-6) * (1.0 / math.sqrt(S1_EMBED_DIM))
        full_w = torch.zeros(IN_VOCAB_SIZE, S1_EMBED_DIM, dtype=torch.float32)
        n_copy = min(IN_VOCAB_SIZE, proj.shape[0])
        full_w[:n_copy] = proj[:n_copy]
        if IN_VOCAB_SIZE > n_copy:
            g = torch.Generator().manual_seed(0)
            full_w[n_copy:].normal_(0.0, 1.0 / math.sqrt(S1_EMBED_DIM), generator=g)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(full_w, path)
    print(f"[pca_init] Saved {path} shape={tuple(full_w.shape)} in {time.time()-t0:.1f}s", flush=True)
    return full_w


def _download_parquet_shard(split: str, shard_idx: int, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    fname = f"{split}_{shard_idx:04d}.parquet"
    local_p = os.path.join(cache_dir, fname)
    if os.path.exists(local_p) and os.path.getsize(local_p) > 0:
        return local_p
    url = f"{WMT14_FREN_BASE_URL}/{split}/{shard_idx:04d}.parquet"
    print(f"[wmt14] Downloading {url} -> {local_p}", flush=True)
    urllib.request.urlretrieve(url, local_p)
    return local_p


def _read_eval_parquet(split: str, cache_dir: str, max_rows: int = 0) -> tuple[list[str], list[str]]:
    local_p = _download_parquet_shard(split, 0, cache_dir)
    tbl = pq.read_table(local_p, columns=["translation"])
    fr_list, en_list = [], []
    for item in tbl.column("translation").to_pylist():
        fr = (item.get("fr") or "").strip()
        en = (item.get("en") or "").strip()
        if fr and en:
            fr_list.append(fr)
            en_list.append(en)
            if max_rows and len(fr_list) >= max_rows:
                break
    return fr_list, en_list


def _tokenize_eval_split(
    tok,
    fr_texts: list[str],
    en_texts: list[str],
    eos_id: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(fr_texts)
    src_arr = np.full((n, PREFIX_LEN), pad_id, dtype=np.int32)
    tgt_arr = np.full((n, TARGET_LEN), pad_id, dtype=np.int32)
    for start in range(0, n, 2048):
        fr_enc = tok(
            fr_texts[start : start + 2048],
            add_special_tokens=False,
            truncation=True,
            max_length=PREFIX_LEN,
        )["input_ids"]
        en_enc = tok(
            en_texts[start : start + 2048],
            add_special_tokens=False,
            truncation=True,
            max_length=TARGET_LEN - 1,
        )["input_ids"]
        for i, (f_ids, e_ids) in enumerate(zip(fr_enc, en_enc)):
            if f_ids:
                src_arr[start + i, : len(f_ids)] = f_ids
            seq = e_ids + [eos_id]
            tgt_arr[start + i, : len(seq)] = seq
    return src_arr, tgt_arr


def _stream_and_filter_wmt14_train(
    tok,
    target_pairs: int,
    eos_id: int,
    pad_id: int,
    cache_dir: str,
    max_shards: int = 12,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stream WMT14 fr-en train parquet shards until `target_pairs` clean pairs are collected."""
    src_arr = np.full((target_pairs, PREFIX_LEN), pad_id, dtype=np.int32)
    tgt_arr = np.full((target_pairs, TARGET_LEN), pad_id, dtype=np.int32)
    seen_hashes: set[int] = set()

    n_kept = 0
    raw_seen = 0
    dropped_short = 0
    dropped_long = 0
    dropped_ratio = 0
    dropped_dup = 0
    shards_used = 0
    t0 = time.time()

    for shard_idx in range(max_shards):
        if n_kept >= target_pairs:
            break
        local_p = _download_parquet_shard("train", shard_idx, cache_dir)
        pf = pq.ParquetFile(local_p)
        shards_used += 1
        for rg in range(pf.num_row_groups):
            if n_kept >= target_pairs:
                break
            tbl = pf.read_row_group(rg, columns=["translation"])
            rows = tbl.column("translation").to_pylist()
            fr_chunk, en_chunk = [], []
            for item in rows:
                raw_seen += 1
                fr = (item.get("fr") or "").strip()
                en = (item.get("en") or "").strip()
                if len(fr) < 4 or len(en) < 4:
                    dropped_short += 1
                    continue
                h = hash((fr, en))
                if h in seen_hashes:
                    dropped_dup += 1
                    continue
                seen_hashes.add(h)
                fr_chunk.append(fr)
                en_chunk.append(en)

            chunk_sz = 16384
            for st in range(0, len(fr_chunk), chunk_sz):
                if n_kept >= target_pairs:
                    break
                f_sub = fr_chunk[st : st + chunk_sz]
                e_sub = en_chunk[st : st + chunk_sz]
                f_ids_b = tok(f_sub, add_special_tokens=False, truncation=False)["input_ids"]
                e_ids_b = tok(e_sub, add_special_tokens=False, truncation=False)["input_ids"]
                for f_ids, e_ids in zip(f_ids_b, e_ids_b):
                    lf, le = len(f_ids), len(e_ids)
                    if lf < 2 or le < 2:
                        dropped_short += 1
                        continue
                    if lf > PREFIX_LEN or le > TARGET_LEN - 1:
                        dropped_long += 1
                        continue
                    if max(lf, le) / float(min(lf, le)) > 2.5:
                        dropped_ratio += 1
                        continue
                    src_arr[n_kept, :lf] = f_ids
                    tgt_arr[n_kept, :le] = e_ids
                    tgt_arr[n_kept, le] = eos_id
                    n_kept += 1
                    if n_kept >= target_pairs:
                        break
            if n_kept > 0 and n_kept % 500000 < 30000:
                print(
                    f"  [prepare] kept={n_kept:,}/{target_pairs:,} raw={raw_seen:,} "
                    f"shards={shards_used} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    if n_kept < target_pairs:
        src_arr = src_arr[:n_kept].copy()
        tgt_arr = tgt_arr[:n_kept].copy()

    # In-place deterministic shuffle without doubling RAM
    print(f"[prepare] Shuffling {n_kept:,} pairs...", flush=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_kept)
    src_arr = src_arr[perm]
    tgt_arr = tgt_arr[perm]

    stats = {
        "raw_seen": raw_seen,
        "kept_pairs": n_kept,
        "shards_used": shards_used,
        "dropped_short": dropped_short,
        "dropped_long": dropped_long,
        "dropped_ratio": dropped_ratio,
        "dropped_dup": dropped_dup,
    }
    return src_arr, tgt_arr, stats


def cmd_prepare(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    tok_path = os.path.join(OUT_DIR, "wmt14_fren_tokens.pt")
    refs_path = os.path.join(OUT_DIR, "newstest2014_fren_refs.json")
    pca_path = os.path.join(OUT_DIR, "qwen3_wte_pca384.pt")

    if os.path.exists(tok_path) and os.path.exists(refs_path) and os.path.exists(pca_path) and not args.force:
        print(f"[v2:prepare] Already exists: {tok_path}", flush=True)
        return

    t0 = time.time()
    tok, eos_id, pad_id = get_qwen_tokenizer()
    cache_dir = os.path.join(OUT_DIR, "parquet_cache")

    print(f"[v2:prepare] Streaming WMT14 fr-en up to {args.n_train:,} clean train pairs...", flush=True)
    train_src, train_tgt, stats = _stream_and_filter_wmt14_train(
        tok,
        target_pairs=args.n_train,
        eos_id=eos_id,
        pad_id=pad_id,
        cache_dir=cache_dir,
        max_shards=args.max_shards,
        seed=args.seed,
    )
    print(f"[v2:prepare] Train filter stats: {stats}", flush=True)
    if train_src.shape[0] == 0:
        raise RuntimeError(f"Filter kept 0 training pairs! stats={stats}")

    va_fr, va_en = _read_eval_parquet("validation", cache_dir, max_rows=args.max_eval_raw)
    te_fr, te_en = _read_eval_parquet("test", cache_dir, max_rows=args.max_eval_raw)
    print(f"[v2:prepare] Loaded val={len(va_fr)} (newstest2013), test={len(te_fr)} (newstest2014)", flush=True)

    val_src, val_tgt = _tokenize_eval_split(tok, va_fr, va_en, eos_id, pad_id)
    test_src, test_tgt = _tokenize_eval_split(tok, te_fr, te_en, eos_id, pad_id)

    torch.save(
        {
            "train_src": torch.from_numpy(train_src),
            "train_tgt": torch.from_numpy(train_tgt),
            "val_src": torch.from_numpy(val_src),
            "val_tgt": torch.from_numpy(val_tgt),
            "test_src": torch.from_numpy(test_src),
            "test_tgt": torch.from_numpy(test_tgt),
            "eos_id": int(eos_id),
            "pad_id": int(pad_id),
            "in_vocab_size": int(IN_VOCAB_SIZE),
            "filter_stats": stats,
        },
        tok_path,
    )
    with open(refs_path, "w") as f:
        json.dump(
            {
                "val_sources": va_fr,
                "val_references": va_en,
                "test_sources": te_fr,
                "test_references": te_en,
                "filter_stats": stats,
            },
            f,
        )

    get_or_build_qwen_pca384(pca_path)
    print(f"[v2:prepare] Saved {tok_path}, {refs_path}, {pca_path} in {time.time()-t0:.1f}s", flush=True)
    maybe_push(
        [
            (tok_path, f"{HUB_PREFIX}/wmt14_fren_tokens.pt"),
            (refs_path, f"{HUB_PREFIX}/newstest2014_fren_refs.json"),
            (pca_path, f"{HUB_PREFIX}/qwen3_wte_pca384.pt"),
        ],
        args.push_repo,
        f"Upload WMT14 Fr->En v2 tokenized corpus ({stats['kept_pairs']:,} train pairs + PCA-384)",
    )


# ---------------------------------------------------------------------------
# Stage 1: Official WMT14-Regularized VQ-VAE (fine_drop + pre_quant_dropout + L0=1 cascade)
# ---------------------------------------------------------------------------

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


@torch.no_grad()
def evaluate_v2_stage1(model, val_tgt, pad_id: int, device, n_eval=1024, batch_size=64):
    model.eval()
    levels = list(model.vq.levels)
    kinds = vq_level_kinds(model.vq)
    for i in range(len(levels)):
        getattr(model.vq, f"codebook_hit_{i}").zero_()

    sub = val_tgt[: min(n_eval, val_tgt.shape[0])].long()
    nonpad_correct, nonpad_total = 0, 0
    ce_sum, n_batches = 0.0, 0
    rel_mse_list = []
    per_level_correct = [0] * len(levels)

    for start in range(0, sub.shape[0], batch_size):
        x = sub[start : min(start + batch_size, sub.shape[0])].to(device)
        z = model.encode_z(x)
        targets = vq_encode_targets(model.vq, z)
        z_hat = torch.zeros_like(z)
        mask = x != pad_id
        for li in range(len(levels)):
            z_hat, _ = vq_step_z_hat_v2(model.vq, z_hat, li, targets[li])
            if kinds[li] == "ema":
                getattr(model.vq, f"codebook_hit_{li}")[targets[li].reshape(-1)] = 1
            else:
                getattr(model.vq, f"codebook_hit_{li}")[targets[li][0].reshape(-1)] = 1
            logits_li = model.decoder(z_hat)
            preds_li = logits_li.argmax(-1)
            per_level_correct[li] += ((preds_li == x) & mask).sum().item()

        preds = logits_li.argmax(-1)
        nonpad_correct += ((preds == x) & mask).sum().item()
        nonpad_total += mask.sum().item()
        ce_sum += F.cross_entropy(logits_li.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1)).item()
        rel_mse = ((z_hat - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item()
        rel_mse_list.append(rel_mse)
        n_batches += 1

    per_level_util, global_util = model.vq._codebook_utilization()
    model.train()
    return {
        "content_token_acc": round(nonpad_correct / max(nonpad_total, 1), 4),
        "val_ce": round(ce_sum / max(n_batches, 1), 4),
        "rel_mse": round(float(np.mean(rel_mse_list)), 4),
        "global_codebook_util": round(float(global_util), 4),
        "per_level_util": [round(float(u), 4) for u in per_level_util],
        "per_level_content_acc": [round(c / max(nonpad_total, 1), 4) for c in per_level_correct],
    }


def train_stage1_one(variant: str, args, device, data, pca_w: torch.Tensor):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    train_tgt = data["train_tgt"]
    val_tgt = data["val_tgt"]
    pad_id = int(data["pad_id"])
    n_train = train_tgt.shape[0]
    eff_bs = args.micro_batch_size * args.grad_accum
    print(
        f"\n[v2:s1:{variant}] steps={args.steps} eff_bs={eff_bs} "
        f"({args.micro_batch_size}x{args.grad_accum}) n_train={n_train:,} lr={args.lr} device={device}",
        flush=True,
    )

    model, common, vocab_sizes, vq_cfg = build_v2_stage1(
        variant, coherence_thresh=args.coherence_thresh
    )
    with torch.no_grad():
        model.encoder.wte.weight.copy_(pca_w)
        model.decoder.output_layer.weight.copy_(pca_w)

    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(500, max(20, args.steps // 20))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("cuda", "mps")
    t0 = time.time()
    history = []

    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_val, recon_val, vq_val = 0.0, 0.0, 0.0
        for _ in range(args.grad_accum):
            batch_idx = torch.randint(0, n_train, (args.micro_batch_size,))
            x = train_tgt[batch_idx].long().to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, vq_loss, _, _, _ = model(x)
                recon_loss = F.cross_entropy(logits.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1))
                loss = (recon_loss + vq_loss) / float(args.grad_accum)
            loss.backward()
            loss_val += float(loss.item())
            recon_val += float(recon_loss.item()) / float(args.grad_accum)
            vq_val += float(vq_loss.item()) / float(args.grad_accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.time() - t0
            sps = elapsed / step
            eta_m = sps * (args.steps - step) / 60.0
            print(
                f"[v2:s1:{variant}] step {step:5d}/{args.steps} loss={loss_val:.4f} "
                f"recon={recon_val:.4f} vq={vq_val:.4f} lr={lr:.2e} "
                f"{sps:.2f}s/step ETA={eta_m:.1f}m",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_v2_stage1(model, val_tgt, pad_id, device, n_eval=1024, batch_size=64)
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  >>> VAL {variant} step {step}: content_acc={ev['content_token_acc']*100:.2f}% "
                f"val_ce={ev['val_ce']:.4f} rel_mse={ev['rel_mse']:.4f} "
                f"util={ev['global_codebook_util']*100:.1f}% "
                f"per_lvl={[round(a*100, 1) for a in ev['per_level_content_acc']]}",
                flush=True,
            )

    ckpt_path = os.path.join(OUT_DIR, f"stage1_{variant}.pt")
    res_path = os.path.join(OUT_DIR, f"stage1_{variant}_results.json")
    spec = V2_VARIANTS[variant]
    torch.save(
        {
            "variant": variant,
            "sparsity": int(spec["sparsity"]),
            "coherence_thresh": float(args.coherence_thresh),
            "common": common,
            "vqvae_vocab_size": vocab_sizes,
            "vq_cfg": vq_cfg,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "final_val": history[-1],
            "history": history,
        },
        ckpt_path,
    )
    with open(res_path, "w") as f:
        json.dump({"variant": variant, "final_val": history[-1], "history": history}, f, indent=2)
    print(f"[v2:s1:{variant}] Saved {ckpt_path} & {res_path}", flush=True)
    maybe_push(
        [
            (ckpt_path, f"{HUB_PREFIX}/stage1_{variant}.pt"),
            (res_path, f"{HUB_PREFIX}/stage1_{variant}_results.json"),
        ],
        args.push_repo,
        f"Upload WMT14 Fr->En v2 Stage 1 {variant} ({history[-1]['content_token_acc']*100:.2f}% acc)",
    )


def cmd_stage1(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    tok_path = ensure_file(
        os.path.join(OUT_DIR, "wmt14_fren_tokens.pt"),
        f"{HUB_PREFIX}/wmt14_fren_tokens.pt",
        args.data_repo,
    )
    data = torch.load(tok_path, map_location="cpu", weights_only=True)
    pca_w = get_or_build_qwen_pca384(os.path.join(OUT_DIR, "qwen3_wte_pca384.pt"), args.data_repo)
    variants = ["k7_s4", "k11_ema"] if args.variant == "both" else [args.variant]
    for v in variants:
        train_stage1_one(v, args, device, data, pca_w)


# ---------------------------------------------------------------------------
# Stage 2: Option A Standalone Bidirectional Prefix + 12L NCM Generator
# ---------------------------------------------------------------------------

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

    def _prefix_pad_bias(self, prefix_pad_mask, total_len, dtype, device):
        B, P = prefix_pad_mask.shape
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

        rope = (getattr(self, f"rope_cos_gen_{level_idx}"), getattr(self, f"rope_sin_gen_{level_idx}"))
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=rope)
        return self.ln_f(h)[:, P:, :]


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

        if k > 0:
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

        if k + 1 < head.sparsity:
            chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
            selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
            if coherence_thresh < 1.0:
                sim = torch.matmul(d_k_fp32, D_fp32.t()).abs()
                selected_mask |= sim >= coherence_thresh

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
            h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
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
def evaluate_v2_stage2(
    gen: WMT14OptionAGenerator,
    frozen_s1,
    tok,
    eval_src,
    eval_tgt,
    eval_refs,
    eval_srcs_text,
    eos_id: int,
    pad_id: int,
    device,
    dicts_norm,
    n_eval: int = 512,
    batch_size: int = 64,
    coherence_thresh: float = 0.60,
    soft_ema: bool = True,
    soft_ema_temp: float = 1.0,
    soft_omp: bool = False,
    soft_omp_temp: float = 0.5,
    hard_l0: bool = False,
    cfg_scale: float = 0.0,
    cfg_omp: bool = True,
    compute_tf: bool = True,
):
    gen.eval()
    tf_acc = None
    tf_mse = None
    use_amp = device.type in ("cuda", "mps")

    if compute_tf:
        n_tf = min(256, eval_src.shape[0])
        tf_correct, tf_total = 0, 0
        tf_rel_mse = []
        for start in range(0, n_tf, batch_size):
            end = min(start + batch_size, n_tf)
            src = eval_src[start:end].long().to(device)
            tgt = eval_tgt[start:end].long().to(device)
            pad_mask = src == pad_id
            z = frozen_s1.encode_z(tgt)
            targets = vq_encode_targets(frozen_s1.vq, z)
            ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
            x_target = torch.cat([gen.l0_query.expand(src.shape[0], -1, -1), ncm_in], dim=1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                outputs, h_levels = gen(
                    src,
                    x_target,
                    targets,
                    dicts_norm,
                    prefix_pad_mask=pad_mask,
                    coherence_thresh=coherence_thresh,
                    return_hidden=True,
                )
            h_levels = [hl.float() for hl in h_levels]
            z_hat_pred = torch.zeros_like(z)
            for li in range(len(gen.levels)):
                if gen.level_kinds[li] == "omp":
                    logits_list, _ = outputs[li]
                    tgt_sup, _ = targets[li]
                    for k, lk in enumerate(logits_list):
                        pk = lk.argmax(-1)
                        tf_correct += (pk == tgt_sup[..., k]).sum().item()
                        tf_total += pk.numel()
                    sup_p, alp_p = gen.level_heads[li].sample_level(
                        h_levels[li],
                        dicts_norm[li],
                        temperature=0.0,
                        coherence_thresh=coherence_thresh,
                        clamp_nonneg=True,
                    )
                    z_hat_pred, _ = vq_step_z_hat_v2(frozen_s1.vq, z_hat_pred, li, (sup_p, alp_p))
                else:
                    pred_idx = outputs[li].argmax(-1)
                    tf_correct += (pred_idx == targets[li]).sum().item()
                    tf_total += pred_idx.numel()
                    z_hat_pred, _ = vq_step_z_hat_v2(frozen_s1.vq, z_hat_pred, li, pred_idx)
            tf_rel_mse.append(((z_hat_pred - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item())
        tf_acc = round(tf_correct / max(tf_total, 1), 4)
        tf_mse = round(float(np.mean(tf_rel_mse)), 4)

    n_run = min(n_eval, eval_src.shape[0], len(eval_refs))
    preds = []
    sync_device(device)
    t0 = time.time()
    for start in range(0, n_run, batch_size):
        end = min(start + batch_size, n_run)
        gen_ids = generate_v2_batch(
            gen,
            frozen_s1,
            eval_src[start:end],
            pad_id,
            device,
            dicts_norm,
            soft_ema=soft_ema,
            soft_ema_temp=soft_ema_temp,
            soft_omp=soft_omp,
            soft_omp_temp=soft_omp_temp,
            coherence_thresh=coherence_thresh,
            hard_l0=hard_l0,
            cfg_scale=cfg_scale,
            cfg_omp=cfg_omp,
            eos_id=eos_id,
        )
        for row in gen_ids:
            preds.append(decode_qwen_ids(tok, row, eos_id, pad_id))
    sync_device(device)
    gen_s = time.time() - t0

    refs_sub = eval_refs[:n_run]
    bleu_cased = sacrebleu.corpus_bleu(preds, [refs_sub]).score
    bleu_lc = sacrebleu.corpus_bleu(preds, [refs_sub], lowercase=True).score
    chrf = sacrebleu.corpus_chrf(preds, [refs_sub], word_order=2).score
    health = text_health_metrics(preds)
    gen.train()
    return {
        "teacher_forced_code_acc": tf_acc,
        "teacher_forced_rel_mse": tf_mse,
        "bleu": round(float(bleu_cased), 2),
        "bleu_lc": round(float(bleu_lc), 2),
        "chrf_pp": round(float(chrf), 2),
        "soft_ema": bool(soft_ema),
        "soft_omp": bool(soft_omp),
        "hard_l0": bool(hard_l0),
        "cfg_scale": float(cfg_scale),
        "n_eval": n_run,
        "ms_per_sent": round(1000.0 * gen_s / max(n_run, 1), 2),
        **health,
        "samples": [
            {"idx": i, "src_fr": eval_srcs_text[i], "ref": refs_sub[i], "pred": preds[i]}
            for i in range(min(10, len(preds)))
        ],
    }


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


def cmd_stage2(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    variant = args.variant
    spec = V2_VARIANTS[variant]
    head_mode = spec["head_mode"]

    tok_path = ensure_file(
        os.path.join(OUT_DIR, "wmt14_fren_tokens.pt"),
        f"{HUB_PREFIX}/wmt14_fren_tokens.pt",
        args.data_repo,
    )
    refs_path = ensure_file(
        os.path.join(OUT_DIR, "newstest2014_fren_refs.json"),
        f"{HUB_PREFIX}/newstest2014_fren_refs.json",
        args.data_repo,
    )
    s1_ckpt_path = ensure_file(
        os.path.join(OUT_DIR, f"stage1_{variant}.pt"),
        f"{HUB_PREFIX}/stage1_{variant}.pt",
        args.data_repo,
    )
    pca_w = get_or_build_qwen_pca384(os.path.join(OUT_DIR, "qwen3_wte_pca384.pt"), args.data_repo)

    data = torch.load(tok_path, map_location="cpu", weights_only=True)
    train_src = data["train_src"][: args.max_train] if args.max_train else data["train_src"]
    train_tgt = data["train_tgt"][: args.max_train] if args.max_train else data["train_tgt"]
    test_src = data["test_src"]
    test_tgt = data["test_tgt"]
    eos_id = int(data["eos_id"])
    pad_id = int(data["pad_id"])
    del data

    with open(refs_path) as f:
        refs_blob = json.load(f)
    test_refs = refs_blob["test_references"]
    test_srcs_text = refs_blob["test_sources"]

    tok, _, _ = get_qwen_tokenizer()
    frozen_s1, s1_ckpt = load_stage1_checkpoint(s1_ckpt_path, device)
    levels = list(frozen_s1.vq.levels)
    level_kinds = vq_level_kinds(frozen_s1.vq)
    codebook_vs = [int(v) for v in frozen_s1.vq.vqvae_vocab_sizes]
    sparsity = int(s1_ckpt.get("sparsity", getattr(frozen_s1.vq, "sparsity", 1)))
    coh_thresh = float(s1_ckpt.get("coherence_thresh", 0.60))
    dicts_norm = get_normalized_dicts(frozen_s1.vq)

    cached_targets = preencode_targets(
        frozen_s1, train_tgt, device, level_kinds, sparsity, chunk_size=args.preencode_bs
    )
    del train_tgt

    gen = WMT14OptionAGenerator(
        in_vocab_size=IN_VOCAB_SIZE,
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=level_kinds,
        codebook_v=codebook_vs,
        sparsity=sparsity,
        head_mode=head_mode,
        prefix_len=PREFIX_LEN,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
    ).to(device)
    with torch.no_grad():
        gen.prefix_wte.weight.copy_(pca_w.to(device))
    del pca_w

    total_params = sum(p.numel() for p in gen.parameters())
    non_emb_params = sum(p.numel() for n, p in gen.named_parameters() if not n.startswith("prefix_wte"))
    eff_bs = args.micro_batch_size * args.grad_accum
    if args.loss_weighting == "pos":
        total_pos = float(sum(levels))
        level_ce_weights = [len(levels) * (float(lv) / total_pos) for lv in levels]
    else:
        level_ce_weights = [1.0] * len(levels)
    print(
        f"\n[v2:s2:{variant}] total_params={total_params/1e6:.2f}M (non_prefix_emb={non_emb_params/1e6:.2f}M) "
        f"levels={levels} kinds={level_kinds} vs={codebook_vs} s={sparsity} head={head_mode} "
        f"loss_w={args.loss_weighting} ({[round(w, 2) for w in level_ce_weights]}) "
        f"steps={args.steps} eff_bs={eff_bs} ({args.micro_batch_size}x{args.grad_accum}) "
        f"n_train={train_src.shape[0]:,} prefix_drop={args.prefix_drop_prob} device={device}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95)
    )
    warmup = min(1000, max(20, args.steps // 25))
    min_lr = args.lr * 0.04

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    start_step = 0
    history = []
    ckpt_path = os.path.join(OUT_DIR, f"stage2_v2_{variant}.pt")
    res_path = os.path.join(OUT_DIR, f"stage2_v2_{variant}_results.json")

    if args.resume:
        if not os.path.exists(ckpt_path) and args.data_repo:
            try:
                ensure_file(ckpt_path, f"{HUB_PREFIX}/stage2_v2_{variant}.pt", args.data_repo)
            except Exception as exc:
                print(f"[resume] No remote checkpoint found ({exc}); starting fresh.", flush=True)
        if os.path.exists(ckpt_path):
            prev = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            gen.load_state_dict(prev["state_dict"])
            if "optimizer_state_dict" in prev:
                optimizer.load_state_dict(prev["optimizer_state_dict"])
            start_step = int(prev.get("steps", 0))
            history = list(prev.get("history", []))
            print(f"[resume] Resumed {variant} from step {start_step}", flush=True)

    def save_ckpt(step_now, final_evals=None, save_opt=True):
        last_ev = history[-1]
        payload = {
            "variant": variant,
            "tag": f"wmt14_fren_v2_{variant}",
            "arch": "WMT14OptionAGenerator",
            "head_mode": head_mode,
            "stage1_ckpt": f"artifacts/wmt14_fren_v2/stage1_{variant}.pt",
            "in_vocab_size": IN_VOCAB_SIZE,
            "eos_id": eos_id,
            "pad_id": pad_id,
            "levels": levels,
            "level_kinds": level_kinds,
            "sparsity": sparsity,
            "coherence_thresh": coh_thresh,
            "codebook_v": codebook_vs[0],
            "codebook_vs": codebook_vs,
            "loss_weighting": args.loss_weighting,
            "prefix_len": PREFIX_LEN,
            "n_embd": args.n_embd,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "dropout": args.dropout,
            "total_params": total_params,
            "non_emb_params": non_emb_params,
            "steps": step_now,
            "batch_size": eff_bs,
            "seed": args.seed,
            "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
            "latest_eval": last_ev,
            "final_evals": final_evals,
            "history": history,
        }
        if save_opt:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(payload, ckpt_path)
        with open(res_path, "w") as f:
            json.dump(
                {
                    "variant": variant,
                    "head_mode": head_mode,
                    "levels": levels,
                    "level_kinds": level_kinds,
                    "sparsity": sparsity,
                    "total_params_M": round(total_params / 1e6, 2),
                    "non_emb_params_M": round(non_emb_params / 1e6, 2),
                    "steps": step_now,
                    "batch_size": eff_bs,
                    "seed": args.seed,
                    "latest_eval": last_ev,
                    "final_evals": final_evals,
                    "history": history,
                },
                f,
                indent=2,
            )
        best_bleu = max(
            last_ev.get("hard", {}).get("bleu", 0.0),
            last_ev.get("soft_ema", {}).get("bleu", 0.0),
            last_ev.get("soft_all", {}).get("bleu", 0.0) if last_ev.get("soft_all") else 0.0,
            last_ev.get("hard_l0_soft", {}).get("bleu", 0.0) if last_ev.get("hard_l0_soft") else 0.0,
        )
        maybe_push(
            [
                (ckpt_path, f"{HUB_PREFIX}/stage2_v2_{variant}.pt"),
                (res_path, f"{HUB_PREFIX}/stage2_v2_{variant}_results.json"),
            ],
            args.push_repo,
            f"Update WMT14 Fr->En v2 {variant} step {step_now} (best BLEU {best_bleu:.2f})",
        )

    use_amp = device.type in ("cuda", "mps")
    n_train = train_src.shape[0]
    t0 = time.time()
    step_t0 = t0
    gen.train()

    for step in range(start_step + 1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        total_loss_val = 0.0
        total_ce_val = 0.0
        total_alpha_val = 0.0

        for _ in range(args.grad_accum):
            batch_idx = torch.randint(0, n_train, (args.micro_batch_size,))
            src = train_src[batch_idx].long().to(device, non_blocking=True)
            if args.prefix_drop_prob > 0.0:
                drop_mask = torch.rand(src.shape[0], device=device) < args.prefix_drop_prob
                if drop_mask.any():
                    src = src.clone()
                    src[drop_mask] = pad_id
                    src[drop_mask, 0] = eos_id
            pad_mask = src == pad_id
            targets = _slice_cached_targets(cached_targets, level_kinds, batch_idx, device)

            with torch.no_grad():
                ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)

            x_target = torch.cat([gen.l0_query.expand(args.micro_batch_size, -1, -1), ncm_in], dim=1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                outputs = gen(
                    src,
                    x_target,
                    targets,
                    dicts_norm,
                    prefix_pad_mask=pad_mask,
                    coherence_thresh=coh_thresh,
                )
                ce_loss = 0.0
                alpha_loss = 0.0
                for li in range(len(levels)):
                    w_li = level_ce_weights[li]
                    v_li = codebook_vs[li]
                    if level_kinds[li] == "omp":
                        logits_list, alpha_pred = outputs[li]
                        tgt_sup, tgt_alp = targets[li]
                        lv_ce = sum(
                            F.cross_entropy(
                                lk.reshape(-1, v_li), tgt_sup[..., k].reshape(-1)
                            )
                            for k, lk in enumerate(logits_list)
                        ) / float(len(logits_list))
                        ce_loss = ce_loss + w_li * lv_ce
                        alpha_loss = alpha_loss + F.mse_loss(alpha_pred.float(), tgt_alp.float())
                    else:
                        ce_loss = ce_loss + w_li * F.cross_entropy(
                            outputs[li].reshape(-1, v_li), targets[li].reshape(-1)
                        )
                loss = (ce_loss + alpha_loss) / float(args.grad_accum)

            loss.backward()
            total_loss_val += float(loss.item())
            total_ce_val += float(ce_loss.item()) / float(args.grad_accum)
            a_item = float(alpha_loss.item()) if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss)
            total_alpha_val += a_item / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
            now = time.time()
            done_steps = step - start_step
            sps = (now - step_t0) / max(done_steps, 1)
            eta_m = sps * (args.steps - step) / 60.0
            print(
                f"[v2:s2:{variant}] step {step:5d}/{args.steps} "
                f"loss={total_loss_val:.4f} ce={total_ce_val:.4f} alpha={total_alpha_val:.4f} "
                f"lr={lr:.2e} {sps:.2f}s/step ETA={eta_m:.1f}m ({now-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = min(args.eval_n, len(test_refs)) if step == args.steps else min(512, args.eval_n, len(test_refs))
            ev_hard = evaluate_v2_stage2(
                gen, frozen_s1, tok, test_src, test_tgt, test_refs, test_srcs_text,
                eos_id, pad_id, device, dicts_norm, n_eval=n_ev, batch_size=64,
                coherence_thresh=coh_thresh, soft_ema=False, soft_omp=False, compute_tf=True,
            )
            ev_soft_ema = evaluate_v2_stage2(
                gen, frozen_s1, tok, test_src, test_tgt, test_refs, test_srcs_text,
                eos_id, pad_id, device, dicts_norm, n_eval=n_ev, batch_size=64,
                coherence_thresh=coh_thresh, soft_ema=True, soft_ema_temp=1.0,
                soft_omp=False, compute_tf=False,
            )
            ev_soft_all = None
            if sparsity > 1:
                ev_soft_all = evaluate_v2_stage2(
                    gen, frozen_s1, tok, test_src, test_tgt, test_refs, test_srcs_text,
                    eos_id, pad_id, device, dicts_norm, n_eval=n_ev, batch_size=64,
                    coherence_thresh=coh_thresh, soft_ema=True, soft_ema_temp=1.0,
                    soft_omp=True, soft_omp_temp=0.5, compute_tf=False,
                )
            ev_hard_l0_soft = evaluate_v2_stage2(
                gen, frozen_s1, tok, test_src, test_tgt, test_refs, test_srcs_text,
                eos_id, pad_id, device, dicts_norm, n_eval=n_ev, batch_size=64,
                coherence_thresh=coh_thresh, soft_ema=True, soft_ema_temp=1.0,
                soft_omp=(sparsity > 1), soft_omp_temp=0.5, hard_l0=True, compute_tf=False,
            )
            entry = {
                "step": step,
                "elapsed_s": round(time.time() - t0, 1),
                "hard": ev_hard,
                "soft_ema": ev_soft_ema,
                "soft_all": ev_soft_all,
                "hard_l0_soft": ev_hard_l0_soft,
            }
            history.append(entry)
            print(
                f"  >>> NEWSTEST2014 {variant} step {step} (N={n_ev}) | "
                f"TF_acc={ev_hard['teacher_forced_code_acc']*100:.2f}% TF_mse={ev_hard['teacher_forced_rel_mse']:.4f}\n"
                f"      hard        : BLEU={ev_hard['bleu']:.2f} (lc {ev_hard['bleu_lc']:.2f}) "
                f"chrF++={ev_hard['chrf_pp']:.2f} rep={ev_hard['word_repeat_rate']*100:.1f}% {ev_hard['ms_per_sent']}ms\n"
                f"      soft_ema    : BLEU={ev_soft_ema['bleu']:.2f} (lc {ev_soft_ema['bleu_lc']:.2f}) "
                f"chrF++={ev_soft_ema['chrf_pp']:.2f} rep={ev_soft_ema['word_repeat_rate']*100:.1f}% {ev_soft_ema['ms_per_sent']}ms",
                flush=True,
            )
            if ev_soft_all is not None:
                print(
                    f"      soft_all    : BLEU={ev_soft_all['bleu']:.2f} (lc {ev_soft_all['bleu_lc']:.2f}) "
                    f"chrF++={ev_soft_all['chrf_pp']:.2f} rep={ev_soft_all['word_repeat_rate']*100:.1f}% {ev_soft_all['ms_per_sent']}ms",
                    flush=True,
                )
            print(
                f"      hardL0_soft : BLEU={ev_hard_l0_soft['bleu']:.2f} (lc {ev_hard_l0_soft['bleu_lc']:.2f}) "
                f"chrF++={ev_hard_l0_soft['chrf_pp']:.2f} rep={ev_hard_l0_soft['word_repeat_rate']*100:.1f}% {ev_hard_l0_soft['ms_per_sent']}ms",
                flush=True,
            )
            show_ev = ev_hard_l0_soft
            for sm in show_ev["samples"][:3]:
                print(
                    f"      FR : {sm['src_fr']}\n"
                    f"      REF: {sm['ref']}\n"
                    f"      OUT: {sm['pred']}",
                    flush=True,
                )
            if step < args.steps:
                save_ckpt(step, final_evals=None, save_opt=True)

    save_ckpt(args.steps, final_evals=history[-1], save_opt=False)
    print(f"[v2:s2:{variant}] ALL DONE.", flush=True)


def main():
    p = argparse.ArgumentParser(description="v2 WMT14 Fr->En Standalone NCM (Option A, L40S)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare")
    pp.add_argument("--n-train", type=int, default=4500000)
    pp.add_argument("--max-shards", type=int, default=12)
    pp.add_argument("--max-eval-raw", type=int, default=0)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--force", action="store_true")
    pp.add_argument("--push-repo", default=None)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=["k7_s4", "k11_ema", "k8_s2_v2k", "both"], default="both")
    p1.add_argument("--coherence-thresh", type=float, default=0.60)
    p1.add_argument("--steps", type=int, default=25000)
    p1.add_argument("--micro-batch-size", type=int, default=128)
    p1.add_argument("--grad-accum", type=int, default=2)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--log-every", type=int, default=1000)
    p1.add_argument("--eval-every", type=int, default=5000)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p1.add_argument("--push-repo", default=None)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=["k7_s4", "k11_ema", "k8_s2_v2k"], required=True)
    p2.add_argument("--steps", type=int, default=50000)
    p2.add_argument("--loss-weighting", choices=["level", "pos"], default="level")
    p2.add_argument("--micro-batch-size", type=int, default=128)
    p2.add_argument("--grad-accum", type=int, default=2)
    p2.add_argument("--n-layer", type=int, default=12)
    p2.add_argument("--n-embd", type=int, default=768)
    p2.add_argument("--n-head", type=int, default=12)
    p2.add_argument("--dropout", type=float, default=0.10)
    p2.add_argument("--prefix-drop-prob", type=float, default=0.10)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--log-every", type=int, default=500)
    p2.add_argument("--eval-every", type=int, default=5000)
    p2.add_argument("--eval-n", type=int, default=3003)
    p2.add_argument("--preencode-bs", type=int, default=1024)
    p2.add_argument("--max-train", type=int, default=0)
    p2.add_argument("--seed", type=int, default=0)
    p2.add_argument("--resume", action="store_true")
    p2.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p2.add_argument("--push-repo", default=None)

    args = p.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "stage1":
        cmd_stage1(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)


if __name__ == "__main__":
    main()
