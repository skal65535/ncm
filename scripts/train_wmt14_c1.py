"""Track C1: Causal Regime-Flip Test on WMT14 De->En (50k GPT-2 BPE + Frozen Qwen3-0.6B).

In RESULT2.md SS23, conditional WMT14 De->En with raw 8k-vocab German prefixes (no pretrained
encoder, saturated 97.7% EMA Stage 1) favored EMA (BLEU 0.25 / chrF++ 15.29 vs. hybrid
0.11 / 12.72).

Track C1 flips ONLY the two regime-boundary variables on the EXACT same WMT14 De->En corpus
(200k train, 2k val, canonical 3,003-sentence newstest2014 test split):
  1. Target English vocabulary: unsaturated 50,304 GPT-2 BPE (L=64, GPT-2 PCA-256 init)
  2. Prefix encoder: frozen pretrained multilingual Qwen/Qwen3-0.6B (d=1024, PREFIX_LEN=96)

Compares three matched variants:
  - k9_ema : K=9 [4,8,12,18,24,32,42,52,64] pure EMA baseline
  - k9_s1  : K=9 [4,8,12,18,24,32,42,52,64] 6 EMA + 3 signed OMP s=1 (clean_ste=True)
  - k6_s2  : K=6 [4,10,18,28,44,64]         3 EMA + 3 signed Cholesky-OMP s=2 (coh=0.60, coupled)

Subcommands:
  prepare : Fetch 200k WMT14 De->En train + 2k val via HTTP range-read parquet & tokenize with
            Qwen3-0.6B (German prefix) + GPT-2 BPE (English target) + canonical newstest2014.
  stage1  : Train Stage 1 VQ-VAE tokenizer on English WMT14 targets (5,000 steps).
  stage2  : Train Stage 2 conditional translator with frozen Qwen3-0.6B prefix & eval BLEU/chrF++.
"""
import argparse
import io
import json
import math
import os
import pickle
import random
import sys
import time
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import sacrebleu
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models.vqvae import VQVAE  # noqa: E402
from train_xsum_omp_s2 import (  # noqa: E402
    EOS_ID,
    IN_VOCAB_SIZE,
    PAD_ID,
    S1_CODEBOOK_V,
    S1_DEC_LAYERS,
    S1_EMBED_DIM,
    S1_N_HEADS,
    S2_DROPOUT,
    S2_N_EMBD,
    S2_N_HEAD,
    S2_N_LAYER,
    MultiAtomXSumGenerator,
    decode_summary_ids,
    evaluate_stage1,
    get_normalized_dicts,
    get_tokenizer as get_gpt2_tokenizer,
    load_stage1_checkpoint,
    pick_device,
    sample_logits,
    sync_device,
    text_health_metrics,
    vq_encode_targets,
    vq_level_kinds,
    vq_step_z_hat,
    vq_targets_to_ncm_input,
)

OUT_DIR = os.path.join(ROOT, "artifacts", "track_c", "wmt14_c1")
PCA_INIT_PATH = os.path.join(ROOT, "artifacts", "xsum_exp", "gpt2_wte_pca256.pt")

PREFIX_LEN = 96
TARGET_LEN = 64
QWEN_MODEL_ID = "Qwen/Qwen3-0.6B"
QWEN_CTX_DIM = 1024

WMT14_TRAIN_PARQUET_URL = (
    "https://huggingface.co/datasets/wmt/wmt14/resolve/refs%2Fconvert%2Fparquet/de-en/train/0000.parquet"
)
WMT14_VAL_PARQUET_URL = (
    "https://huggingface.co/datasets/wmt/wmt14/resolve/refs%2Fconvert%2Fparquet/de-en/validation/0000.parquet"
)

C1_VARIANTS = {
    "k9_ema": {
        "levels": [4, 8, 12, 18, 24, 32, 42, 52, 64],
        "kinds": ["ema"] * 9,
        "sparsity": 1,
        "head_mode": "independent",
    },
    "k9_s1": {
        "levels": [4, 8, 12, 18, 24, 32, 42, 52, 64],
        "kinds": ["ema"] * 6 + ["omp"] * 3,
        "sparsity": 1,
        "head_mode": "independent",
    },
    "k6_s2": {
        "levels": [4, 10, 18, 28, 44, 64],
        "kinds": ["ema"] * 3 + ["omp"] * 3,
        "sparsity": 2,
        "head_mode": "coupled",
    },
    "k5_s4": {
        "levels": [4, 12, 24, 42, 64],
        "kinds": ["ema"] * 3 + ["omp"] * 2,
        "sparsity": 4,
        "head_mode": "coupled",
    },
}


class _HTTPRangeFile(io.RawIOBase):
    """Minimal seekable HTTP range-read file for reading parquet row groups without full download."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def fetch_wmt14_pairs(url: str, max_pairs: int) -> tuple[list[str], list[str]]:
    """Read up to `max_pairs` (de, en) pairs from a remote HF parquet via HTTP range reads."""
    f = io.BufferedReader(_HTTPRangeFile(url), buffer_size=1024 * 1024)
    pf = pq.ParquetFile(f)
    src_de, tgt_en = [], []
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["translation"])
        for item in tbl.column("translation").to_pylist():
            de = (item.get("de") or "").strip()
            en = (item.get("en") or "").strip()
            if de and en:
                src_de.append(de)
                tgt_en.append(en)
                if len(src_de) >= max_pairs:
                    return src_de, tgt_en
    return src_de, tgt_en


def encode_qwen_prefixes(qwen_tok, texts: list[str], prefix_len: int = PREFIX_LEN) -> np.ndarray:
    pad_id = qwen_tok.pad_token_id if qwen_tok.pad_token_id is not None else qwen_tok.eos_token_id
    arr = np.full((len(texts), prefix_len), pad_id, dtype=np.int32)
    for start in range(0, len(texts), 4096):
        enc = qwen_tok(
            texts[start:start + 4096],
            add_special_tokens=False,
            truncation=True,
            max_length=prefix_len,
        )["input_ids"]
        for i, ids in enumerate(enc):
            if ids:
                arr[start + i, :len(ids)] = ids
    return arr


def encode_gpt2_targets(gpt2_tok, texts: list[str], target_len: int = TARGET_LEN) -> np.ndarray:
    arr = np.full((len(texts), target_len), PAD_ID, dtype=np.int32)
    for start in range(0, len(texts), 4096):
        enc = gpt2_tok(
            texts[start:start + 4096],
            add_special_tokens=False,
            truncation=True,
            max_length=target_len - 1,
        )["input_ids"]
        for i, ids in enumerate(enc):
            seq = ids + [EOS_ID]
            arr[start + i, :len(seq)] = seq
    return arr


def cmd_prepare(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    tok_path = os.path.join(OUT_DIR, "wmt14_c1_tokens.pt")
    if os.path.exists(tok_path) and not args.force:
        print(f"[c1:prepare] Already exists: {tok_path}", flush=True)
        return

    t0 = time.time()
    print(f"[c1:prepare] Fetching {args.n_train} WMT14 De->En train + {args.n_val} val pairs via range reads...", flush=True)
    train_de, train_en = fetch_wmt14_pairs(WMT14_TRAIN_PARQUET_URL, args.n_train)
    val_de, val_en = fetch_wmt14_pairs(WMT14_VAL_PARQUET_URL, args.n_val)
    print(f"[c1:prepare] Fetched train={len(train_de)}, val={len(val_de)} in {time.time()-t0:.1f}s", flush=True)

    with open(os.path.join(ROOT, "data", "wmt14", "sources.pickle"), "rb") as f:
        test_de = [s.strip() for s in pickle.load(f)]
    with open(os.path.join(ROOT, "data", "wmt14", "reference_translations.pickle"), "rb") as f:
        test_en = [s.strip() for s in pickle.load(f)]
    print(f"[c1:prepare] Loaded canonical newstest2014 test={len(test_de)} pairs", flush=True)

    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, local_files_only=True)
    gpt2_tok = get_gpt2_tokenizer()
    qwen_pad_id = qwen_tok.pad_token_id if qwen_tok.pad_token_id is not None else qwen_tok.eos_token_id

    print("[c1:prepare] Tokenizing German prefixes (Qwen3-0.6B) & English targets (GPT-2 50k BPE)...", flush=True)
    payload = {
        "train_src": torch.from_numpy(encode_qwen_prefixes(qwen_tok, train_de, PREFIX_LEN)),
        "train_tgt": torch.from_numpy(encode_gpt2_targets(gpt2_tok, train_en, TARGET_LEN)),
        "val_src": torch.from_numpy(encode_qwen_prefixes(qwen_tok, val_de, PREFIX_LEN)),
        "val_tgt": torch.from_numpy(encode_gpt2_targets(gpt2_tok, val_en, TARGET_LEN)),
        "test_src": torch.from_numpy(encode_qwen_prefixes(qwen_tok, test_de, PREFIX_LEN)),
        "test_tgt": torch.from_numpy(encode_gpt2_targets(gpt2_tok, test_en, TARGET_LEN)),
        "qwen_pad_id": int(qwen_pad_id),
        "qwen_eos_id": int(qwen_tok.eos_token_id),
    }
    torch.save(payload, tok_path)
    with open(os.path.join(OUT_DIR, "newstest2014_refs.json"), "w") as f:
        json.dump({"sources": test_de, "references": test_en}, f)
    print(f"[c1:prepare] Saved {tok_path} in {time.time()-t0:.1f}s total", flush=True)


def build_c1_stage1(variant: str, coherence_thresh: float = 0.60):
    spec = C1_VARIANTS[variant]
    levels = list(spec["levels"])
    kinds = list(spec["kinds"])
    sparsity = int(spec["sparsity"])

    if all(k == "ema" for k in kinds):
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.0,
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": levels},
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
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": levels},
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
        use_qk_norm=True,
    )
    vocab_sizes = [S1_CODEBOOK_V] * len(levels)
    model = VQVAE(
        **common,
        vqvae_vocab_size=vocab_sizes,
        vector_quantizer_config=OmegaConf.create(vq_cfg),
    )
    return model, common, vocab_sizes, vq_cfg


def cmd_stage1(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"[c1:stage1] variant={args.variant} steps={args.steps} bs={args.batch_size} seed={args.seed} device={device}", flush=True)
    data = torch.load(os.path.join(OUT_DIR, "wmt14_c1_tokens.pt"), map_location="cpu", weights_only=True)
    train_tgt, val_tgt = data["train_tgt"], data["val_tgt"]
    n_train = train_tgt.shape[0]

    model, common, vocab_sizes, vq_cfg = build_c1_stage1(args.variant, coherence_thresh=args.coherence_thresh)
    if os.path.exists(PCA_INIT_PATH):
        init_w = torch.load(PCA_INIT_PATH, map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.encoder.wte.weight.copy_(init_w)
            model.decoder.output_layer.weight.copy_(init_w)
        print(f"[c1:stage1] Initialized encoder.wte & decoder.output_layer from {PCA_INIT_PATH}", flush=True)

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
        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_tgt[batch_idx].long().to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, vq_loss, _, _, _ = model(x)
            recon_loss = F.cross_entropy(logits.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1))
            loss = recon_loss + vq_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"[c1:s1:{args.variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} recon={recon_loss.item():.4f} vq={vq_loss.item():.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_stage1(
                model, val_tgt, device, n_eval=1024, batch_size=64,
                compute_diagnostics=(step == args.steps),
            )
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  >>> VAL step {step}: content_acc={ev['content_token_acc']*100:.2f}% "
                f"val_ce={ev['val_ce']:.4f} rel_mse={ev['rel_mse']:.4f} "
                f"global_util={ev['global_codebook_util']*100:.1f}%",
                flush=True,
            )

    ckpt_path = os.path.join(OUT_DIR, f"stage1_{args.variant}.pt")
    torch.save({
        "variant": args.variant,
        "coherence_thresh": args.coherence_thresh,
        "common": common,
        "vqvae_vocab_size": vocab_sizes,
        "vq_cfg": vq_cfg,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "final_val": history[-1],
        "history": history,
    }, ckpt_path)
    res_path = os.path.join(OUT_DIR, f"stage1_{args.variant}_results.json")
    with open(res_path, "w") as f:
        json.dump({"variant": args.variant, "final_val": history[-1], "history": history}, f, indent=2)
    print(f"[c1:stage1] Saved {ckpt_path} & {res_path}", flush=True)


@torch.no_grad()
def encode_prefix_with_qwen(qwen, prefix_ids, qwen_pad_id, qwen_eos_id, device):
    pad_mask = (prefix_ids == qwen_pad_id)
    safe_ids = prefix_ids.masked_fill(pad_mask, qwen_eos_id)
    attn_mask = (~pad_mask).long()
    all_pad = attn_mask.sum(dim=1) == 0
    if all_pad.any():
        attn_mask[all_pad, 0] = 1
    use_amp = device.type in ("mps", "cuda")
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        h = qwen(input_ids=safe_ids, attention_mask=attn_mask).last_hidden_state
    return h.float(), pad_mask


@torch.no_grad()
def generate_translations_batch(
    gen, frozen_s1, qwen, prefix_ids, qwen_pad_id, qwen_eos_id, device, dicts_norm,
    temperature=0.0, top_p=0.9, seed=0, coherence_thresh=1.0, clamp_nonneg=True,
    tail_temperature=None,
):
    gen.eval()
    B = prefix_ids.shape[0]
    L_out = frozen_s1.vq.levels[-1]
    prefix_ids = prefix_ids.long().to(device)
    prefix_ctx, pad_mask = encode_prefix_with_qwen(qwen, prefix_ids, qwen_pad_id, qwen_eos_id, device)
    h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))

    g_cpu = torch.Generator(device=device if device.type != "mps" else "cpu")
    g_cpu.manual_seed(seed)

    z_hat = torch.zeros(B, L_out, frozen_s1.embed_dim, device=device)
    cur_in = gen.l0_query.expand(B, -1, -1)
    use_amp = device.type in ("mps", "cuda")

    for li in range(len(gen.levels)):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
        if gen.level_kinds[li] == "omp":
            sup, alp = gen.level_heads[li].sample_level(
                h_out, dicts_norm[li], temperature=temperature, top_p=top_p,
                generator=g_cpu, coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
                tail_temperature=tail_temperature,
            )
            pred = (sup, alp)
        else:
            logits = gen.level_heads[li](h_out)
            if temperature > 0.0 and device.type == "mps":
                pred = sample_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(device)
            else:
                pred = sample_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
        z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
        if next_in is not None:
            cur_in = next_in

    return frozen_s1.decoder(z_hat).argmax(dim=-1).cpu()


@torch.no_grad()
def evaluate_wmt14_stage2(
    gen, frozen_s1, qwen, gpt2_tok, eval_src, eval_tgt, eval_refs, qwen_pad_id, qwen_eos_id,
    device, dicts_norm, n_eval=512, batch_size=32, temperature=0.0, coherence_thresh=1.0,
    clamp_nonneg=True, tail_temperature=None,
):
    gen.eval()
    n_levels = len(gen.levels)
    n_tf = min(256, eval_src.shape[0])
    tf_correct, tf_total = 0, 0
    tf_rel_mse = []
    for start in range(0, n_tf, batch_size):
        src = eval_src[start:start + batch_size].long().to(device)
        tgt = eval_tgt[start:start + batch_size].long().to(device)
        z = frozen_s1.encode_z(tgt)
        targets = vq_encode_targets(frozen_s1.vq, z)
        ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
        x_target = torch.cat([gen.l0_query.expand(src.shape[0], -1, -1), ncm_in], dim=1)
        prefix_ctx, pad_mask = encode_prefix_with_qwen(qwen, src, qwen_pad_id, qwen_eos_id, device)
        outputs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask)
        z_hat_pred = torch.zeros_like(z)
        for li in range(n_levels):
            if gen.level_kinds[li] == "omp":
                logits_list, alpha_pred = outputs[li]
                tgt_sup, _ = targets[li]
                pred_slots = []
                for k, lk in enumerate(logits_list):
                    pk = lk.argmax(-1)
                    pred_slots.append(pk)
                    tf_correct += (pk == tgt_sup[..., k]).sum().item()
                    tf_total += pk.numel()
                pred_sup = torch.stack(pred_slots, dim=-1)
                alp_use = alpha_pred.float().clamp_min(0.0) if clamp_nonneg else alpha_pred.float()
                z_hat_pred, _ = vq_step_z_hat(frozen_s1.vq, z_hat_pred, li, (pred_sup, alp_use))
            else:
                pred_idx = outputs[li].argmax(-1)
                tf_correct += (pred_idx == targets[li]).sum().item()
                tf_total += pred_idx.numel()
                z_hat_pred, _ = vq_step_z_hat(frozen_s1.vq, z_hat_pred, li, pred_idx)
        tf_rel_mse.append(((z_hat_pred - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item())

    preds = []
    n_run = min(n_eval, eval_src.shape[0])
    t0 = time.time()
    for start in range(0, n_run, batch_size):
        src = eval_src[start:start + batch_size]
        gen_ids = generate_translations_batch(
            gen, frozen_s1, qwen, src, qwen_pad_id, qwen_eos_id, device, dicts_norm,
            temperature=temperature, seed=42 + start, coherence_thresh=coherence_thresh,
            clamp_nonneg=clamp_nonneg, tail_temperature=tail_temperature,
        )
        for row in gen_ids:
            preds.append(decode_summary_ids(gpt2_tok, row))
    sync_device(device)
    gen_s = time.time() - t0

    refs_sub = eval_refs[:n_run]
    bleu = sacrebleu.corpus_bleu(preds, [refs_sub]).score
    chrf = sacrebleu.corpus_chrf(preds, [refs_sub], word_order=2).score
    health = text_health_metrics(preds)
    gen.train()
    return {
        "teacher_forced_code_acc": round(tf_correct / max(tf_total, 1), 4),
        "teacher_forced_rel_mse": round(float(np.mean(tf_rel_mse)), 4),
        "bleu": round(float(bleu), 2),
        "chrf_pp": round(float(chrf), 2),
        "temperature": temperature,
        "n_eval": n_run,
        "ms_per_sent": round(1000.0 * gen_s / max(n_run, 1), 2),
        **health,
        "samples": [{"idx": i, "ref": refs_sub[i], "pred": preds[i]} for i in range(min(10, len(preds)))],
    }


def cmd_stage2(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    gpt2_tok = get_gpt2_tokenizer()
    data = torch.load(os.path.join(OUT_DIR, "wmt14_c1_tokens.pt"), map_location="cpu", weights_only=True)
    train_src, train_tgt = data["train_src"], data["train_tgt"]
    test_src, test_tgt = data["test_src"], data["test_tgt"]
    qwen_pad_id, qwen_eos_id = int(data["qwen_pad_id"]), int(data["qwen_eos_id"])
    with open(os.path.join(OUT_DIR, "newstest2014_refs.json")) as f:
        test_refs = json.load(f)["references"]

    s1_ckpt_path = os.path.join(OUT_DIR, f"stage1_{args.variant}.pt")
    frozen_s1, s1_ckpt = load_stage1_checkpoint(s1_ckpt_path, device)
    levels = list(frozen_s1.vq.levels)
    level_kinds = vq_level_kinds(frozen_s1.vq)
    sparsity = int(getattr(frozen_s1.vq, "sparsity", 1))
    head_mode = C1_VARIANTS[args.variant]["head_mode"]
    coh_thresh = float(s1_ckpt.get("coherence_thresh", 0.60))
    clamp_nonneg = (sparsity == 1)
    dicts_norm = get_normalized_dicts(frozen_s1.vq)

    print(
        f"[c1:stage2] variant={args.variant} head_mode={head_mode} levels={levels} "
        f"kinds={level_kinds} s={sparsity} steps={args.steps} bs={args.batch_size} device={device}",
        flush=True,
    )

    qwen = AutoModel.from_pretrained(
        QWEN_MODEL_ID, dtype=torch.bfloat16
    ).to(device).eval()
    for p in qwen.parameters():
        p.requires_grad_(False)

    gen = MultiAtomXSumGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=level_kinds,
        codebook_v=S1_CODEBOOK_V,
        sparsity=sparsity,
        head_mode=head_mode,
        prefix_len=PREFIX_LEN,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
        ctx_dim=QWEN_CTX_DIM,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"[c1:stage2] Generator trainable params: {n_params/1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(200, max(50, args.steps // 15))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("mps", "cuda")
    n_train = train_src.shape[0]
    t0 = time.time()
    history = []

    gen.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        src = train_src[batch_idx].long().to(device)
        tgt = train_tgt[batch_idx].long().to(device)

        with torch.no_grad():
            prefix_ctx, pad_mask = encode_prefix_with_qwen(qwen, src, qwen_pad_id, qwen_eos_id, device)
            z = frozen_s1.encode_z(tgt)
            targets = vq_encode_targets(frozen_s1.vq, z)
            ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)

        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask)
            ce_loss = 0.0
            alpha_loss = 0.0
            for li in range(len(levels)):
                if level_kinds[li] == "omp":
                    logits_list, alpha_pred = outputs[li]
                    tgt_sup, tgt_alp = targets[li]
                    lv_ce = sum(
                        F.cross_entropy(lk.reshape(-1, S1_CODEBOOK_V), tgt_sup[..., k].reshape(-1))
                        for k, lk in enumerate(logits_list)
                    ) / float(len(logits_list))
                    ce_loss = ce_loss + lv_ce
                    alpha_loss = alpha_loss + F.mse_loss(alpha_pred.float(), tgt_alp.float())
                else:
                    ce_loss = ce_loss + F.cross_entropy(
                        outputs[li].reshape(-1, S1_CODEBOOK_V), targets[li].reshape(-1)
                    )
            loss = ce_loss + alpha_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            a_val = alpha_loss.item() if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss)
            print(
                f"[c1:s2:{args.variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} alpha={a_val:.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = len(test_refs) if step == args.steps else 256
            ev_g = evaluate_wmt14_stage2(
                gen, frozen_s1, qwen, gpt2_tok, test_src, test_tgt, test_refs,
                qwen_pad_id, qwen_eos_id, device, dicts_norm, n_eval=n_ev,
                batch_size=32, temperature=0.0, coherence_thresh=coh_thresh,
                clamp_nonneg=clamp_nonneg,
            )
            ev_g["step"] = step
            ev_g["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev_g)
            print(
                f"  >>> NEWSTEST2014 step {step} (greedy, N={n_ev}): "
                f"BLEU={ev_g['bleu']:.2f} chrF++={ev_g['chrf_pp']:.2f} "
                f"TF_acc={ev_g['teacher_forced_code_acc']*100:.2f}% "
                f"H={ev_g['word_entropy_H']:.3f} rep={ev_g['word_repeat_rate']*100:.1f}% "
                f"lat={ev_g['ms_per_sent']}ms/sent",
                flush=True,
            )

    ev_s = evaluate_wmt14_stage2(
        gen, frozen_s1, qwen, gpt2_tok, test_src, test_tgt, test_refs,
        qwen_pad_id, qwen_eos_id, device, dicts_norm, n_eval=512,
        batch_size=32, temperature=0.7, coherence_thresh=coh_thresh,
        clamp_nonneg=clamp_nonneg,
    )
    print(
        f"  >>> NEWSTEST2014 final (T=0.7, N=512): "
        f"BLEU={ev_s['bleu']:.2f} chrF++={ev_s['chrf_pp']:.2f} "
        f"H={ev_s['word_entropy_H']:.3f} rep={ev_s['word_repeat_rate']*100:.1f}%",
        flush=True,
    )

    ev_s_tg = None
    if sparsity > 1:
        ev_s_tg = evaluate_wmt14_stage2(
            gen, frozen_s1, qwen, gpt2_tok, test_src, test_tgt, test_refs,
            qwen_pad_id, qwen_eos_id, device, dicts_norm, n_eval=512,
            batch_size=32, temperature=0.7, coherence_thresh=coh_thresh,
            clamp_nonneg=clamp_nonneg, tail_temperature=0.0,
        )
        print(
            f"  >>> NEWSTEST2014 final (T=0.7, tail=0.0, N=512): "
            f"BLEU={ev_s_tg['bleu']:.2f} chrF++={ev_s_tg['chrf_pp']:.2f} "
            f"H={ev_s_tg['word_entropy_H']:.3f} rep={ev_s_tg['word_repeat_rate']*100:.1f}%",
            flush=True,
        )

    ckpt_path = os.path.join(OUT_DIR, f"stage2_{args.variant}.pt")
    torch.save({
        "variant": args.variant,
        "head_mode": head_mode,
        "stage1_ckpt": s1_ckpt_path,
        "levels": levels,
        "level_kinds": level_kinds,
        "sparsity": sparsity,
        "coherence_thresh": coh_thresh,
        "clamp_nonneg": clamp_nonneg,
        "codebook_v": S1_CODEBOOK_V,
        "ctx_dim": QWEN_CTX_DIM,
        "prefix_len": PREFIX_LEN,
        "n_params": n_params,
        "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
        "final_greedy": history[-1],
        "final_sampled": ev_s,
        "final_sampled_tail_greedy": ev_s_tg,
        "history": history,
    }, ckpt_path)
    res_path = os.path.join(OUT_DIR, f"stage2_{args.variant}_results.json")
    with open(res_path, "w") as f:
        json.dump({
            "variant": args.variant,
            "head_mode": head_mode,
            "levels": levels,
            "level_kinds": level_kinds,
            "sparsity": sparsity,
            "n_params_M": round(n_params / 1e6, 3),
            "steps": args.steps,
            "seed": args.seed,
            "final_greedy": history[-1],
            "final_sampled": ev_s,
            "final_sampled_tail_greedy": ev_s_tg,
            "history": history,
        }, f, indent=2)
    print(f"[c1:stage2] Saved {ckpt_path} & {res_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Track C1: WMT14 De->En Causal Regime-Flip (50k BPE + Qwen3-0.6B)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare")
    pp.add_argument("--n-train", type=int, default=200000)
    pp.add_argument("--n-val", type=int, default=2000)
    pp.add_argument("--force", action="store_true")

    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=list(C1_VARIANTS.keys()), required=True)
    p1.add_argument("--coherence-thresh", type=float, default=0.60)
    p1.add_argument("--steps", type=int, default=5000)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--log-every", type=int, default=500)
    p1.add_argument("--eval-every", type=int, default=1000)
    p1.add_argument("--seed", type=int, default=0)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=list(C1_VARIANTS.keys()), required=True)
    p2.add_argument("--steps", type=int, default=3000)
    p2.add_argument("--batch-size", type=int, default=32)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--log-every", type=int, default=300)
    p2.add_argument("--eval-every", type=int, default=1000)
    p2.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "stage1":
        cmd_stage1(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)


if __name__ == "__main__":
    main()
