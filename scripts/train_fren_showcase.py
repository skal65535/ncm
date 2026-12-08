"""100M-Scale French->English SNCM vs. EMA Showcase on OPUS-100 (en-fr).

Apples-to-apples comparison on identical OPUS-100 Fr->En parallel data
(Helsinki-NLP/opus-100, en-fr; 50k GPT-2 BPE English target L=64 +
frozen multilingual Qwen/Qwen3-0.6B French source prefix P=96):

  - k6_s4  : K=6 [4, 8, 14, 24, 42, 64], 4 EMA + 2 signed Cholesky-OMP s=4
             (coherence_thresh=0.60, clean_ste=True, shared_coupled head)
  - k9_ema : K=9 [4, 8, 12, 18, 24, 32, 42, 52, 64], 9 EMA baseline

Both Stage 2 generators use 12L d=768 12H (~100M trainable params), upfront
Stage 1 target pre-encoding, gradient accumulation (micro_bs=64 x accum=2 =
effective bs=128 to fit comfortably in 24 GB L4 VRAM), and periodic Hub push
at every evaluation interval.

Subcommands:
  prepare : Load Helsinki-NLP/opus-100 (en-fr), filter noisy/overlong train
            pairs, tokenize with Qwen3-0.6B (Fr) + GPT-2 BPE (En), push to Hub.
  stage1  : Train Stage 1 VQ-VAE English tokenizer(s) on OPUS-100 targets.
  stage2  : Train 12L d=768 Stage 2 conditional Fr->En translator & eval
            sacrebleu BLEU / chrF++ / repetition (greedy, T=0.7, tail T=0).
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
import sacrebleu
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from omegaconf import OmegaConf
from transformers import AutoModel, AutoTokenizer, GPT2Model, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models.vqvae import VQVAE  # noqa: E402
from train_wmt14_c1 import (  # noqa: E402
    encode_prefix_with_qwen,
    evaluate_wmt14_stage2,
)
from train_xsum_omp_s2 import (  # noqa: E402
    EOS_ID,
    IN_VOCAB_SIZE,
    PAD_ID,
    S1_CODEBOOK_V,
    S1_DEC_LAYERS,
    S1_EMBED_DIM,
    S1_N_HEADS,
    MultiAtomXSumGenerator,
    evaluate_stage1,
    get_normalized_dicts,
    load_stage1_checkpoint,
    pick_device,
    vq_encode_targets,
    vq_level_kinds,
    vq_targets_to_ncm_input,
)

OUT_DIR = os.path.join(ROOT, "artifacts", "fren_showcase")
HUB_PREFIX = "fren_showcase"

PREFIX_LEN = 96
TARGET_LEN = 64
QWEN_MODEL_ID = "Qwen/Qwen3-0.6B"
QWEN_CTX_DIM = 1024

FREN_VARIANTS = {
    "k6_s4": {
        "levels": [4, 8, 14, 24, 42, 64],
        "kinds": ["ema"] * 4 + ["omp"] * 2,
        "sparsity": 4,
        "head_mode": "shared_coupled",
    },
    "k9_ema": {
        "levels": [4, 8, 12, 18, 24, 32, 42, 52, 64],
        "kinds": ["ema"] * 9,
        "sparsity": 1,
        "head_mode": "independent",
    },
}


def get_gpt2_tokenizer():
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    probe = tok("Hello world", add_special_tokens=False)["input_ids"]
    if len(probe) < 2:
        raise RuntimeError(f"GPT-2 tokenizer failed sanity probe: {probe!r}")
    return tok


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


def get_or_build_pca_init(path: str) -> torch.Tensor:
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    fallback = os.path.join(ROOT, "artifacts", "xsum_exp", "gpt2_wte_pca256.pt")
    if os.path.exists(fallback):
        return torch.load(fallback, map_location="cpu", weights_only=True)
    print("[pca_init] Computing GPT-2 WTE PCA-256 embedding init...", flush=True)
    gpt2 = GPT2Model.from_pretrained("gpt2")
    with torch.no_grad():
        wte = gpt2.wte.weight.float().cpu()
        centered = wte - wte.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        proj = centered @ vh[:S1_EMBED_DIM].T
        proj = proj / proj.std().clamp_min(1e-6) * (1.0 / math.sqrt(S1_EMBED_DIM))
        full_w = torch.zeros(IN_VOCAB_SIZE, S1_EMBED_DIM, dtype=torch.float32)
        full_w[: wte.shape[0]] = proj
        g = torch.Generator().manual_seed(0)
        full_w[wte.shape[0] :].normal_(0.0, 1.0 / math.sqrt(S1_EMBED_DIM), generator=g)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(full_w, path)
    return full_w


def _extract_pairs(ds_split, max_raw: int = 0) -> tuple[list[str], list[str]]:
    fr_list, en_list = [], []
    for i, row in enumerate(ds_split):
        if max_raw and i >= max_raw:
            break
        tr = row["translation"]
        fr = (tr.get("fr") or "").strip()
        en = (tr.get("en") or "").strip()
        if fr and en:
            fr_list.append(fr)
            en_list.append(en)
    return fr_list, en_list


def _tokenize_and_filter_train(
    qwen_tok,
    gpt2_tok,
    fr_texts: list[str],
    en_texts: list[str],
    qwen_pad_id: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Tokenize train pairs and filter noisy/overlong examples so none truncate mid-sentence."""
    kept_src: list[list[int]] = []
    kept_tgt: list[list[int]] = []
    dropped_short = 0
    dropped_long = 0
    dropped_ratio = 0

    chunk = 8192
    for start in range(0, len(fr_texts), chunk):
        fr_chunk = fr_texts[start : start + chunk]
        en_chunk = en_texts[start : start + chunk]
        fr_ids_batch = qwen_tok(fr_chunk, add_special_tokens=False, truncation=False)["input_ids"]
        en_ids_batch = gpt2_tok(en_chunk, add_special_tokens=False, truncation=False)["input_ids"]

        for fr_s, en_s, fr_ids, en_ids in zip(fr_chunk, en_chunk, fr_ids_batch, en_ids_batch):
            if len(fr_s) < 4 or len(en_s) < 4 or len(fr_ids) < 2 or len(en_ids) < 2:
                dropped_short += 1
                continue
            if len(fr_ids) > PREFIX_LEN or len(en_ids) > TARGET_LEN - 1:
                dropped_long += 1
                continue
            ratio = max(len(fr_ids), len(en_ids)) / max(min(len(fr_ids), len(en_ids)), 1)
            if ratio > 3.5:
                dropped_ratio += 1
                continue
            kept_src.append(fr_ids)
            kept_tgt.append(en_ids)

    n = len(kept_src)
    perm = np.random.default_rng(seed).permutation(n)
    src_arr = np.full((n, PREFIX_LEN), qwen_pad_id, dtype=np.int32)
    tgt_arr = np.full((n, TARGET_LEN), PAD_ID, dtype=np.int32)
    for out_i, src_i in enumerate(perm):
        f_ids = kept_src[src_i]
        e_ids = kept_tgt[src_i]
        src_arr[out_i, : len(f_ids)] = f_ids
        tgt_arr[out_i, : len(e_ids)] = e_ids
        tgt_arr[out_i, len(e_ids)] = EOS_ID

    stats = {
        "raw_pairs": len(fr_texts),
        "kept_pairs": n,
        "dropped_short": dropped_short,
        "dropped_long": dropped_long,
        "dropped_ratio": dropped_ratio,
    }
    return src_arr, tgt_arr, stats


def _tokenize_eval_split(
    qwen_tok,
    gpt2_tok,
    fr_texts: list[str],
    en_texts: list[str],
    qwen_pad_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(fr_texts)
    src_arr = np.full((n, PREFIX_LEN), qwen_pad_id, dtype=np.int32)
    tgt_arr = np.full((n, TARGET_LEN), PAD_ID, dtype=np.int32)
    for start in range(0, n, 2048):
        fr_enc = qwen_tok(
            fr_texts[start : start + 2048],
            add_special_tokens=False,
            truncation=True,
            max_length=PREFIX_LEN,
        )["input_ids"]
        en_enc = gpt2_tok(
            en_texts[start : start + 2048],
            add_special_tokens=False,
            truncation=True,
            max_length=TARGET_LEN - 1,
        )["input_ids"]
        for i, (f_ids, e_ids) in enumerate(zip(fr_enc, en_enc)):
            if f_ids:
                src_arr[start + i, : len(f_ids)] = f_ids
            seq = e_ids + [EOS_ID]
            tgt_arr[start + i, : len(seq)] = seq
    return src_arr, tgt_arr


def cmd_prepare(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    tok_path = os.path.join(OUT_DIR, "fren_tokens.pt")
    refs_path = os.path.join(OUT_DIR, "opus100_fren_refs.json")
    if os.path.exists(tok_path) and os.path.exists(refs_path) and not args.force:
        print(f"[fren:prepare] Already exists: {tok_path}", flush=True)
        return

    t0 = time.time()
    from datasets import load_dataset

    print("[fren:prepare] Loading Helsinki-NLP/opus-100 (en-fr)...", flush=True)
    ds = load_dataset("Helsinki-NLP/opus-100", "en-fr")
    tr_fr, tr_en = _extract_pairs(ds["train"], max_raw=args.max_train_raw)
    va_fr, va_en = _extract_pairs(ds["validation"], max_raw=args.max_eval_raw)
    te_fr, te_en = _extract_pairs(ds["test"], max_raw=args.max_eval_raw)
    print(
        f"[fren:prepare] Loaded raw train={len(tr_fr)} val={len(va_fr)} test={len(te_fr)} "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )

    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    q_probe = qwen_tok("Bonjour le monde", add_special_tokens=False)["input_ids"]
    if len(q_probe) < 2:
        raise RuntimeError(f"Qwen tokenizer failed sanity probe: {q_probe!r}")
    gpt2_tok = get_gpt2_tokenizer()
    qwen_pad_id = (
        qwen_tok.pad_token_id if qwen_tok.pad_token_id is not None else qwen_tok.eos_token_id
    )

    print("[fren:prepare] Filtering & tokenizing train split...", flush=True)
    train_src, train_tgt, stats = _tokenize_and_filter_train(
        qwen_tok, gpt2_tok, tr_fr, tr_en, qwen_pad_id, seed=args.seed
    )
    print(f"[fren:prepare] Train filter stats: {stats}", flush=True)
    if train_src.shape[0] == 0:
        raise RuntimeError(f"Filter kept 0 training pairs! stats={stats}")

    val_src, val_tgt = _tokenize_eval_split(qwen_tok, gpt2_tok, va_fr, va_en, qwen_pad_id)
    test_src, test_tgt = _tokenize_eval_split(qwen_tok, gpt2_tok, te_fr, te_en, qwen_pad_id)

    torch.save(
        {
            "train_src": torch.from_numpy(train_src),
            "train_tgt": torch.from_numpy(train_tgt),
            "val_src": torch.from_numpy(val_src),
            "val_tgt": torch.from_numpy(val_tgt),
            "test_src": torch.from_numpy(test_src),
            "test_tgt": torch.from_numpy(test_tgt),
            "qwen_pad_id": int(qwen_pad_id),
            "qwen_eos_id": int(qwen_tok.eos_token_id),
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
    print(f"[fren:prepare] Saved {tok_path} & {refs_path} in {time.time()-t0:.1f}s", flush=True)
    maybe_push(
        [
            (tok_path, f"{HUB_PREFIX}/fren_tokens.pt"),
            (refs_path, f"{HUB_PREFIX}/opus100_fren_refs.json"),
        ],
        args.push_repo,
        f"Upload OPUS-100 Fr->En tokenized dataset ({stats['kept_pairs']} train pairs)",
    )


def build_fren_stage1(variant: str, coherence_thresh: float = 0.60):
    spec = FREN_VARIANTS[variant]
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


def train_stage1_one(variant: str, args, device, data, pca_w: torch.Tensor):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    train_tgt = data["train_tgt"]
    val_tgt = data["val_tgt"]
    n_train = train_tgt.shape[0]
    print(
        f"\n[fren:s1:{variant}] steps={args.steps} bs={args.batch_size} "
        f"n_train={n_train} lr={args.lr} device={device}",
        flush=True,
    )

    model, common, vocab_sizes, vq_cfg = build_fren_stage1(
        variant, coherence_thresh=args.coherence_thresh
    )
    with torch.no_grad():
        model.encoder.wte.weight.copy_(pca_w)
        model.decoder.output_layer.weight.copy_(pca_w)

    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(300, max(20, args.steps // 15))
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
        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_tgt[batch_idx].long().to(device, non_blocking=True)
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
                f"[fren:s1:{variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} recon={recon_loss.item():.4f} vq={vq_loss.item():.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_stage1(
                model,
                val_tgt,
                device,
                n_eval=min(1024, val_tgt.shape[0]),
                batch_size=64,
                compute_diagnostics=(step == args.steps),
            )
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  >>> VAL {variant} step {step}: content_acc={ev['content_token_acc']*100:.2f}% "
                f"val_ce={ev['val_ce']:.4f} rel_mse={ev['rel_mse']:.4f} "
                f"util={ev['global_codebook_util']*100:.1f}%",
                flush=True,
            )

    ckpt_path = os.path.join(OUT_DIR, f"stage1_{variant}.pt")
    res_path = os.path.join(OUT_DIR, f"stage1_{variant}_results.json")
    spec = FREN_VARIANTS[variant]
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
    print(f"[fren:s1:{variant}] Saved {ckpt_path} & {res_path}", flush=True)
    maybe_push(
        [
            (ckpt_path, f"{HUB_PREFIX}/stage1_{variant}.pt"),
            (res_path, f"{HUB_PREFIX}/stage1_{variant}_results.json"),
        ],
        args.push_repo,
        f"Upload OPUS-100 Fr->En Stage 1 {variant} tokenizer ({history[-1]['content_token_acc']*100:.2f}% acc)",
    )


def cmd_stage1(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    tok_path = ensure_file(
        os.path.join(OUT_DIR, "fren_tokens.pt"),
        f"{HUB_PREFIX}/fren_tokens.pt",
        args.data_repo,
    )
    data = torch.load(tok_path, map_location="cpu", weights_only=True)
    pca_w = get_or_build_pca_init(os.path.join(OUT_DIR, "gpt2_wte_pca256.pt"))
    variants = list(FREN_VARIANTS.keys()) if args.variant == "both" else [args.variant]
    for v in variants:
        train_stage1_one(v, args, device, data, pca_w)


@torch.no_grad()
def preencode_targets(frozen_s1, train_tgt, device, level_kinds, sparsity, chunk_size=512):
    n = train_tgt.shape[0]
    levels = list(frozen_s1.vq.levels)
    bufs = []
    for lv, kd in zip(levels, level_kinds):
        if kd == "omp":
            bufs.append(
                (
                    torch.empty((n, lv, sparsity), dtype=torch.int16),
                    torch.empty((n, lv, sparsity), dtype=torch.float16),
                )
            )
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
        if (start // chunk_size) % 200 == 0 and start > 0:
            print(f"  [preencode] {end}/{n} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[preencode] Encoded {n} English targets in {time.time()-t0:.1f}s", flush=True)
    return bufs


def _slice_cached_targets(cached_targets, level_kinds, idx, device):
    out = []
    for li, kd in enumerate(level_kinds):
        if kd == "omp":
            sup_b, alp_b = cached_targets[li]
            out.append(
                (
                    sup_b[idx].long().to(device, non_blocking=True),
                    alp_b[idx].float().to(device, non_blocking=True),
                )
            )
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
    spec = FREN_VARIANTS[variant]
    head_mode = spec["head_mode"]

    tok_path = ensure_file(
        os.path.join(OUT_DIR, "fren_tokens.pt"),
        f"{HUB_PREFIX}/fren_tokens.pt",
        args.data_repo,
    )
    refs_path = ensure_file(
        os.path.join(OUT_DIR, "opus100_fren_refs.json"),
        f"{HUB_PREFIX}/opus100_fren_refs.json",
        args.data_repo,
    )
    s1_ckpt_path = ensure_file(
        os.path.join(OUT_DIR, f"stage1_{variant}.pt"),
        f"{HUB_PREFIX}/stage1_{variant}.pt",
        args.data_repo,
    )

    data = torch.load(tok_path, map_location="cpu", weights_only=True)
    train_src = data["train_src"][: args.max_train] if args.max_train else data["train_src"]
    train_tgt = data["train_tgt"][: args.max_train] if args.max_train else data["train_tgt"]
    test_src = data["test_src"]
    test_tgt = data["test_tgt"]
    qwen_pad_id = int(data["qwen_pad_id"])
    qwen_eos_id = int(data["qwen_eos_id"])
    with open(refs_path) as f:
        refs_blob = json.load(f)
    test_refs = refs_blob["test_references"]
    test_srcs_text = refs_blob["test_sources"]

    gpt2_tok = get_gpt2_tokenizer()
    frozen_s1, s1_ckpt = load_stage1_checkpoint(s1_ckpt_path, device)
    levels = list(frozen_s1.vq.levels)
    level_kinds = vq_level_kinds(frozen_s1.vq)
    sparsity = int(s1_ckpt.get("sparsity", getattr(frozen_s1.vq, "sparsity", 1)))
    coh_thresh = float(s1_ckpt.get("coherence_thresh", 0.60))
    clamp_nonneg = True
    dicts_norm = get_normalized_dicts(frozen_s1.vq)

    cached_targets = preencode_targets(
        frozen_s1, train_tgt, device, level_kinds, sparsity, chunk_size=args.preencode_bs
    )

    qwen = AutoModel.from_pretrained(QWEN_MODEL_ID, dtype=torch.bfloat16).to(device).eval()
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
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
        ctx_dim=QWEN_CTX_DIM,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    eff_bs = args.micro_batch_size * args.grad_accum
    print(
        f"\n[fren:s2:{variant}] params={n_params/1e6:.2f}M levels={levels} kinds={level_kinds} "
        f"s={sparsity} head={head_mode} steps={args.steps} eff_bs={eff_bs} "
        f"({args.micro_batch_size}x{args.grad_accum}) n_train={train_src.shape[0]} device={device}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95)
    )
    warmup = min(500, max(20, args.steps // 20))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    start_step = 0
    history = []
    ckpt_path = os.path.join(OUT_DIR, f"stage2_12l_{variant}.pt")
    res_path = os.path.join(OUT_DIR, f"stage2_12l_{variant}_results.json")

    if args.resume:
        if not os.path.exists(ckpt_path) and args.data_repo:
            try:
                ensure_file(ckpt_path, f"{HUB_PREFIX}/stage2_12l_{variant}.pt", args.data_repo)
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

    def save_ckpt(step_now, ev_sampled=None, ev_tail=None, save_opt=True):
        payload = {
            "variant": variant,
            "tag": f"fren_12l_{variant}",
            "head_mode": head_mode,
            "stage1_ckpt": f"artifacts/fren_showcase/stage1_{variant}.pt",
            "levels": levels,
            "level_kinds": level_kinds,
            "sparsity": sparsity,
            "coherence_thresh": coh_thresh,
            "clamp_nonneg": clamp_nonneg,
            "codebook_v": S1_CODEBOOK_V,
            "ctx_dim": QWEN_CTX_DIM,
            "prefix_len": PREFIX_LEN,
            "n_embd": args.n_embd,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "dropout": args.dropout,
            "n_params": n_params,
            "steps": step_now,
            "batch_size": eff_bs,
            "seed": args.seed,
            "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
            "final_greedy": history[-1],
            "final_sampled": ev_sampled,
            "final_sampled_tail_greedy": ev_tail,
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
                    "n_params_M": round(n_params / 1e6, 2),
                    "steps": step_now,
                    "batch_size": eff_bs,
                    "seed": args.seed,
                    "final_greedy": history[-1],
                    "final_sampled": ev_sampled,
                    "final_sampled_tail_greedy": ev_tail,
                    "history": history,
                },
                f,
                indent=2,
            )
        maybe_push(
            [
                (ckpt_path, f"{HUB_PREFIX}/stage2_12l_{variant}.pt"),
                (res_path, f"{HUB_PREFIX}/stage2_12l_{variant}_results.json"),
            ],
            args.push_repo,
            f"Update OPUS-100 Fr->En 12L {variant} step {step_now} (BLEU {history[-1]['bleu']:.2f}, chrF++ {history[-1]['chrf_pp']:.2f})",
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
            targets = _slice_cached_targets(cached_targets, level_kinds, batch_idx, device)

            with torch.no_grad():
                prefix_ctx, pad_mask = encode_prefix_with_qwen(
                    qwen, src, qwen_pad_id, qwen_eos_id, device
                )
                ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)

            x_target = torch.cat([gen.l0_query.expand(args.micro_batch_size, -1, -1), ncm_in], dim=1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                outputs = gen(
                    prefix_ctx,
                    x_target,
                    targets,
                    dicts_norm,
                    prefix_pad_mask=pad_mask,
                    coherence_thresh=coh_thresh,
                )
                ce_loss = 0.0
                alpha_loss = 0.0
                for li in range(len(levels)):
                    if level_kinds[li] == "omp":
                        logits_list, alpha_pred = outputs[li]
                        tgt_sup, tgt_alp = targets[li]
                        lv_ce = sum(
                            F.cross_entropy(
                                lk.reshape(-1, S1_CODEBOOK_V), tgt_sup[..., k].reshape(-1)
                            )
                            for k, lk in enumerate(logits_list)
                        ) / float(len(logits_list))
                        ce_loss = ce_loss + lv_ce
                        alpha_loss = alpha_loss + F.mse_loss(alpha_pred.float(), tgt_alp.float())
                    else:
                        ce_loss = ce_loss + F.cross_entropy(
                            outputs[li].reshape(-1, S1_CODEBOOK_V), targets[li].reshape(-1)
                        )
                loss = (ce_loss + alpha_loss) / float(args.grad_accum)

            loss.backward()
            total_loss_val += float(loss.item())
            total_ce_val += float(ce_loss.item()) / float(args.grad_accum)
            a_item = (
                float(alpha_loss.item())
                if isinstance(alpha_loss, torch.Tensor)
                else float(alpha_loss)
            )
            total_alpha_val += a_item / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
            now = time.time()
            done_steps = step - start_step
            sec_per_step = (now - step_t0) / max(done_steps, 1)
            eta_min = sec_per_step * (args.steps - step) / 60.0
            print(
                f"[fren:s2:{variant}] step {step:5d}/{args.steps} "
                f"loss={total_loss_val:.4f} ce={total_ce_val:.4f} alpha={total_alpha_val:.4f} "
                f"lr={lr:.2e} {sec_per_step:.2f}s/step ETA={eta_min:.1f}m ({now-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = min(args.eval_n, len(test_refs)) if step == args.steps else min(256, args.eval_n, len(test_refs))
            ev_g = evaluate_wmt14_stage2(
                gen,
                frozen_s1,
                qwen,
                gpt2_tok,
                test_src,
                test_tgt,
                test_refs,
                qwen_pad_id,
                qwen_eos_id,
                device,
                dicts_norm,
                n_eval=n_ev,
                batch_size=32,
                temperature=0.0,
                coherence_thresh=coh_thresh,
                clamp_nonneg=clamp_nonneg,
            )
            for sm in ev_g["samples"]:
                sm["src_fr"] = test_srcs_text[sm["idx"]]
            ev_g["step"] = step
            ev_g["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev_g)
            print(
                f"  >>> OPUS100-TEST {variant} step {step} (greedy, N={n_ev}): "
                f"BLEU={ev_g['bleu']:.2f} chrF++={ev_g['chrf_pp']:.2f} "
                f"TF_acc={ev_g['teacher_forced_code_acc']*100:.2f}% "
                f"TF_mse={ev_g['teacher_forced_rel_mse']:.4f} "
                f"rep={ev_g['word_repeat_rate']*100:.1f}% lat={ev_g['ms_per_sent']}ms/sent",
                flush=True,
            )
            for sm in ev_g["samples"][:3]:
                print(
                    f"      FR : {sm['src_fr']}\n"
                    f"      REF: {sm['ref']}\n"
                    f"      OUT: {sm['pred']}",
                    flush=True,
                )
            if step < args.steps:
                save_ckpt(step, ev_sampled=None, ev_tail=None, save_opt=True)

    n_final_s = min(args.eval_n, 512, len(test_refs))
    ev_s = evaluate_wmt14_stage2(
        gen,
        frozen_s1,
        qwen,
        gpt2_tok,
        test_src,
        test_tgt,
        test_refs,
        qwen_pad_id,
        qwen_eos_id,
        device,
        dicts_norm,
        n_eval=n_final_s,
        batch_size=32,
        temperature=0.7,
        coherence_thresh=coh_thresh,
        clamp_nonneg=clamp_nonneg,
    )
    for sm in ev_s["samples"]:
        sm["src_fr"] = test_srcs_text[sm["idx"]]
    print(
        f"  >>> OPUS100-TEST {variant} final (T=0.7, N={n_final_s}): "
        f"BLEU={ev_s['bleu']:.2f} chrF++={ev_s['chrf_pp']:.2f} "
        f"rep={ev_s['word_repeat_rate']*100:.1f}%",
        flush=True,
    )

    ev_tg = None
    if sparsity > 1:
        ev_tg = evaluate_wmt14_stage2(
            gen,
            frozen_s1,
            qwen,
            gpt2_tok,
            test_src,
            test_tgt,
            test_refs,
            qwen_pad_id,
            qwen_eos_id,
            device,
            dicts_norm,
            n_eval=n_final_s,
            batch_size=32,
            temperature=0.7,
            coherence_thresh=coh_thresh,
            clamp_nonneg=clamp_nonneg,
            tail_temperature=0.0,
        )
        for sm in ev_tg["samples"]:
            sm["src_fr"] = test_srcs_text[sm["idx"]]
        print(
            f"  >>> OPUS100-TEST {variant} final (T=0.7, tail=0.0, N={n_final_s}): "
            f"BLEU={ev_tg['bleu']:.2f} chrF++={ev_tg['chrf_pp']:.2f} "
            f"rep={ev_tg['word_repeat_rate']*100:.1f}%",
            flush=True,
        )

    # Save final inference checkpoint (omit optimizer state to keep file ~400 MB instead of ~1.2 GB)
    save_ckpt(args.steps, ev_sampled=ev_s, ev_tail=ev_tg, save_opt=False)
    print(f"[fren:s2:{variant}] ALL DONE.", flush=True)


def main():
    p = argparse.ArgumentParser(description="100M Fr->En SNCM vs. EMA Showcase (OPUS-100 en-fr)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare")
    pp.add_argument("--max-train-raw", type=int, default=0, help="0=all 1M pairs; >0 for smoke tests")
    pp.add_argument("--max-eval-raw", type=int, default=0, help="0=all 2k pairs; >0 for smoke tests")
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--force", action="store_true")
    pp.add_argument("--push-repo", default=None)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=["k6_s4", "k9_ema", "both"], default="both")
    p1.add_argument("--coherence-thresh", type=float, default=0.60)
    p1.add_argument("--steps", type=int, default=5000)
    p1.add_argument("--batch-size", type=int, default=128)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--log-every", type=int, default=500)
    p1.add_argument("--eval-every", type=int, default=1000)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p1.add_argument("--push-repo", default=None)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=["k6_s4", "k9_ema"], required=True)
    p2.add_argument("--steps", type=int, default=15000)
    p2.add_argument("--micro-batch-size", type=int, default=64)
    p2.add_argument("--grad-accum", type=int, default=2)
    p2.add_argument("--n-layer", type=int, default=12)
    p2.add_argument("--n-embd", type=int, default=768)
    p2.add_argument("--n-head", type=int, default=12)
    p2.add_argument("--dropout", type=float, default=0.10)
    p2.add_argument("--lr", type=float, default=3e-4)
    p2.add_argument("--log-every", type=int, default=500)
    p2.add_argument("--eval-every", type=int, default=3000)
    p2.add_argument("--eval-n", type=int, default=1000)
    p2.add_argument("--preencode-bs", type=int, default=512)
    p2.add_argument("--max-train", type=int, default=0, help="0=all pairs; >0 for smoke tests")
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
