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

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer
from transformers import GPT2Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sncm.checkpoints import (
    load_stage1_checkpoint as load_stage1_checkpoint,
)
from sncm.sampling import (
    sample_logits as sample_logits,
)
from sncm.generators.xsum import (
    EOS_ID as EOS_ID,
    IN_VOCAB_SIZE as IN_VOCAB_SIZE,
    LEVELS as LEVELS,
    PAD_ID as PAD_ID,
    PREFIX_LEN as PREFIX_LEN,
    S1_CODEBOOK_V as S1_CODEBOOK_V,
    S1_DEC_LAYERS as S1_DEC_LAYERS,
    S1_EMBED_DIM as S1_EMBED_DIM,
    S1_N_HEADS as S1_N_HEADS,
    S2_DROPOUT as S2_DROPOUT,
    S2_N_EMBD as S2_N_EMBD,
    S2_N_HEAD as S2_N_HEAD,
    S2_N_LAYER as S2_N_LAYER,
    SUMMARY_LEN as SUMMARY_LEN,
    XSumNextConceptGenerator as XSumNextConceptGenerator,
    _BlockCfg as _BlockCfg,
    build_stage1_vqvae as build_stage1_vqvae,
    decode_summary_ids as decode_summary_ids,
    encode_prefix_with_gpt2 as encode_prefix_with_gpt2,
    generate_summaries_batch as generate_summaries_batch,
    get_tokenizer as get_tokenizer,
    pick_device as pick_device,
    text_health_metrics as text_health_metrics,
    vq_encode_targets as vq_encode_targets,
    vq_level_kinds as vq_level_kinds,
    vq_step_z_hat as vq_step_z_hat,
    vq_targets_to_ncm_input as vq_targets_to_ncm_input,
)


OUT_DIR = os.path.join(ROOT, "artifacts", "xsum_exp")
DATA_DIR = os.path.join(ROOT, "data", "xsum", "hf", "data")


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
