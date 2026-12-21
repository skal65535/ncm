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

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sncm.checkpoints import (
    load_stage1_checkpoint as load_stage1_checkpoint,
)
from sncm.generators.tinystories import (
    CONTEXT_LEN as CONTEXT_LEN,
    EOS_ID as EOS_ID,
    IN_VOCAB_SIZE as IN_VOCAB_SIZE,
    LEVELS as LEVELS,
    LargeTSNextConceptGenerator as LargeTSNextConceptGenerator,
    PAD_ID as PAD_ID,
    S1_CODEBOOK_V as S1_CODEBOOK_V,
    S1_DEC_LAYERS as S1_DEC_LAYERS,
    S1_EMBED_DIM as S1_EMBED_DIM,
    S1_N_LAYERS as S1_N_LAYERS,
    S1_OMP_CODEBOOK_V as S1_OMP_CODEBOOK_V,
    S2_DROPOUT as S2_DROPOUT,
    S2_N_EMBD as S2_N_EMBD,
    S2_N_HEAD as S2_N_HEAD,
    S2_N_LAYER as S2_N_LAYER,
    TOK_DIR as TOK_DIR,
    _BlockCfg as _BlockCfg,
    build_stage1_vqvae as build_stage1_vqvae,
    decode_story_ids as decode_story_ids,
    generate_stories_batch as generate_stories_batch,
    load_bpe_tokenizer as load_bpe_tokenizer,
    pick_device as pick_device,
    sample_logits as sample_logits,
    story_health_metrics as story_health_metrics,
    vq_encode_targets as vq_encode_targets,
    vq_level_kinds as vq_level_kinds,
    vq_step_z_hat as vq_step_z_hat,
    vq_targets_to_ncm_input as vq_targets_to_ncm_input,
)


OUT_DIR = os.path.join(ROOT, "artifacts", "ts_large")
DATA_DIR = os.path.join(ROOT, "data", "tinystories", "hf", "data")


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

    variant_choices = [
        "baseline",
        "baseline_depth",
        "hybrid_signed",
        "hybrid_signed_depth",
        "hybrid_signed_omp512",
        "hybrid_signed_omp512_depth",
        "hybrid_signed_omp1024",
    ]
    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=variant_choices, required=True)
    p1.add_argument("--steps", type=int, default=5000)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--lr", type=float, default=5e-4)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--log-every", type=int, default=250)
    p1.add_argument("--eval-every", type=int, default=1000)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=variant_choices, required=True)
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
