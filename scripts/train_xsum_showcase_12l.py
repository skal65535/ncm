"""Train a 12-layer d=768 (~95-100M) multi-epoch XSum Stage 2 showcase pair on GPU/MPS.

Apples-to-apples comparison on identical frozen Stage 1 tokenizers and identical
204k-article XSum training data (`20,000` steps @ `bs=64` ~= 6.3 epochs):
  1. `ema_k9`:       K=9 pure EMA baseline (12L, d=768, 12 heads, dropout=0.15)
  2. `omp_s4_k5`:    K=5 (3 EMA + 2 s=4 shared-head OMP, coh=0.60, 12L, d=768, 12 heads)

Pre-encodes Stage 1 discrete targets once at startup (~30-60s on A100, ~80-270 MB CPU RAM)
so the A100 spends ~100% of training time on Stage 2 Transformer compute (~5x speedup).
Saves and pushes checkpoints at intermediate evals and final step when `--push-repo` is set.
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
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import GPT2Model, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.train_xsum import (
    LEVELS as EMA_LEVELS,
    PREFIX_LEN,
    S1_CODEBOOK_V,
    XSumNextConceptGenerator,
    encode_prefix_with_gpt2,
    evaluate_stage2 as evaluate_ema_stage2,
    load_stage1_checkpoint as load_s1_ema,
    vq_encode_targets as vq_encode_ema,
    vq_level_kinds,
    vq_targets_to_ncm_input as vq_input_ema,
)
from scripts.train_xsum_omp_s2 import (
    MultiAtomXSumGenerator,
    evaluate_stage2 as evaluate_omp_stage2,
    get_normalized_dicts,
    load_stage1_checkpoint as load_s1_omp,
    pick_device,
    vq_encode_targets as vq_encode_omp,
    vq_targets_to_ncm_input as vq_input_omp,
)


def ensure_data_and_stage1(repo_id: str) -> tuple[str, str, str, str]:
    xsum_dir = os.path.join(ROOT, "artifacts", "xsum_exp")
    ta_dir = os.path.join(ROOT, "artifacts", "track_a_omp_s2")
    os.makedirs(xsum_dir, exist_ok=True)
    os.makedirs(ta_dir, exist_ok=True)

    needed = [
        ("xsum_exp/xsum_tokens.pt", os.path.join(xsum_dir, "xsum_tokens.pt")),
        ("xsum_exp/test_samples_500.json", os.path.join(xsum_dir, "test_samples_500.json")),
        ("xsum_exp/stage1_baseline.pt", os.path.join(xsum_dir, "stage1_baseline.pt")),
        ("track_a_omp_s2/stage1_s4_k5_coh60_s0.pt", os.path.join(ta_dir, "stage1_s4_k5_coh60_s0.pt")),
    ]
    for remote_path, local_path in needed:
        if not os.path.exists(local_path):
            print(f"[fetch] downloading {repo_id}/{remote_path} -> {local_path}", flush=True)
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_path,
                local_dir=os.path.join(ROOT, "artifacts"),
            )
    return (
        os.path.join(xsum_dir, "xsum_tokens.pt"),
        os.path.join(xsum_dir, "test_samples_500.json"),
        os.path.join(xsum_dir, "stage1_baseline.pt"),
        os.path.join(ta_dir, "stage1_s4_k5_coh60_s0.pt"),
    )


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


@torch.no_grad()
def preencode_ema_targets(frozen_s1, train_sums, device, chunk_size=512):
    n = train_sums.shape[0]
    levels = list(EMA_LEVELS)
    bufs = [torch.empty((n, lv), dtype=torch.int16) for lv in levels]
    use_amp = device.type in ("cuda", "mps")
    t0 = time.time()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        s = train_sums[start:end].long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = frozen_s1.encode_z(s)
        tgts = vq_encode_ema(frozen_s1.vq, z.float())
        for li, t in enumerate(tgts):
            bufs[li][start:end] = t.cpu().to(torch.int16)
    print(f"[preencode:ema] encoded {n} summaries in {time.time()-t0:.1f}s", flush=True)
    return bufs


@torch.no_grad()
def preencode_omp_targets(frozen_s1, train_sums, device, sparsity, chunk_size=512):
    n = train_sums.shape[0]
    levels = list(frozen_s1.vq.levels)
    kinds = list(frozen_s1.vq.kinds)
    bufs = []
    for lv, kd in zip(levels, kinds):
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
        s = train_sums[start:end].long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = frozen_s1.encode_z(s)
        tgts = vq_encode_omp(frozen_s1.vq, z.float())
        for li, kd in enumerate(kinds):
            if kd == "omp":
                sup, alp = tgts[li]
                bufs[li][0][start:end] = sup.cpu().to(torch.int16)
                bufs[li][1][start:end] = alp.cpu().to(torch.float16)
            else:
                bufs[li][start:end] = tgts[li].cpu().to(torch.int16)
    print(f"[preencode:omp] encoded {n} summaries in {time.time()-t0:.1f}s", flush=True)
    return bufs


def train_ema_12l(args, data, test_refs, s1_path, gpt2, tok, device, out_dir):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    train_docs = data["train_docs"][:args.max_train] if args.max_train else data["train_docs"]
    train_sums = data["train_sums"][:args.max_train] if args.max_train else data["train_sums"]
    test_docs, test_sums = data["test_docs"], data["test_sums"]

    frozen_s1, _ = load_s1_ema(s1_path, device)
    level_kinds = vq_level_kinds(frozen_s1.vq)
    cached_targets = preencode_ema_targets(frozen_s1, train_sums, device, chunk_size=args.preencode_bs)

    gen = XSumNextConceptGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=EMA_LEVELS,
        level_kinds=level_kinds,
        codebook_v=list(frozen_s1.vq.vqvae_vocab_sizes),
        prefix_len=PREFIX_LEN,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"\n[ema_k9_12l] trainable params={n_params/1e6:.2f}M steps={args.steps} bs={args.batch_size}", flush=True)

    optimizer = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(500, max(20, args.steps // 20))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("mps", "cuda")
    n_train = train_docs.shape[0]
    t0 = time.time()
    history = []

    def save_ckpt(step_now, ev_sampled=None):
        ckpt_path = os.path.join(out_dir, "stage2_showcase12l_ema_k9.pt")
        res_path = os.path.join(out_dir, "stage2_showcase12l_ema_k9_results.json")
        torch.save({
            "variant": "baseline",
            "tag": "showcase12l_ema_k9",
            "stage1_ckpt": "artifacts/xsum_exp/stage1_baseline.pt",
            "levels": list(EMA_LEVELS),
            "level_kinds": level_kinds,
            "codebook_v": list(frozen_s1.vq.vqvae_vocab_sizes),
            "prefix_len": PREFIX_LEN,
            "n_embd": args.n_embd,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "dropout": args.dropout,
            "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
            "final_greedy": history[-1],
            "final_sampled": ev_sampled,
            "steps": step_now,
            "batch_size": args.batch_size,
            "seed": args.seed,
        }, ckpt_path)
        with open(res_path, "w") as f:
            json.dump({
                "variant": "ema_k9_12l",
                "n_params_M": round(n_params / 1e6, 2),
                "steps": step_now,
                "batch_size": args.batch_size,
                "final_greedy": history[-1],
                "final_sampled": ev_sampled,
                "history": history,
            }, f, indent=2)
        maybe_push(
            [
                (ckpt_path, "showcase_12l/stage2_showcase12l_ema_k9.pt"),
                (res_path, "showcase_12l/stage2_showcase12l_ema_k9_results.json"),
            ],
            args.push_repo,
            f"Update 12L d={args.n_embd} step {step_now} XSum showcase EMA K=9 checkpoint",
        )

    gen.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        d = train_docs[batch_idx].long().to(device, non_blocking=True)
        targets = [buf[batch_idx].long().to(device, non_blocking=True) for buf in cached_targets]

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            ncm_in = vq_input_ema(frozen_s1.vq, targets)

        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(prefix_ctx, x_target, prefix_pad_mask=pad_mask)
            loss = 0.0
            for li in range(len(EMA_LEVELS)):
                logits = outputs[li]
                tgt_idx = targets[li]
                loss = loss + F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_idx.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"[ema_k9_12l] step {step:5d}/{args.steps} loss={loss.item():.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = args.eval_n if step == args.steps else min(64, args.eval_n)
            ev = evaluate_ema_stage2(
                gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
                device, n_eval=n_ev, batch_size=32, temperature=0.0,
            )
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  >>> EMA step {step} (greedy, N={n_ev}): R1={ev['rouge1']:.2f} R2={ev['rouge2']:.2f} "
                f"RL={ev['rougeL']:.2f} TF_acc={ev['teacher_forced_code_acc']*100:.2f}% "
                f"rep={ev['word_repeat_rate']*100:.1f}%",
                flush=True,
            )
            for sm in ev["samples"][:2]:
                print(f"      REF: {sm['ref']}\n      EMA: {sm['pred']}", flush=True)
            if step < args.steps:
                save_ckpt(step, ev_sampled=None)

    ev_sampled = evaluate_ema_stage2(
        gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
        device, n_eval=args.eval_n, batch_size=32, temperature=0.7,
    )
    print(
        f"  >>> EMA final (T=0.7, N={args.eval_n}): R1={ev_sampled['rouge1']:.2f} "
        f"R2={ev_sampled['rouge2']:.2f} RL={ev_sampled['rougeL']:.2f} "
        f"rep={ev_sampled['word_repeat_rate']*100:.1f}%",
        flush=True,
    )
    save_ckpt(args.steps, ev_sampled=ev_sampled)
    del gen, frozen_s1, optimizer, cached_targets
    if device.type == "cuda":
        torch.cuda.empty_cache()


def train_omp_12l(args, data, test_refs, s1_path, gpt2, tok, device, out_dir):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    train_docs = data["train_docs"][:args.max_train] if args.max_train else data["train_docs"]
    train_sums = data["train_sums"][:args.max_train] if args.max_train else data["train_sums"]
    test_docs, test_sums = data["test_docs"], data["test_sums"]

    frozen_s1, s1_ckpt = load_s1_omp(s1_path, device)
    levels = list(frozen_s1.vq.levels)
    level_kinds = list(frozen_s1.vq.kinds)
    sparsity = int(s1_ckpt.get("sparsity", 4))
    coh_thresh = float(s1_ckpt.get("coherence_thresh", 0.60))
    clamp_nonneg = True
    dicts_norm = get_normalized_dicts(frozen_s1.vq)
    cached_targets = preencode_omp_targets(frozen_s1, train_sums, device, sparsity, chunk_size=args.preencode_bs)

    gen = MultiAtomXSumGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=level_kinds,
        codebook_v=S1_CODEBOOK_V,
        sparsity=sparsity,
        head_mode="shared_coupled",
        prefix_len=PREFIX_LEN,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(
        f"\n[omp_s4_k5_12l] trainable params={n_params/1e6:.2f}M levels={levels} "
        f"s={sparsity} coh={coh_thresh} steps={args.steps} bs={args.batch_size}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(500, max(20, args.steps // 20))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("mps", "cuda")
    n_train = train_docs.shape[0]
    t0 = time.time()
    history = []

    def save_ckpt(step_now, ev_sampled=None, ev_tail=None):
        ckpt_path = os.path.join(out_dir, "stage2_showcase12l_omp_s4_k5_shared.pt")
        res_path = os.path.join(out_dir, "stage2_showcase12l_omp_s4_k5_shared_results.json")
        torch.save({
            "tag": "showcase12l_omp_s4_k5_shared",
            "head_mode": "shared_coupled",
            "slot_ce_norm": "mean",
            "stage1_ckpt": "artifacts/track_a_omp_s2/stage1_s4_k5_coh60_s0.pt",
            "levels": levels,
            "level_kinds": level_kinds,
            "codebook_v": S1_CODEBOOK_V,
            "sparsity": sparsity,
            "pursuit": "cholesky_omp",
            "coherence_thresh": coh_thresh,
            "clamp_nonneg": clamp_nonneg,
            "prefix_len": PREFIX_LEN,
            "n_embd": args.n_embd,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "dropout": args.dropout,
            "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
            "final_greedy": history[-1],
            "final_sampled": ev_sampled,
            "final_tail_greedy": ev_tail,
            "steps": step_now,
            "batch_size": args.batch_size,
            "seed": args.seed,
        }, ckpt_path)
        with open(res_path, "w") as f:
            json.dump({
                "variant": "omp_s4_k5_shared_12l",
                "n_params_M": round(n_params / 1e6, 2),
                "steps": step_now,
                "batch_size": args.batch_size,
                "final_greedy": history[-1],
                "final_sampled": ev_sampled,
                "final_tail_greedy": ev_tail,
                "history": history,
            }, f, indent=2)
        maybe_push(
            [
                (ckpt_path, "showcase_12l/stage2_showcase12l_omp_s4_k5_shared.pt"),
                (res_path, "showcase_12l/stage2_showcase12l_omp_s4_k5_shared_results.json"),
            ],
            args.push_repo,
            f"Update 12L d={args.n_embd} step {step_now} XSum showcase OMP K=5 s=4 checkpoint",
        )

    gen.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        d = train_docs[batch_idx].long().to(device, non_blocking=True)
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
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            ncm_in = vq_input_omp(frozen_s1.vq, targets)

        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(
                prefix_ctx, x_target, targets, dicts_norm,
                prefix_pad_mask=pad_mask, coherence_thresh=coh_thresh,
            )
            ce_loss = 0.0
            alpha_loss = 0.0
            for li in range(len(levels)):
                if level_kinds[li] == "omp":
                    logits_list, alpha_pred = outputs[li]
                    tgt_sup, tgt_alp = targets[li]
                    lv_ce = 0.0
                    for k, lk in enumerate(logits_list):
                        lv_ce = lv_ce + F.cross_entropy(
                            lk.reshape(-1, S1_CODEBOOK_V), tgt_sup[..., k].reshape(-1)
                        )
                    lv_ce = lv_ce / float(len(logits_list))
                    ce_loss = ce_loss + lv_ce
                    alpha_loss = alpha_loss + F.mse_loss(alpha_pred.float(), tgt_alp.float())
                else:
                    logits = outputs[li]
                    tgt_idx = targets[li]
                    ce_loss = ce_loss + F.cross_entropy(
                        logits.reshape(-1, S1_CODEBOOK_V), tgt_idx.reshape(-1)
                    )
            loss = ce_loss + alpha_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            a_val = alpha_loss.item() if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss)
            print(
                f"[omp_s4_k5_12l] step {step:5d}/{args.steps} loss={loss.item():.4f} "
                f"ce={ce_loss.item():.4f} alpha={a_val:.4f} lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = args.eval_n if step == args.steps else min(64, args.eval_n)
            ev = evaluate_omp_stage2(
                gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
                device, dicts_norm, n_eval=n_ev, batch_size=32, temperature=0.0,
                coherence_thresh=coh_thresh, clamp_nonneg=clamp_nonneg,
                benchmark_latency=(step == args.steps),
            )
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  >>> OMP step {step} (greedy, N={n_ev}): R1={ev['rouge1']:.2f} R2={ev['rouge2']:.2f} "
                f"RL={ev['rougeL']:.2f} TF_acc={ev['teacher_forced_code_acc']*100:.2f}% "
                f"slots={ev['teacher_forced_omp_per_slot_acc']} rep={ev['word_repeat_rate']*100:.1f}%",
                flush=True,
            )
            for sm in ev["samples"][:2]:
                print(f"      REF: {sm['ref']}\n      OMP: {sm['pred']}", flush=True)
            if step < args.steps:
                save_ckpt(step, ev_sampled=None, ev_tail=None)

    ev_sampled = evaluate_omp_stage2(
        gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
        device, dicts_norm, n_eval=args.eval_n, batch_size=32, temperature=0.7,
        coherence_thresh=coh_thresh, clamp_nonneg=clamp_nonneg,
        benchmark_latency=True,
    )
    print(
        f"  >>> OMP final (T=0.7, N={args.eval_n}): R1={ev_sampled['rouge1']:.2f} "
        f"R2={ev_sampled['rouge2']:.2f} RL={ev_sampled['rougeL']:.2f} "
        f"rep={ev_sampled['word_repeat_rate']*100:.1f}%",
        flush=True,
    )
    ev_tail = evaluate_omp_stage2(
        gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
        device, dicts_norm, n_eval=args.eval_n, batch_size=32, temperature=0.7,
        coherence_thresh=coh_thresh, clamp_nonneg=clamp_nonneg,
        benchmark_latency=False, tail_temperature=0.0,
    )
    print(
        f"  >>> OMP final (T=0.7, tail=0.0, N={args.eval_n}): R1={ev_tail['rouge1']:.2f} "
        f"R2={ev_tail['rouge2']:.2f} RL={ev_tail['rougeL']:.2f} "
        f"rep={ev_tail['word_repeat_rate']*100:.1f}%",
        flush=True,
    )
    for sm in ev_tail["samples"][:3]:
        print(f"      REF: {sm['ref']}\n      OMP(tail=0): {sm['pred']}", flush=True)
    save_ckpt(args.steps, ev_sampled=ev_sampled, ev_tail=ev_tail)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["omp", "ema", "both"], default="both")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-layer", type=int, default=12)
    p.add_argument("--n-embd", type=int, default=768)
    p.add_argument("--n-head", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--eval-n", type=int, default=256)
    p.add_argument("--preencode-bs", type=int, default=512)
    p.add_argument("--max-train", type=int, default=0, help="0=full dataset; >0 for smoke tests")
    p.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p.add_argument("--push-repo", default=None)
    args = p.parse_args()

    device = pick_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"[showcase12l] device={device} variant={args.variant} L={args.n_layer} D={args.n_embd} steps={args.steps} bs={args.batch_size}", flush=True)

    tok_path, samples_path, s1_ema_path, s1_omp_path = ensure_data_and_stage1(args.data_repo)
    data = torch.load(tok_path, map_location="cpu", weights_only=True)
    with open(samples_path) as f:
        test_refs = [m["summary"] for m in json.load(f)]

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    gpt2 = GPT2Model.from_pretrained("gpt2").to(device).eval()
    for param in gpt2.parameters():
        param.requires_grad_(False)

    out_dir = os.path.join(ROOT, "artifacts", "showcase_12l")
    os.makedirs(out_dir, exist_ok=True)

    if args.variant in ("omp", "both"):
        train_omp_12l(args, data, test_refs, s1_omp_path, gpt2, tok, device, out_dir)
    if args.variant in ("ema", "both"):
        train_ema_12l(args, data, test_refs, s1_ema_path, gpt2, tok, device, out_dir)
    print("[showcase12l] ALL DONE.", flush=True)


if __name__ == "__main__":
    main()
