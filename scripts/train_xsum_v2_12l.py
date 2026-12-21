"""Track 3 Phase 1: XSum 100M 12L SNCM v2 (`k6_s2_v1k`) — Bridging the 100M XSum Gap.

Ports the exact WMT14 v3 (`k8_s2_v2k`) surgical fixes to XSum (`L=48`, 204k articles):
  1. Stage 1 regularization : fine_drop(p=0.5, min_keep=1) + pre_quant_dropout=0.20 + quant_resi(0.5)
     prevents the L0..L2 coarse collapse seen in showcase_12l (where L0..L2 hit only 6.6% acc and
     forced a -44.3 R1 cliff onto L3).
  2. Balanced K=6 scaffold  : levels=[4, 8, 14, 22, 34, 48] (T=130 vs 200 for K=9 EMA -> 1.54x fewer
     concept positions), 4 EMA (V=2048) + 2 signed Cholesky-OMP (s=2, V=1024, coh=0.60, clean_ste=True).
  3. Stage 2 pos-weighted CE: weights each level's CE loss by lv / sum(levels) so L4 (34) + L5 (48)
     receive their fair 63.1% gradient share instead of being starved by 4-pos L0.
  4. Prefix dropout (0.10)  : unlocks zero-training CFG sweeps at inference alongside soft decoding
     and CTC-style consecutive token collapse.

Matched compute budget vs. 12L K=9 EMA (100.03M, 7,500 steps @ bs=128 = 4.7 epochs, 135.9 min L40S).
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
from huggingface_hub import hf_hub_download
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Model, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sncm.training.splits import SummarySplits
from sncm.artifacts import (
    maybe_push as maybe_push,
)
from sncm.generators.xsum_v2 import (
    S1_DEC_LAYERS as S1_DEC_LAYERS,
    S1_EMBED_DIM as S1_EMBED_DIM,
    S1_FINE_DROP_MIN_KEEP as S1_FINE_DROP_MIN_KEEP,
    S1_FINE_DROP_PROB as S1_FINE_DROP_PROB,
    S1_N_HEADS as S1_N_HEADS,
    S1_PRE_QUANT_DROPOUT as S1_PRE_QUANT_DROPOUT,
    VARIANTS as VARIANTS,
    XSumV2Generator as XSumV2Generator,
    _collapse_ctc_xsum as _collapse_ctc_xsum,
    _sample_omp_v2 as _sample_omp_v2,
    _vq_step_from_emb as _vq_step_from_emb,
    build_stage1_model as build_stage1_model,
    load_stage1_v2 as load_stage1_v2,
    preencode_targets_v2 as preencode_targets_v2,
    sync_device as sync_device,
)

from sncm.generators.xsum import (
    EOS_ID,
    PAD_ID,
    PREFIX_LEN,
    SUMMARY_LEN,
    decode_summary_ids,
    encode_prefix_with_gpt2,
    vq_level_kinds,
)
from sncm.generators.multi_atom import (
    get_normalized_dicts,
    pick_device,
    text_health_metrics,
    vq_encode_targets,
    vq_step_z_hat,
    vq_targets_to_ncm_input,
)

from sncm.generators.xsum_v2 import HUB_PREFIX, ensure_xsum_data


@torch.no_grad()
def evaluate_stage1_v2(model, val_sums, device, n_eval: int = 1024, batch_size: int = 64) -> dict:
    model.eval()
    levels = list(model.vq.levels)
    kinds = vq_level_kinds(model.vq)
    n = min(n_eval, val_sums.shape[0])
    use_amp = device.type in ("cuda", "mps")

    per_level_used = [set() for _ in levels]
    per_level_correct = [0] * len(levels)
    total_content = 0
    total_ce = 0.0
    total_rel_mse = 0.0
    n_batches = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = val_sums[start:end].long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = model.encode_z(x)
        z_f = z.float()
        targets = vq_encode_targets(model.vq, z_f)

        z_hat = torch.zeros_like(z_f)
        content_mask = (x != PAD_ID) & (x != EOS_ID)
        total_content += int(content_mask.sum().item())

        for li, kd in enumerate(kinds):
            if kd == "omp":
                sup, _ = targets[li]
                per_level_used[li].update(sup.reshape(-1).cpu().tolist())
            else:
                per_level_used[li].update(targets[li].reshape(-1).cpu().tolist())
            z_hat, _ = vq_step_z_hat(model.vq, z_hat, li, targets[li])
            logits = model.decoder(z_hat)
            pred = logits.argmax(dim=-1)
            per_level_correct[li] += int(((pred == x) & content_mask).sum().item())
            if li == len(levels) - 1:
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1), ignore_index=PAD_ID)
                total_ce += float(ce.item())
                rel_mse = ((z_f - z_hat) ** 2).mean() / (z_f ** 2).mean().clamp_min(1e-8)
                total_rel_mse += float(rel_mse.item())
        n_batches += 1

    vocab_sizes = list(model.vq.vqvae_vocab_sizes)
    per_level_util = [round(len(per_level_used[i]) / float(vocab_sizes[i]), 4) for i in range(len(levels))]
    per_level_acc = [round(per_level_correct[i] / max(total_content, 1), 4) for i in range(len(levels))]
    return {
        "content_token_acc": per_level_acc[-1],
        "val_ce": round(total_ce / max(n_batches, 1), 4),
        "rel_mse": round(total_rel_mse / max(n_batches, 1), 4),
        "global_codebook_util": round(float(np.mean(per_level_util)), 4),
        "per_level_util": per_level_util,
        "per_level_content_acc": per_level_acc,
    }


def run_stage1(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    tok_path, _ = ensure_xsum_data(args.data_repo)
    data = SummarySplits.load(tok_path)
    train_sums = data.train_sums
    val_sums = data.val_sums

    hub_prefix = args.hub_prefix
    out_dir = os.path.join(ROOT, "artifacts", hub_prefix)
    os.makedirs(out_dir, exist_ok=True)

    model, common, vocab_sizes, vq_cfg = build_stage1_model(
        args.variant,
        coherence_thresh=args.coherence_thresh,
        fine_drop_prob=args.fine_drop_prob,
        pre_quant_dropout=args.pre_quant_dropout,
    )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[stage1:{args.variant}] device={device} params={n_params/1e6:.2f}M "
        f"levels={VARIANTS[args.variant]['levels']} vocab_sizes={vocab_sizes} "
        f"steps={args.steps} bs={args.batch_size}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(500, max(50, args.steps // 15))
    min_lr = args.lr * 0.1

    def get_lr(step: int) -> float:
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("cuda", "mps")
    n_train = train_sums.shape[0]
    history = []
    t0 = time.time()

    model.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_sums[idx].long().to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, vq_loss, _, _, _ = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1))
            loss = ce + vq_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            vql = float(vq_loss.item()) if isinstance(vq_loss, torch.Tensor) else float(vq_loss)
            print(
                f"[stage1:{args.variant}] step {step:5d}/{args.steps} loss={loss.item():.4f} "
                f"ce={ce.item():.4f} vq={vql:.4f} lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_stage1_v2(model, val_sums, device, n_eval=args.eval_n)
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  >>> S1 step {step}: acc={ev['content_token_acc']*100:.2f}% val_ce={ev['val_ce']:.4f} "
                f"rel_mse={ev['rel_mse']:.4f} util={ev['per_level_util']} per_lvl_acc={ev['per_level_content_acc']}",
                flush=True,
            )
            model.train()

    ckpt_path = os.path.join(out_dir, f"stage1_{args.variant}.pt")
    res_path = os.path.join(out_dir, f"stage1_{args.variant}_results.json")
    torch.save({
        "variant": args.variant,
        "common": common,
        "vocab_sizes": vocab_sizes,
        "vq_cfg": vq_cfg,
        "sparsity": VARIANTS[args.variant]["sparsity"],
        "coherence_thresh": args.coherence_thresh,
        "steps": args.steps,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "final_val": history[-1],
    }, ckpt_path)
    with open(res_path, "w") as f:
        json.dump({"variant": args.variant, "final_val": history[-1], "history": history}, f, indent=2)
    maybe_push(
        [
            (ckpt_path, f"{hub_prefix}/stage1_{args.variant}.pt"),
            (res_path, f"{hub_prefix}/stage1_{args.variant}_results.json"),
        ],
        args.push_repo,
        f"feat: upload XSum v2 Stage 1 {args.variant} ({args.steps} steps)",
    )


@torch.no_grad()
def evaluate_stage2_v2(
    gen, frozen_s1, gpt2, tok, test_docs, test_refs, device, dicts_norm,
    n_eval: int = 256, batch_size: int = 32, coherence_thresh: float = 0.60,
    soft_ema: bool = False, soft_ema_temp: float = 1.0,
    soft_omp: bool = False, soft_omp_temp: float = 0.5,
    cfg_scale: float = 0.0, gpt_lm=None, gpt_tok=None,
) -> dict:
    gen.eval()
    n = min(n_eval, test_docs.shape[0])
    use_amp = device.type in ("cuda", "mps")
    raw_preds, ctc_preds = [], []
    sync_device(device)
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        d = test_docs[start:end].long().to(device)
        B = d.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            h_pref = gen.encode_prefix(prefix_ctx)
            h_u_pref = gen.null_ctx.expand_as(h_pref) if cfg_scale > 0.0 else None

        z_hat = torch.zeros(B, SUMMARY_LEN, frozen_s1.embed_dim, device=device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        for li in range(len(gen.levels)):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_out = gen.forward_single_level_hidden(h_pref, cur_in, li, prefix_pad_mask=pad_mask)
                h_u = gen.forward_single_level_hidden(h_u_pref, cur_in, li, prefix_pad_mask=None) if h_u_pref is not None else None
            h_out = h_out.float()
            h_u = h_u.float() if h_u is not None else None
            if gen.level_kinds[li] == "omp":
                res, is_emb = _sample_omp_v2(
                    gen.level_heads[li], h_out, h_u, dicts_norm[li],
                    soft_omp=soft_omp, soft_temp=soft_omp_temp,
                    coherence_thresh=coherence_thresh, cfg_scale=cfg_scale,
                )
                z_hat, next_in = _vq_step_from_emb(frozen_s1.vq, z_hat, li, res) if is_emb else vq_step_z_hat(frozen_s1.vq, z_hat, li, res)
            else:
                logits = gen.level_heads[li](h_out).float()
                if h_u is not None and cfg_scale > 0.0:
                    logits_u = gen.level_heads[li](h_u).float()
                    logits = logits + cfg_scale * (logits - logits_u)
                if soft_ema:
                    probs = (logits / soft_ema_temp).softmax(dim=-1)
                    q_BLC = probs @ frozen_s1.vq.units[li].embedding.weight.float()
                    z_hat, next_in = _vq_step_from_emb(frozen_s1.vq, z_hat, li, q_BLC)
                else:
                    idx = logits.argmax(dim=-1)
                    z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, idx)
            if next_in is not None:
                cur_in = next_in

        ids = frozen_s1.decoder(z_hat).argmax(dim=-1).cpu()
        for row in ids:
            raw_preds.append(decode_summary_ids(tok, row))
            ctc_preds.append(_collapse_ctc_xsum(tok, row))

    sync_device(device)
    dt = time.perf_counter() - t0
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def _grade(preds: list[str]) -> dict:
        r1, r2, rl = [], [], []
        for p, r in zip(preds, test_refs[:n]):
            sc = scorer.score(r, p)
            r1.append(sc["rouge1"].fmeasure * 100.0)
            r2.append(sc["rouge2"].fmeasure * 100.0)
            rl.append(sc["rougeL"].fmeasure * 100.0)
        m = {
            "rouge1": round(float(np.mean(r1)), 2),
            "rouge2": round(float(np.mean(r2)), 2),
            "rougeL": round(float(np.mean(rl)), 2),
            **text_health_metrics(preds),
            "ms_per_sum": round(dt * 1000.0 / n, 2),
        }
        if gpt_lm is not None and gpt_tok is not None:
            tot_nll, tot_tok = 0.0, 0
            for s_i in range(0, len(preds), 32):
                chunk = [t if t.strip() else "." for t in preds[s_i : s_i + 32]]
                enc = gpt_tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=96)
                g_ids = enc["input_ids"].to(device)
                g_m = enc["attention_mask"].to(device)
                if g_ids.shape[1] < 2:
                    continue
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    g_lg = gpt_lm(input_ids=g_ids, attention_mask=g_m).logits[:, :-1, :]
                loss_t = F.cross_entropy(g_lg.float().reshape(-1, g_lg.size(-1)), g_ids[:, 1:].reshape(-1), reduction="none").view_as(g_ids[:, 1:])
                tm = g_m[:, 1:].float()
                tot_nll += float((loss_t * tm).sum().item())
                tot_tok += int(tm.sum().item())
            m["ppl_gpt2_med"] = round(math.exp(tot_nll / max(tot_tok, 1)), 2)
        return m

    return {
        "raw": _grade(raw_preds),
        "ctc": _grade(ctc_preds),
        "samples": [{"idx": i, "ref": test_refs[i], "raw": raw_preds[i], "ctc": ctc_preds[i]} for i in range(min(5, n))],
    }


def run_stage2(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    tok_path, _ = ensure_xsum_data(args.data_repo)
    data = SummarySplits.load(tok_path, conditional=True, max_train=args.max_train)

    hub_prefix = args.hub_prefix
    out_dir = os.path.join(ROOT, "artifacts", hub_prefix)
    os.makedirs(out_dir, exist_ok=True)
    s1_path = os.path.join(out_dir, f"stage1_{args.variant}.pt")
    if not os.path.exists(s1_path) and args.data_repo:
        hf_hub_download(repo_id=args.data_repo, filename=f"{hub_prefix}/stage1_{args.variant}.pt", local_dir=os.path.join(ROOT, "artifacts"))

    frozen_s1, s1_ckpt = load_stage1_v2(s1_path, device)
    levels = list(frozen_s1.vq.levels)
    level_kinds = list(frozen_s1.vq.kinds)
    vocab_sizes = list(s1_ckpt["vocab_sizes"])
    sparsity = int(s1_ckpt["sparsity"])
    coh = float(s1_ckpt.get("coherence_thresh", 0.60))
    dicts_norm = get_normalized_dicts(frozen_s1.vq)

    train_docs = data.train_docs
    train_sums = data.train_sums
    val_docs = data.val_docs
    val_sums = data.val_sums

    cached_targets = preencode_targets_v2(frozen_s1, train_sums, device, sparsity, chunk_size=args.preencode_bs)

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    val_refs = [decode_summary_ids(tok, row) for row in val_sums[: max(args.eval_n, 256)]]
    gpt2 = GPT2Model.from_pretrained("gpt2").to(device).eval()
    for p in gpt2.parameters():
        p.requires_grad_(False)

    gpt_tok = AutoTokenizer.from_pretrained("gpt2-medium")
    gpt_tok.pad_token = gpt_tok.eos_token
    gpt_lm = AutoModelForCausalLM.from_pretrained("gpt2-medium").to(device).eval()
    for p in gpt_lm.parameters():
        p.requires_grad_(False)

    gen = XSumV2Generator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=level_kinds,
        codebook_vs=vocab_sizes,
        sparsity=sparsity,
        head_mode=VARIANTS[args.variant]["head_mode"],
        prefix_len=PREFIX_LEN,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())

    # Level CE loss weighting: pos (linear in lv), sqrt (balanced coarse/fine), or equal
    if args.loss_weighting == "pos":
        tot_pos = float(sum(levels))
        lvl_weights = [float(lv) / tot_pos * len(levels) for lv in levels]
    elif args.loss_weighting == "sqrt":
        raw_w = [math.sqrt(float(lv)) for lv in levels]
        tot_w = sum(raw_w)
        lvl_weights = [w / tot_w * len(levels) for w in raw_w]
    else:
        lvl_weights = [1.0 for _ in levels]
    print(
        f"[stage2:{args.variant}] params={n_params/1e6:.2f}M levels={levels} vocab_sizes={vocab_sizes} "
        f"loss_weighting={args.loss_weighting} weights={[round(w, 2) for w in lvl_weights]} "
        f"prefix_drop={args.prefix_drop_prob} steps={args.steps} bs={args.batch_size}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(500, max(20, args.steps // 20))
    min_lr = args.lr * 0.1

    def get_lr(step: int) -> float:
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("cuda", "mps")
    n_train = train_docs.shape[0]
    history = []
    t0 = time.time()

    def save_ckpt(step_now: int, final_evals: dict | None = None):
        ckpt_path = os.path.join(out_dir, f"stage2_v2_{args.variant}.pt")
        res_path = os.path.join(out_dir, f"stage2_v2_{args.variant}_results.json")
        torch.save({
            "variant": args.variant,
            "stage1_ckpt": f"artifacts/{hub_prefix}/stage1_{args.variant}.pt",
            "levels": levels,
            "level_kinds": level_kinds,
            "codebook_vs": vocab_sizes,
            "sparsity": sparsity,
            "head_mode": VARIANTS[args.variant]["head_mode"],
            "coherence_thresh": coh,
            "loss_weighting": args.loss_weighting,
            "prefix_drop_prob": args.prefix_drop_prob,
            "prefix_len": PREFIX_LEN,
            "n_embd": args.n_embd,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "dropout": args.dropout,
            "steps": step_now,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
            "final_evals": final_evals,
        }, ckpt_path)
        with open(res_path, "w") as f:
            json.dump({
                "variant": args.variant,
                "n_params_M": round(n_params / 1e6, 2),
                "levels": levels,
                "level_kinds": level_kinds,
                "vocab_sizes": vocab_sizes,
                "sparsity": sparsity,
                "loss_weighting": args.loss_weighting,
                "steps": step_now,
                "history": history,
                "final_evals": final_evals,
            }, f, indent=2)
        maybe_push(
            [
                (ckpt_path, f"{hub_prefix}/stage2_v2_{args.variant}.pt"),
                (res_path, f"{hub_prefix}/stage2_v2_{args.variant}_results.json"),
            ],
            args.push_repo,
            f"feat: upload XSum v2 12L {args.variant} step {step_now}",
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
                targets.append((sup_b[batch_idx].long().to(device, non_blocking=True), alp_b[batch_idx].float().to(device, non_blocking=True)))
            else:
                targets.append(cached_targets[li][batch_idx].long().to(device, non_blocking=True))

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)

        drop_mask = (torch.rand(args.batch_size, device=device) < args.prefix_drop_prob) if args.prefix_drop_prob > 0.0 else None
        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask, drop_mask=drop_mask, coherence_thresh=coh)
            ce_loss = 0.0
            alpha_loss = 0.0
            for li in range(len(levels)):
                w_i = lvl_weights[li]
                v_i = vocab_sizes[li]
                if level_kinds[li] == "omp":
                    logits_list, alpha_pred = outputs[li]
                    tgt_sup, tgt_alp = targets[li]
                    lv_ce = sum(F.cross_entropy(lk.reshape(-1, v_i), tgt_sup[..., k].reshape(-1)) for k, lk in enumerate(logits_list)) / float(len(logits_list))
                    ce_loss = ce_loss + w_i * lv_ce
                    alpha_loss = alpha_loss + w_i * F.mse_loss(alpha_pred.float(), tgt_alp.float())
                else:
                    ce_loss = ce_loss + w_i * F.cross_entropy(outputs[li].reshape(-1, v_i), targets[li].reshape(-1))
            loss = ce_loss + alpha_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            a_val = float(alpha_loss.item()) if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss)
            print(
                f"[s2:{args.variant}] step {step:5d}/{args.steps} loss={loss.item():.4f} "
                f"ce={ce_loss.item():.4f} alpha={a_val:.4f} lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = args.eval_n if step == args.steps else min(128, args.eval_n)
            ev_hard = evaluate_stage2_v2(gen, frozen_s1, gpt2, tok, val_docs, val_refs, device, dicts_norm, n_eval=n_ev, coherence_thresh=coh, soft_ema=False, soft_omp=False, gpt_lm=gpt_lm, gpt_tok=gpt_tok)
            ev_soft = evaluate_stage2_v2(gen, frozen_s1, gpt2, tok, val_docs, val_refs, device, dicts_norm, n_eval=n_ev, coherence_thresh=coh, soft_ema=True, soft_ema_temp=0.85, soft_omp=True, soft_omp_temp=0.5, gpt_lm=gpt_lm, gpt_tok=gpt_tok)
            rec = {"step": step, "elapsed_s": round(time.time() - t0, 1), "hard": ev_hard, "soft_Te085_To050": ev_soft}
            history.append(rec)
            print(
                f"  >>> VAL step {step} (N={n_ev}): "
                f"HARD_raw={ev_hard['raw']['rouge1']:.2f}/{ev_hard['raw']['rouge2']:.2f}/{ev_hard['raw']['rougeL']:.2f} (PPL {ev_hard['raw']['ppl_gpt2_med']}) | "
                f"HARD_ctc={ev_hard['ctc']['rouge1']:.2f}/{ev_hard['ctc']['rouge2']:.2f}/{ev_hard['ctc']['rougeL']:.2f} (PPL {ev_hard['ctc']['ppl_gpt2_med']}) | "
                f"SOFT_ctc={ev_soft['ctc']['rouge1']:.2f}/{ev_soft['ctc']['rouge2']:.2f}/{ev_soft['ctc']['rougeL']:.2f} (PPL {ev_soft['ctc']['ppl_gpt2_med']})",
                flush=True,
            )
            if step < args.steps:
                save_ckpt(step)
            gen.train()

    # Full final evaluation sweep on VAL split (N=args.eval_n) — test split stays 100% untouched for Stage 3!
    final_evals = {}
    eval_grid = [
        ("hard", dict(soft_ema=False, soft_omp=False, cfg_scale=0.0)),
        ("soft_Te1.0_To0.5", dict(soft_ema=True, soft_ema_temp=1.0, soft_omp=True, soft_omp_temp=0.5, cfg_scale=0.0)),
        ("soft_Te0.85_To0.7", dict(soft_ema=True, soft_ema_temp=0.85, soft_omp=True, soft_omp_temp=0.7, cfg_scale=0.0)),
        ("soft_Te0.85_To0.5", dict(soft_ema=True, soft_ema_temp=0.85, soft_omp=True, soft_omp_temp=0.5, cfg_scale=0.0)),
        ("soft_Te0.70_To0.5", dict(soft_ema=True, soft_ema_temp=0.70, soft_omp=True, soft_omp_temp=0.5, cfg_scale=0.0)),
        ("soft_Te0.85_To0.5_cfg0.25", dict(soft_ema=True, soft_ema_temp=0.85, soft_omp=True, soft_omp_temp=0.5, cfg_scale=0.25)),
        ("soft_Te0.70_To0.5_cfg0.25", dict(soft_ema=True, soft_ema_temp=0.70, soft_omp=True, soft_omp_temp=0.5, cfg_scale=0.25)),
        ("hard_cfg0.25", dict(soft_ema=False, soft_omp=False, cfg_scale=0.25)),
    ]
    print(f"\n=== FINAL VAL EVAL SUITE (N={args.eval_n}) ===", flush=True)
    for name, kw in eval_grid:
        ev = evaluate_stage2_v2(gen, frozen_s1, gpt2, tok, val_docs, val_refs, device, dicts_norm, n_eval=args.eval_n, coherence_thresh=coh, gpt_lm=gpt_lm, gpt_tok=gpt_tok, **kw)
        final_evals[name] = ev
        print(
            f"  [{name:26s}] RAW={ev['raw']['rouge1']:5.2f}/{ev['raw']['rouge2']:4.2f}/{ev['raw']['rougeL']:5.2f} "
            f"(rep {ev['raw']['word_repeat_rate']*100:4.1f}% PPL {ev['raw']['ppl_gpt2_med']:5.1f}) | "
            f"CTC={ev['ctc']['rouge1']:5.2f}/{ev['ctc']['rouge2']:4.2f}/{ev['ctc']['rougeL']:5.2f} "
            f"(rep {ev['ctc']['word_repeat_rate']*100:4.1f}% PPL {ev['ctc']['ppl_gpt2_med']:5.1f})",
            flush=True,
        )
    save_ckpt(args.steps, final_evals=final_evals)
    print(f"[stage2:{args.variant}] ALL DONE in {(time.time()-t0)/60:.1f} min!", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=list(VARIANTS.keys()), default="k6_s2_v1k")
    p1.add_argument("--coherence-thresh", type=float, default=0.60)
    p1.add_argument("--fine-drop-prob", type=float, default=S1_FINE_DROP_PROB)
    p1.add_argument("--pre-quant-dropout", type=float, default=S1_PRE_QUANT_DROPOUT)
    p1.add_argument("--hub-prefix", type=str, default=HUB_PREFIX)
    p1.add_argument("--steps", type=int, default=10000)
    p1.add_argument("--batch-size", type=int, default=128)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--log-every", type=int, default=500)
    p1.add_argument("--eval-every", type=int, default=2500)
    p1.add_argument("--eval-n", type=int, default=1024)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--data-repo", type=str, default="skal65535/ncm-omp-xsum")
    p1.add_argument("--push-repo", type=str, default=None)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=list(VARIANTS.keys()), default="k6_s2_v1k")
    p2.add_argument("--steps", type=int, default=7500)
    p2.add_argument("--batch-size", type=int, default=128)
    p2.add_argument("--n-layer", type=int, default=12)
    p2.add_argument("--n-embd", type=int, default=768)
    p2.add_argument("--n-head", type=int, default=12)
    p2.add_argument("--dropout", type=float, default=0.15)
    p2.add_argument("--loss-weighting", choices=("pos", "sqrt", "equal"), default="pos")
    p2.add_argument("--hub-prefix", type=str, default=HUB_PREFIX)
    p2.add_argument("--prefix-drop-prob", type=float, default=0.10)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--log-every", type=int, default=250)
    p2.add_argument("--eval-every", type=int, default=2500)
    p2.add_argument("--eval-n", type=int, default=256)
    p2.add_argument("--preencode-bs", type=int, default=1024)
    p2.add_argument("--max-train", type=int, default=0)
    p2.add_argument("--seed", type=int, default=0)
    p2.add_argument("--data-repo", type=str, default="skal65535/ncm-omp-xsum")
    p2.add_argument("--push-repo", type=str, default=None)

    args = p.parse_args()
    if args.cmd == "stage1":
        run_stage1(args)
    else:
        run_stage2(args)


if __name__ == "__main__":
    main()
