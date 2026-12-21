"""Track A: Multi-atom (s > 1) Signed Hybrid OMP on Large XSum (MPS).

Compares multi-atom Stage 1 pursuit formulations and intra-level coupled Stage 2
micro-heads against the locked XSum baselines in RESULT3.md Section 1:
  - A0a : 6 EMA + 3 signed Cholesky-OMP (s=2, coherence_thresh=0.60, clean_ste=True)
  - A0b : 6 EMA + 3 Non-Negative Sequential Greedy MP (s=2, pursuit="nn_mp", clean_ste=True)
  - A1  : Intra-level coupled Stage 2 micro-head vs. independent-head control (K=9)
  - A2  : Depth-reduced K=6 schedule ([4, 8, 14, 22, 34, 48], 3 EMA + 3 OMP s=2/3)

Reuses the cached tokenized XSum dataset and GPT-2 PCA-256 embedding init from
`artifacts/xsum_exp/`, writing all Track A checkpoints and logs to
`artifacts/track_a_omp_s2/`.
"""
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
from sncm.generators.multi_atom import (
    CoupledMultiAtomHead as CoupledMultiAtomHead,
    EOS_ID as EOS_ID,
    IN_VOCAB_SIZE as IN_VOCAB_SIZE,
    IndependentMultiAtomHead as IndependentMultiAtomHead,
    MultiAtomXSumGenerator as MultiAtomXSumGenerator,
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
    SCHEDULES as SCHEDULES,
    SUMMARY_LEN as SUMMARY_LEN,
    SharedCoupledMultiAtomHead as SharedCoupledMultiAtomHead,
    _BlockCfg as _BlockCfg,
    build_stage1_vqvae as build_stage1_vqvae,
    decode_summary_ids as decode_summary_ids,
    encode_prefix_with_gpt2 as encode_prefix_with_gpt2,
    generate_summaries_batch as generate_summaries_batch,
    get_normalized_dicts as get_normalized_dicts,
    get_tokenizer as get_tokenizer,
    pick_device as pick_device,
    reconstruct_teacher_forced_z_hat as reconstruct_teacher_forced_z_hat,
    sync_device as sync_device,
    text_health_metrics as text_health_metrics,
    vq_encode_targets as vq_encode_targets,
    vq_level_kinds as vq_level_kinds,
    vq_step_z_hat as vq_step_z_hat,
    vq_targets_to_ncm_input as vq_targets_to_ncm_input,
)


BASE_DATA_DIR = os.path.join(ROOT, "artifacts", "xsum_exp")
OUT_DIR = os.path.join(ROOT, "artifacts", "track_a_omp_s2")


# ---------------------------------------------------------------------------
# Stage 1: Multi-Atom Hybrid VQ-VAE Builder & Rich Diagnostics
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_stage1(model, val_sums, device, n_eval=1024, batch_size=64, compute_diagnostics=False):
    model.eval()
    levels = list(model.vq.levels)
    kinds = vq_level_kinds(model.vq)
    for i in range(len(levels)):
        getattr(model.vq, f"codebook_hit_{i}").zero_()

    sub = val_sums[:n_eval].long()
    all_correct, all_total = 0, 0
    nonpad_correct, nonpad_total = 0, 0
    ce_sum, n_batches = 0.0, 0
    rel_mse_list = []
    per_level_nonpad_correct = [0] * len(levels)

    # Multi-atom OMP conditioning stats per OMP level
    omp_stats = {}
    for li, k in enumerate(kinds):
        if k == "omp":
            omp_stats[li] = {
                "neg_alpha_hits": 0,
                "alpha_total": 0,
                "alpha_vals": [],
                "gram_cos_vals": [],
            }

    for start in range(0, sub.shape[0], batch_size):
        x = sub[start:start + batch_size].to(device)
        z = model.encode_z(x)
        targets = vq_encode_targets(model.vq, z)

        z_hat = torch.zeros_like(z)
        for li in range(len(levels)):
            z_hat, _ = vq_step_z_hat(model.vq, z_hat, li, targets[li])
            if kinds[li] == "ema":
                getattr(model.vq, f"codebook_hit_{li}")[targets[li].reshape(-1)] = 1
            else:
                sup, alp = targets[li]
                getattr(model.vq, f"codebook_hit_{li}")[sup.reshape(-1)] = 1
                st = omp_stats[li]
                st["neg_alpha_hits"] += (alp < -1e-6).sum().item()
                st["alpha_total"] += alp.numel()
                st["alpha_vals"].append(alp.detach().cpu())
                if sup.shape[-1] >= 2:
                    D = F.normalize(model.vq.units[li].dictionary.detach().float(), p=2, dim=-1)
                    D_S = D[sup]  # (B, lv, s, d)
                    s_dim = sup.shape[-1]
                    G = torch.matmul(D_S, D_S.transpose(-1, -2)).abs()  # (B, lv, s, s)
                    tri_i, tri_j = torch.triu_indices(s_dim, s_dim, offset=1, device=G.device)
                    off_cos = G[..., tri_i, tri_j].cpu()
                    st["gram_cos_vals"].append(off_cos)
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

    omp_summary = {}
    for li, st in omp_stats.items():
        all_alp = torch.cat([a.reshape(-1, a.shape[-1]) for a in st["alpha_vals"]], dim=0).float()
        entry = {
            "neg_alpha_frac": round(st["neg_alpha_hits"] / max(st["alpha_total"], 1), 6),
            "neg_alpha_frac_per_slot": [
                round(float((all_alp[:, k] < -1e-6).float().mean().item()), 6)
                for k in range(all_alp.shape[-1])
            ],
            "alpha_mean_per_slot": [round(float(v), 4) for v in all_alp.mean(dim=0).tolist()],
            "alpha_abs_mean_per_slot": [round(float(v), 4) for v in all_alp.abs().mean(dim=0).tolist()],
            "alpha_p99_abs": round(float(torch.quantile(all_alp.abs().reshape(-1), 0.99).item()), 4),
            "alpha_min": round(float(all_alp.min().item()), 4),
        }
        if all_alp.shape[-1] >= 2:
            s0 = float(all_alp[:, 0].abs().mean().item())
            s1 = float(all_alp[:, 1].abs().mean().item())
            entry["slot1_to_slot0_ratio"] = round(s1 / max(s0, 1e-8), 4)
        if st["gram_cos_vals"]:
            gcos = torch.cat([g.reshape(-1) for g in st["gram_cos_vals"]], dim=0)
            entry["gram_abs_cos_mean"] = round(float(gcos.mean().item()), 4)
            entry["gram_abs_cos_p95"] = round(float(torch.quantile(gcos, 0.95).item()), 4)
            entry["gram_abs_cos_max"] = round(float(gcos.max().item()), 4)
        omp_summary[f"L{li}"] = entry

    out = {
        "all_token_acc": all_correct / max(all_total, 1),
        "content_token_acc": nonpad_correct / max(nonpad_total, 1),
        "val_ce": ce_sum / max(n_batches, 1),
        "rel_mse": float(np.mean(rel_mse_list)),
        "global_codebook_util": global_util,
        "per_level_util": [round(u, 4) for u in per_level_util],
        "per_level_content_acc": [round(c / max(nonpad_total, 1), 4) for c in per_level_nonpad_correct],
        "omp_conditioning": omp_summary,
    }

    if compute_diagnostics:
        # 1. Single-code perturbation flip rate (same metric as scripts/train_xsum.py)
        g = torch.Generator(device="cpu").manual_seed(123)
        sub_f = val_sums[:256].long().to(device)
        z_f = model.encode_z(sub_f)
        targets_f = vq_encode_targets(model.vq, z_f)
        z_hat_base = torch.zeros_like(z_f)
        for li in range(len(levels)):
            z_hat_base, _ = vq_step_z_hat(model.vq, z_hat_base, li, targets_f[li])
        base_preds = model.decoder(z_hat_base).argmax(-1)
        nonpad_mask = (sub_f != PAD_ID)
        flip_rates = []
        for target_li in range(len(levels)):
            B = sub_f.shape[0]
            lv = levels[target_li]
            pos_idx = torch.randint(0, lv, (B,), generator=g).to(device)
            rand_code = torch.randint(0, model.vq.vqvae_vocab_sizes[target_li], (B,), generator=g).to(device)
            z_hat_p = torch.zeros_like(z_f)
            for li in range(len(levels)):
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

        # 2. Input-noise selection flip & swap rate at eps=0.05 on each level's actual residual
        z_rest = z_f.clone()
        noise_flip = {}
        g_noise = torch.Generator(device="cpu").manual_seed(456)
        for li, lv in enumerate(levels):
            flat_in = model.vq._downsample(z_rest, lv) if li != len(levels) - 1 else z_rest
            std = flat_in.std().clamp_min(1e-6)
            eps_noise = torch.randn(flat_in.shape, generator=g_noise).to(device) * (0.05 * std)
            if kinds[li] == "ema":
                if hasattr(model.vq, "units"):
                    q_clean, idx_clean = model.vq.units[li](flat_in, training=False)
                    _, idx_noisy = model.vq.units[li](flat_in + eps_noise, training=False)
                else:
                    idx_clean = targets_f[li]
                    d_n = model.vq._distances((flat_in + eps_noise).reshape(-1, flat_in.shape[-1]), model.vq.embeddings[li].weight, li)
                    idx_noisy = d_n.argmin(dim=1).view_as(idx_clean)
                    q_clean = model.vq.embeddings[li](idx_clean)
                noise_flip[f"L{li}"] = {
                    "kind": "ema",
                    "flip_rate": round(float((idx_noisy != idx_clean).float().mean().item()), 4),
                }
            else:
                unit = model.vq.units[li]
                q_clean, sup_clean, _ = unit(flat_in)
                _, sup_noisy, _ = unit(flat_in + eps_noise)
                s = sup_clean.shape[-1]
                slot_flips = [
                    round(float((sup_noisy[..., k] != sup_clean[..., k]).float().mean().item()), 4)
                    for k in range(s)
                ]
                entry = {"kind": "omp", "slot_flip_rates": slot_flips}
                if s >= 2:
                    # Order-swap: new slot 0 equals old slot 1
                    swap_01 = (sup_noisy[..., 0] == sup_clean[..., 1]).float().mean().item()
                    # Generalized unordered support match across all s slots
                    per_slot_in = [
                        (sup_noisy[..., k:k + 1] == sup_clean).any(dim=-1)
                        for k in range(s)
                    ]
                    in_stack = torch.stack(per_slot_in, dim=-1)  # (B, lv, s)
                    set_exact = in_stack.all(dim=-1).float().mean().item()
                    mean_overlap = in_stack.float().mean().item()
                    entry["order_swap_01_rate"] = round(float(swap_01), 4)
                    entry["unordered_set_flip_rate"] = round(float(1.0 - set_exact), 4)
                    entry["mean_support_overlap"] = round(float(mean_overlap), 4)
                noise_flip[f"L{li}"] = entry

            q_full = model.vq._upsample(q_clean, z_f.shape[1]) if (hasattr(model.vq, "units") and li != len(levels) - 1) else (
                model.vq._up_to_full(q_clean, li, z_f.shape[1]) if (not hasattr(model.vq, "units") and li != len(levels) - 1) else q_clean
            )
            q_full = model.vq._apply_quant_resi(q_full, li)
            z_rest = z_rest - q_full
        out["input_noise_flip_eps005"] = noise_flip

    model.train()
    return out


def cmd_stage1(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(
        f"[stage1] tag={args.tag} schedule={args.schedule} s={args.sparsity} "
        f"pursuit={args.pursuit} coh={args.coherence_thresh} clean_ste={args.clean_ste} "
        f"steps={args.steps} bs={args.batch_size} seed={args.seed} device={device}",
        flush=True,
    )
    data = torch.load(os.path.join(BASE_DATA_DIR, "xsum_tokens.pt"), map_location="cpu", weights_only=True)
    train_sums = data["train_sums"]
    val_sums = data["val_sums"]
    n_train = train_sums.shape[0]

    model, common, vocab_sizes, vq_cfg = build_stage1_vqvae(
        schedule=args.schedule,
        sparsity=args.sparsity,
        pursuit=args.pursuit,
        coherence_thresh=args.coherence_thresh,
        restart_threshold=args.restart_threshold,
        clean_ste=args.clean_ste,
    )

    pca_path = os.path.join(BASE_DATA_DIR, "gpt2_wte_pca256.pt")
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

        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_sums[batch_idx].long().to(device)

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
                f"[stage1:{args.tag}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} recon={recon_loss.item():.4f} vq={vq_loss.item():.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_stage1(
                model, val_sums, device, n_eval=1024, batch_size=64,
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
            if step == args.steps:
                print(f"  >>> OMP conditioning: {json.dumps(ev['omp_conditioning'])}", flush=True)
                print(f"  >>> Noise flip (eps=0.05): {json.dumps(ev['input_noise_flip_eps005'])}", flush=True)

    ckpt_path = os.path.join(OUT_DIR, f"stage1_{args.tag}.pt")
    torch.save({
        "tag": args.tag,
        "schedule": args.schedule,
        "sparsity": args.sparsity,
        "pursuit": args.pursuit,
        "coherence_thresh": args.coherence_thresh,
        "common": common,
        "vqvae_vocab_size": vocab_sizes,
        "vq_cfg": vq_cfg,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "final_val": history[-1],
        "history": history,
    }, ckpt_path)
    res_path = os.path.join(OUT_DIR, f"stage1_{args.tag}_results.json")
    with open(res_path, "w") as f:
        json.dump({
            "tag": args.tag,
            "schedule": args.schedule,
            "sparsity": args.sparsity,
            "pursuit": args.pursuit,
            "coherence_thresh": args.coherence_thresh,
            "clean_ste": args.clean_ste,
            "seed": args.seed,
            "steps": args.steps,
            "final_val": history[-1],
            "history": history,
        }, f, indent=2)
    print(f"[stage1] Saved checkpoint to {ckpt_path} and results to {res_path}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Multi-Atom Conditional Next-Concept Generator (Coupled vs Independent)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_stage2(
    gen, frozen_s1, gpt2, tok, eval_docs, eval_sums, eval_refs, device, dicts_norm,
    n_eval=256, batch_size=32, temperature=0.0, coherence_thresh=1.0, clamp_nonneg=True,
    benchmark_latency=False, tail_temperature=None,
):
    gen.eval()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    n_levels = len(gen.levels)

    tf_correct, tf_total = 0, 0
    tf_rel_mse = []
    per_lv_correct = [0] * n_levels
    per_lv_total = [0] * n_levels
    per_slot_correct = [0] * gen.sparsity
    per_slot_total = [0] * gen.sparsity

    for start in range(0, min(n_eval, eval_docs.shape[0]), batch_size):
        d = eval_docs[start:start + batch_size].long().to(device)
        s = eval_sums[start:start + batch_size].long().to(device)
        z = frozen_s1.encode_z(s)
        targets = vq_encode_targets(frozen_s1.vq, z)
        ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
        x_target = torch.cat([gen.l0_query.expand(d.shape[0], -1, -1), ncm_in], dim=1)
        prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
        outputs, h_levels = gen(
            prefix_ctx, x_target, targets, dicts_norm,
            prefix_pad_mask=pad_mask, coherence_thresh=coherence_thresh, return_hidden=True,
        )

        for li in range(n_levels):
            if gen.level_kinds[li] == "omp":
                logits_list, _ = outputs[li]
                tgt_sup, _ = targets[li]
                c = 0
                n = 0
                for k, lk in enumerate(logits_list):
                    pk = lk.argmax(-1)
                    ck = (pk == tgt_sup[..., k]).sum().item()
                    nk = pk.numel()
                    per_slot_correct[k] += ck
                    per_slot_total[k] += nk
                    c += ck
                    n += nk
            else:
                logits = outputs[li]
                tgt_idx = targets[li]
                pred_idx = logits.argmax(-1)
                c = (pred_idx == tgt_idx).sum().item()
                n = pred_idx.numel()
            per_lv_correct[li] += c
            per_lv_total[li] += n
            tf_correct += c
            tf_total += n
        z_hat_pred = reconstruct_teacher_forced_z_hat(
            gen, frozen_s1.vq, h_levels, outputs, dicts_norm,
            coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
        )
        tf_rel_mse.append(((z_hat_pred - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item())

    # Free-running generation + optional latency timing
    if benchmark_latency:
        # 1 warmup batch
        _ = generate_summaries_batch(
            gen, frozen_s1, gpt2, eval_docs[:batch_size], device, dicts_norm,
            temperature=temperature, seed=999, coherence_thresh=coherence_thresh,
            clamp_nonneg=clamp_nonneg,
        )
        sync_device(device)
        t_gen0 = time.time()

    preds_text = []
    for start in range(0, n_eval, batch_size):
        d = eval_docs[start:start + batch_size]
        gen_ids = generate_summaries_batch(
            gen, frozen_s1, gpt2, d, device, dicts_norm,
            temperature=temperature, seed=42 + start,
            coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
            tail_temperature=tail_temperature,
        )
        for row in gen_ids:
            preds_text.append(decode_summary_ids(tok, row))

    latency_info = {}
    if benchmark_latency:
        sync_device(device)
        gen_s = time.time() - t_gen0
        latency_info = {
            "gen_total_s": round(gen_s, 3),
            "ms_per_summary": round(1000.0 * gen_s / max(n_eval, 1), 2),
            "summaries_per_sec": round(n_eval / max(gen_s, 1e-6), 2),
        }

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
        "teacher_forced_omp_per_slot_acc": [
            round(c / max(t, 1), 4) for c, t in zip(per_slot_correct, per_slot_total)
        ],
        "teacher_forced_rel_mse": round(float(np.mean(tf_rel_mse)), 4),
        "rouge1": round(float(np.mean(r1)), 2),
        "rouge2": round(float(np.mean(r2)), 2),
        "rougeL": round(float(np.mean(rL)), 2),
        "temperature": temperature,
        "n_eval": n_eval,
        **health,
        **latency_info,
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

    tok = get_tokenizer()
    data = torch.load(os.path.join(BASE_DATA_DIR, "xsum_tokens.pt"), map_location="cpu", weights_only=True)
    train_docs, train_sums = data["train_docs"], data["train_sums"]
    test_docs, test_sums = data["test_docs"], data["test_sums"]
    with open(os.path.join(BASE_DATA_DIR, "test_samples_500.json")) as f:
        test_meta = json.load(f)
    test_refs = [m["summary"] for m in test_meta]

    frozen_s1, s1_ckpt = load_stage1_checkpoint(args.s1_ckpt, device)
    levels = list(frozen_s1.vq.levels)
    level_kinds = vq_level_kinds(frozen_s1.vq)
    sparsity = int(getattr(frozen_s1.vq, "sparsity", 1))
    pursuit = s1_ckpt.get("pursuit", s1_ckpt.get("vq_cfg", {}).get("pursuit", "cholesky_omp"))
    coh_thresh = float(s1_ckpt.get("coherence_thresh", s1_ckpt.get("vq_cfg", {}).get("coherence_thresh", 1.0)))
    clamp_nonneg = (pursuit == "nn_mp") or (sparsity == 1)
    dicts_norm = get_normalized_dicts(frozen_s1.vq)

    print(
        f"[stage2] tag={args.tag} head_mode={args.head_mode} s1={args.s1_ckpt} "
        f"levels={levels} kinds={level_kinds} s={sparsity} pursuit={pursuit} "
        f"coh={coh_thresh} clamp_nonneg={clamp_nonneg} steps={args.steps} bs={args.batch_size} "
        f"seed={args.seed} device={device}",
        flush=True,
    )

    gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(device).eval()
    for p in gpt2.parameters():
        p.requires_grad_(False)

    gen = MultiAtomXSumGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=level_kinds,
        codebook_v=S1_CODEBOOK_V,
        sparsity=sparsity,
        head_mode=args.head_mode,
        prefix_len=PREFIX_LEN,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"[stage2] MultiAtomXSumGenerator trainable params: {n_params/1e6:.2f}M", flush=True)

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
                    if args.slot_ce_norm == "mean":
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
                f"[stage2:{args.tag}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} alpha={a_val:.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = 256 if step == args.steps else 64
            ev_greedy = evaluate_stage2(
                gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
                device, dicts_norm, n_eval=n_ev, batch_size=32, temperature=0.0,
                coherence_thresh=coh_thresh, clamp_nonneg=clamp_nonneg,
                benchmark_latency=(step == args.steps),
            )
            ev_greedy["step"] = step
            ev_greedy["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev_greedy)
            print(
                f"  >>> TEST step {step} (greedy, N={n_ev}): "
                f"R1={ev_greedy['rouge1']:.2f} R2={ev_greedy['rouge2']:.2f} RL={ev_greedy['rougeL']:.2f} "
                f"TF_acc={ev_greedy['teacher_forced_code_acc']*100:.2f}% "
                f"slots={ev_greedy['teacher_forced_omp_per_slot_acc']} "
                f"H={ev_greedy['word_entropy_H']:.3f} rep={ev_greedy['word_repeat_rate']*100:.1f}%",
                flush=True,
            )

    ev_sampled = evaluate_stage2(
        gen, frozen_s1, gpt2, tok, test_docs, test_sums, test_refs,
        device, dicts_norm, n_eval=256, batch_size=32, temperature=0.7,
        coherence_thresh=coh_thresh, clamp_nonneg=clamp_nonneg,
        benchmark_latency=True,
    )
    print(
        f"  >>> TEST final (T=0.7, N=256): "
        f"R1={ev_sampled['rouge1']:.2f} R2={ev_sampled['rouge2']:.2f} RL={ev_sampled['rougeL']:.2f} "
        f"H={ev_sampled['word_entropy_H']:.3f} rep={ev_sampled['word_repeat_rate']*100:.1f}% "
        f"lat={ev_sampled.get('ms_per_summary', 'n/a')}ms/sum",
        flush=True,
    )

    ckpt_path = os.path.join(OUT_DIR, f"stage2_{args.tag}.pt")
    torch.save({
        "tag": args.tag,
        "head_mode": args.head_mode,
        "slot_ce_norm": args.slot_ce_norm,
        "stage1_ckpt": args.s1_ckpt,
        "levels": levels,
        "level_kinds": level_kinds,
        "sparsity": sparsity,
        "pursuit": pursuit,
        "coherence_thresh": coh_thresh,
        "clamp_nonneg": clamp_nonneg,
        "codebook_v": S1_CODEBOOK_V,
        "n_params": n_params,
        "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
        "final_greedy": history[-1],
        "final_sampled": ev_sampled,
        "history": history,
    }, ckpt_path)
    res_path = os.path.join(OUT_DIR, f"stage2_{args.tag}_results.json")
    with open(res_path, "w") as f:
        json.dump({
            "tag": args.tag,
            "head_mode": args.head_mode,
            "slot_ce_norm": args.slot_ce_norm,
            "stage1_ckpt": args.s1_ckpt,
            "levels": levels,
            "level_kinds": level_kinds,
            "sparsity": sparsity,
            "pursuit": pursuit,
            "coherence_thresh": coh_thresh,
            "clamp_nonneg": clamp_nonneg,
            "n_params_M": round(n_params / 1e6, 3),
            "steps": args.steps,
            "seed": args.seed,
            "final_greedy": history[-1],
            "final_sampled": ev_sampled,
            "history": history,
        }, f, indent=2)
    print(f"[stage2] Saved checkpoint to {ckpt_path} and results to {res_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Track A: Multi-atom (s>1) Signed Hybrid OMP on XSum")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--tag", required=True)
    p1.add_argument("--schedule", choices=list(SCHEDULES.keys()), default="k9")
    p1.add_argument("--sparsity", type=int, default=2)
    p1.add_argument("--pursuit", choices=["cholesky_omp", "nn_mp"], default="cholesky_omp")
    p1.add_argument("--coherence-thresh", type=float, default=0.60)
    p1.add_argument("--clean-ste", action=argparse.BooleanOptionalAction, default=True)
    p1.add_argument("--restart-threshold", type=float, default=0.0)
    p1.add_argument("--steps", type=int, default=5000)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--log-every", type=int, default=500)
    p1.add_argument("--eval-every", type=int, default=1000)
    p1.add_argument("--seed", type=int, default=0)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--tag", required=True)
    p2.add_argument("--s1-ckpt", required=True)
    p2.add_argument("--head-mode", choices=["coupled", "shared_coupled", "independent"], default="coupled")
    p2.add_argument("--slot-ce-norm", choices=["mean", "sum"], default="mean")
    p2.add_argument("--steps", type=int, default=3000)
    p2.add_argument("--batch-size", type=int, default=32)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--log-every", type=int, default=300)
    p2.add_argument("--eval-every", type=int, default=1000)
    p2.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "stage1":
        cmd_stage1(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)


if __name__ == "__main__":
    main()
