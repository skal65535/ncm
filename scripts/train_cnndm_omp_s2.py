"""Track A3: Multi-atom (s=2) K=6 Signed Hybrid OMP on Large CNN/DailyMail 3.0.0 (L=64).

Tests whether Track A2's XSum depth-cut Pareto win (K=9 -> K=6, 3 EMA + 3 signed Cholesky-OMP
s=2 with coherence_thresh=0.60, clean_ste=True, CoupledMultiAtomHead) generalizes to longer
multi-sentence CNN/DailyMail highlights (L=64, 50k GPT-2 BPE vocab, frozen GPT-2 124M prefix).

Schedule comparison:
  - Locked K=9 baseline & s=1 hybrid (RESULT2.md SS25): [4, 8, 12, 18, 24, 32, 42, 52, 64] (sum=256)
  - Track A3 K=6 s=2 coupled:                           [4, 10, 18, 28, 44, 64] (sum=168, -33% steps)

Reuses cached `artifacts/cnndm_exp/{cnndm_tokens.pt, gpt2_wte_pca256.pt, test_samples_500.json}`
and writes all checkpoints and JSON logs to `artifacts/track_a_cnndm_s2/`.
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
from omegaconf import OmegaConf
from rouge_score import rouge_scorer
from transformers import GPT2Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models.vqvae import VQVAE  # noqa: E402
from train_xsum_omp_s2 import (  # noqa: E402
    IN_VOCAB_SIZE,
    PAD_ID,
    PREFIX_LEN,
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
    encode_prefix_with_gpt2,
    evaluate_stage1,
    get_normalized_dicts,
    get_tokenizer,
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

BASE_DATA_DIR = os.path.join(ROOT, "artifacts", "cnndm_exp")
OUT_DIR = os.path.join(ROOT, "artifacts", "track_a_cnndm_s2")
SUMMARY_LEN = 64

CNNDM_SCHEDULES = {
    "k5": {
        "levels": [4, 12, 24, 42, 64],
        "kinds": ["ema"] * 3 + ["omp"] * 2,
    },
    "k6_4e2o": {
        "levels": [4, 8, 14, 24, 42, 64],
        "kinds": ["ema"] * 4 + ["omp"] * 2,
    },
    "k6": {
        "levels": [4, 10, 18, 28, 44, 64],
        "kinds": ["ema"] * 3 + ["omp"] * 3,
    },
    "k6_ema": {
        "levels": [4, 10, 18, 28, 44, 64],
        "kinds": ["ema"] * 6,
    },
    "k9": {
        "levels": [4, 8, 12, 18, 24, 32, 42, 52, 64],
        "kinds": ["ema"] * 6 + ["omp"] * 3,
    },
}


def build_cnndm_stage1(
    schedule: str = "k6",
    sparsity: int = 2,
    pursuit: str = "cholesky_omp",
    coherence_thresh: float = 0.60,
    restart_threshold: float = 0.0,
    clean_ste: bool = True,
):
    levels = list(CNNDM_SCHEDULES[schedule]["levels"])
    kinds = list(CNNDM_SCHEDULES[schedule]["kinds"])
    if all(k == "ema" for k in kinds):
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": levels},
        }
    else:
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": kinds,
            "sparsity": int(sparsity),
            "signed": True,
            "pursuit": str(pursuit),
            "coherence_thresh": float(coherence_thresh),
            "clean_ste": bool(clean_ste),
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": float(restart_threshold),
            "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
            "levels": {"use_manual_levels": True, "manual_levels": levels},
        }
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

    print(
        f"[cnndm:stage1] tag={args.tag} schedule={args.schedule} s={args.sparsity} "
        f"pursuit={args.pursuit} coh={args.coherence_thresh} clean_ste={args.clean_ste} "
        f"steps={args.steps} bs={args.batch_size} seed={args.seed} device={device}",
        flush=True,
    )
    data = torch.load(os.path.join(BASE_DATA_DIR, "cnndm_tokens.pt"), map_location="cpu", weights_only=True)
    train_sums, val_sums = data["train_sums"], data["val_sums"]
    n_train = train_sums.shape[0]

    model, common, vocab_sizes, vq_cfg = build_cnndm_stage1(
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
        print(f"[cnndm:stage1] Initialized encoder.wte & decoder.output_layer from {pca_path}", flush=True)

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
                f"[cnndm:s1:{args.tag}] step {step:5d}/{args.steps} "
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
        "dataset": "cnndm",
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
            "dataset": "cnndm",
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
    print(f"[cnndm:stage1] Saved checkpoint to {ckpt_path} and results to {res_path}", flush=True)


@torch.no_grad()
def generate_cnndm_batch(
    gen, frozen_s1, gpt2, prefix_ids, device, dicts_norm,
    temperature=0.0, top_p=0.9, seed=0, coherence_thresh=1.0, clamp_nonneg=True,
):
    gen.eval()
    B = prefix_ids.shape[0]
    L_out = frozen_s1.vq.levels[-1]
    prefix_ids = prefix_ids.long().to(device)
    prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, prefix_ids, device)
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
                h_out, dicts_norm[li],
                temperature=temperature, top_p=top_p, generator=g_cpu,
                coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
            )
            pred = (sup, alp)
        else:
            logits = gen.level_heads[li](h_out)
            if temperature > 0.0 and device.type == "mps":
                idx = sample_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(device)
            else:
                idx = sample_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
            pred = idx

        z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
        if next_in is not None:
            cur_in = next_in

    return frozen_s1.decoder(z_hat).argmax(dim=-1).cpu()


@torch.no_grad()
def evaluate_cnndm_stage2(
    gen, frozen_s1, gpt2, tok, eval_docs, eval_sums, eval_refs, device, dicts_norm,
    n_eval=256, batch_size=32, temperature=0.0, coherence_thresh=1.0, clamp_nonneg=True,
    benchmark_latency=False,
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
        outputs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask)

        z_hat_pred = torch.zeros_like(z)
        for li in range(n_levels):
            if gen.level_kinds[li] == "omp":
                logits_list, alpha_pred = outputs[li]
                tgt_sup, _ = targets[li]
                pred_slots = []
                c = 0
                n = 0
                for k, lk in enumerate(logits_list):
                    pk = lk.argmax(-1)
                    pred_slots.append(pk)
                    ck = (pk == tgt_sup[..., k]).sum().item()
                    nk = pk.numel()
                    per_slot_correct[k] += ck
                    per_slot_total[k] += nk
                    c += ck
                    n += nk
                pred_sup = torch.stack(pred_slots, dim=-1)
                alp_use = alpha_pred.float().clamp_min(0.0) if clamp_nonneg else alpha_pred.float()
                z_hat_pred, _ = vq_step_z_hat(frozen_s1.vq, z_hat_pred, li, (pred_sup, alp_use))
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

    if benchmark_latency:
        _ = generate_cnndm_batch(
            gen, frozen_s1, gpt2, eval_docs[:batch_size], device, dicts_norm,
            temperature=temperature, seed=999, coherence_thresh=coherence_thresh,
            clamp_nonneg=clamp_nonneg,
        )
        sync_device(device)
        t_gen0 = time.time()

    preds_text = []
    for start in range(0, n_eval, batch_size):
        d = eval_docs[start:start + batch_size]
        gen_ids = generate_cnndm_batch(
            gen, frozen_s1, gpt2, d, device, dicts_norm,
            temperature=temperature, seed=42 + start,
            coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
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
        "teacher_forced_per_level_acc": [round(c / max(t, 1), 4) for c, t in zip(per_lv_correct, per_lv_total)],
        "teacher_forced_omp_per_slot_acc": [round(c / max(t, 1), 4) for c, t in zip(per_slot_correct, per_slot_total)],
        "teacher_forced_rel_mse": round(float(np.mean(tf_rel_mse)), 4),
        "rouge1": round(float(np.mean(r1)), 2),
        "rouge2": round(float(np.mean(r2)), 2),
        "rougeL": round(float(np.mean(rL)), 2),
        "temperature": temperature,
        "n_eval": n_eval,
        **health,
        **latency_info,
        "samples": [{"idx": i, "ref": eval_refs[i], "pred": preds_text[i]} for i in range(min(10, len(preds_text)))],
    }


def cmd_stage2(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    tok = get_tokenizer()
    data = torch.load(os.path.join(BASE_DATA_DIR, "cnndm_tokens.pt"), map_location="cpu", weights_only=True)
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
        f"[cnndm:stage2] tag={args.tag} head_mode={args.head_mode} s1={args.s1_ckpt} "
        f"levels={levels} kinds={level_kinds} s={sparsity} coh={coh_thresh} "
        f"steps={args.steps} bs={args.batch_size} seed={args.seed} device={device}",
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
    print(f"[cnndm:stage2] MultiAtomXSumGenerator trainable params: {n_params/1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(200, max(50, args.steps // 15))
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
            outputs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask)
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
                f"[cnndm:s2:{args.tag}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} alpha={a_val:.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = 256 if step == args.steps else 64
            ev_greedy = evaluate_cnndm_stage2(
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

    ev_sampled = evaluate_cnndm_stage2(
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
        "dataset": "cnndm",
        "head_mode": args.head_mode,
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
            "dataset": "cnndm",
            "head_mode": args.head_mode,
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
    print(f"[cnndm:stage2] Saved checkpoint to {ckpt_path} and results to {res_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Track A3: K=6 s=2 Signed Hybrid OMP on CNN/DailyMail")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--tag", required=True)
    p1.add_argument("--schedule", choices=list(CNNDM_SCHEDULES.keys()), default="k6")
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
