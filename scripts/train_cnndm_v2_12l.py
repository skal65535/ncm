"""Tier 3 Control Experiment: Zero-Tuning Transfer of SNCM v2 to 12L CNN/DailyMail (L=64).

Tests whether the exact untouched WMT14 v3 / XSum v2 recipe generalizes to a completely different
summarization domain and longer multi-sentence target length (CNN/DailyMail 3.0.0, L=64 highlights)
with ZERO per-dataset hyperparameter tuning and STRICT train/val/test hygiene:

  - Matched `k9_ema` control: [4, 8, 12, 18, 24, 32, 42, 52, 64] (9 EMA, V=2048, T=256)
  - Untouched `k6_s2_v1k` SNCM: [4, 8, 16, 28] EMA (V=2048) + [44, 64] OMP (s=2, V=1024, coh=0.60, T=164 -> 1.56x fewer concepts)

BOTH variants receive the EXACT same Stage 1 & Stage 2 upgrades (fine_drop=0.15, pre_quant_dropout=0.20,
loss_weighting=sqrt, prefix_drop_prob=0.10, 12L/768d/12H, 7,500 steps @ bs=128) so the comparison
isolates sparse multi-atom depth reduction cleanly.

Strict anti-overfitting protocol:
  - Stage 1 & Stage 2 NEVER touch `test_docs`/`test_sums` (all progress logging uses `val` split).
  - Stage 3 evaluates locked checkpoints once on unseen `test_fresh` (`test[500:11490]`, 10,990 articles)
    with paired bootstrap 95% CIs & two-sided p-values (`k6_s2_v1k` vs. `k9_ema`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from omegaconf import OmegaConf
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Model, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.vqvae import VQVAE
from scripts.eval_xsum_stage3 import paired_bootstrap_delta, score_predictions
from scripts.train_xsum import (
    EOS_ID,
    IN_VOCAB_SIZE,
    PAD_ID,
    PREFIX_LEN,
    decode_summary_ids,
    encode_prefix_with_gpt2,
    vq_level_kinds,
)
from scripts.train_xsum_omp_s2 import (
    get_normalized_dicts,
    pick_device,
    text_health_metrics,
    vq_encode_targets,
    vq_step_z_hat,
    vq_targets_to_ncm_input,
)
from scripts.train_xsum_v2_12l import (
    S1_DEC_LAYERS,
    S1_EMBED_DIM,
    S1_FINE_DROP_MIN_KEEP,
    S1_FINE_DROP_PROB,
    S1_N_HEADS,
    S1_PRE_QUANT_DROPOUT,
    XSumV2Generator,
    _collapse_ctc_xsum,
    _sample_omp_v2,
    _vq_step_from_emb,
    maybe_push,
    sync_device,
)

HUB_PREFIX = "cnndm_12l_v2"
CNNDM_SUMMARY_LEN = 64

VARIANTS = {
    "k6_s2_v1k": {
        "levels": [4, 8, 16, 28, 44, 64],
        "kinds": ["ema", "ema", "ema", "ema", "omp", "omp"],
        "vocab_sizes": [2048, 2048, 2048, 2048, 1024, 1024],
        "sparsity": 2,
        "head_mode": "shared_coupled",
    },
    "k9_ema": {
        "levels": [4, 8, 12, 18, 24, 32, 42, 52, 64],
        "kinds": ["ema"] * 9,
        "vocab_sizes": [2048] * 9,
        "sparsity": 1,
        "head_mode": "ema",
    },
}


def ensure_cnndm_data(data_repo: str) -> str:
    local_path = ROOT / "artifacts" / "cnndm_exp" / "cnndm_tokens.pt"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if not local_path.exists():
        print(f"[fetch] {data_repo}/cnndm_exp/cnndm_tokens.pt -> {local_path}", flush=True)
        hf_hub_download(
            repo_id=data_repo,
            filename="cnndm_exp/cnndm_tokens.pt",
            local_dir=str(ROOT / "artifacts"),
        )
    pca_path = ROOT / "artifacts" / "xsum_exp" / "gpt2_wte_pca256.pt"
    if not pca_path.exists() and not (ROOT / "artifacts" / "cnndm_exp" / "gpt2_wte_pca256.pt").exists():
        pca_path.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=data_repo,
            filename="xsum_exp/gpt2_wte_pca256.pt",
            local_dir=str(ROOT / "artifacts"),
        )
    return str(local_path)


def build_stage1_cnndm(
    variant: str,
    coherence_thresh: float = 0.60,
    pca_path: str | None = None,
    fine_drop_prob: float = 0.15,
    pre_quant_dropout: float = S1_PRE_QUANT_DROPOUT,
):
    spec = VARIANTS[variant]
    levels = list(spec["levels"])
    kinds = list(spec["kinds"])
    vocab_sizes = list(spec["vocab_sizes"])
    sparsity = int(spec["sparsity"])

    aux_cfg = {
        "fine_drop": {
            "prob": float(fine_drop_prob),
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
        }
    common = dict(
        in_vocab_size=IN_VOCAB_SIZE,
        context_length=CNNDM_SUMMARY_LEN,
        compression_factor=1,
        embed_dim=S1_EMBED_DIM,
        n_layers=S1_N_HEADS,
        dec_layers=S1_DEC_LAYERS,
        dropout=0.1,
        pre_quant_groupnorm=8,
        pre_quant_dropout=float(pre_quant_dropout),
        use_qk_norm=True,
    )
    model = VQVAE(
        **common,
        vqvae_vocab_size=vocab_sizes,
        vector_quantizer_config=OmegaConf.create(vq_cfg),
    )
    if pca_path is None:
        p1 = ROOT / "artifacts" / "xsum_exp" / "gpt2_wte_pca256.pt"
        p2 = ROOT / "artifacts" / "cnndm_exp" / "gpt2_wte_pca256.pt"
        pca_path = str(p1) if p1.exists() else (str(p2) if p2.exists() else None)
    if pca_path and os.path.exists(pca_path):
        w_init = torch.load(pca_path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.encoder.wte.weight[: w_init.shape[0]].copy_(w_init.to(model.encoder.wte.weight.dtype))
            model.decoder.output_layer.weight[: w_init.shape[0]].copy_(w_init.to(model.decoder.output_layer.weight.dtype))
    return model, common, vocab_sizes, vq_cfg


@torch.no_grad()
def evaluate_stage1_cnndm(model, val_sums, device, n_eval: int = 1024, batch_size: int = 128) -> dict:
    model.eval()
    n = min(n_eval, val_sums.shape[0])
    levels = list(model.vq.levels)
    kinds = vq_level_kinds(model.vq)
    per_level_used = [set() for _ in levels]
    per_level_correct = [0 for _ in levels]
    total_content = 0
    total_ce = 0.0
    total_rel_mse = 0.0
    n_batches = 0
    use_amp = device.type in ("cuda", "mps")

    for start in range(0, n, batch_size):
        x = val_sums[start : start + batch_size].long().to(device)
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
                total_ce += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1), ignore_index=PAD_ID).item())
                total_rel_mse += float((((z_f - z_hat) ** 2).mean() / (z_f ** 2).mean().clamp_min(1e-8)).item())
        n_batches += 1

    vocab_sizes = (
        list(model.vq.vqvae_vocab_sizes)
        if hasattr(model.vq, "vqvae_vocab_sizes")
        else [int(model.vq.vqvae_vocab_size)] * len(levels)
    )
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


@torch.inference_mode()
def generate_cnndm_v2(
    gen: XSumV2Generator,
    frozen_s1,
    gpt2,
    tok,
    docs: torch.Tensor,
    device: torch.device,
    dicts_norm,
    coherence_thresh: float = 0.60,
    soft_ema: bool = False,
    soft_ema_temp: float = 1.0,
    soft_omp: bool = False,
    soft_omp_temp: float = 0.5,
    cfg_scale: float = 0.0,
    batch_size: int = 32,
) -> tuple[list[str], list[str], float]:
    gen.eval()
    n = docs.shape[0]
    raw_preds, ctc_preds = [], []
    use_amp = device.type in ("cuda", "mps")
    sync_device(device)
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        d = docs[start : start + batch_size].long().to(device)
        B = d.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            h_pref = gen.encode_prefix(prefix_ctx)
            h_u_pref = gen.null_ctx.expand_as(h_pref) if cfg_scale > 0.0 else None

        z_hat = torch.zeros(B, CNNDM_SUMMARY_LEN, frozen_s1.embed_dim, device=device)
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
                    logits = logits + cfg_scale * (logits - gen.level_heads[li](h_u).float())
                if soft_ema:
                    probs = (logits / soft_ema_temp).softmax(dim=-1)
                    emb_w = (
                        frozen_s1.vq.units[li].embedding.weight.float()
                        if hasattr(frozen_s1.vq, "units")
                        else frozen_s1.vq.embeddings[li].weight.float()
                    )
                    q_BLC = probs @ emb_w
                    L = frozen_s1.vq.levels[-1]
                    quantized = (
                        (frozen_s1.vq._upsample(q_BLC, L) if hasattr(frozen_s1.vq, "units") else frozen_s1.vq._up_to_full(q_BLC, li, L))
                        if li != len(frozen_s1.vq.levels) - 1
                        else q_BLC
                    )
                    quantized = frozen_s1.vq._apply_quant_resi(quantized, li)
                    z_hat = z_hat + quantized
                    next_in = frozen_s1.vq._downsample(z_hat, frozen_s1.vq.levels[li + 1]) if li < len(frozen_s1.vq.levels) - 1 else None
                else:
                    z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, logits.argmax(dim=-1))
            if next_in is not None:
                cur_in = next_in

        ids = frozen_s1.decoder(z_hat).argmax(dim=-1).cpu()
        for row in ids:
            raw_preds.append(decode_summary_ids(tok, row))
            ctc_preds.append(_collapse_ctc_xsum(tok, row))

    sync_device(device)
    return raw_preds, ctc_preds, time.perf_counter() - t0


def run_stage1(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    data = torch.load(ensure_cnndm_data(args.data_repo), map_location="cpu", weights_only=True)
    train_sums, val_sums = data["train_sums"], data["val_sums"]

    out_dir = ROOT / "artifacts" / HUB_PREFIX
    out_dir.mkdir(parents=True, exist_ok=True)
    model, _, vocab_sizes, _ = build_stage1_cnndm(
        args.variant,
        coherence_thresh=args.coherence_thresh,
        fine_drop_prob=args.fine_drop_prob,
        pre_quant_dropout=args.pre_quant_dropout,
    )
    model = model.to(device)
    print(f"[cnndm:s1:{args.variant}] device={device} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M levels={VARIANTS[args.variant]['levels']} steps={args.steps}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(500, max(10, args.steps // 15))
    use_amp = device.type in ("cuda", "mps")
    n_train = train_sums.shape[0]
    history = []
    t0 = time.time()

    model.train()
    for step in range(1, args.steps + 1):
        lr = args.lr * step / warmup if step <= warmup else (args.lr * 0.1 + 0.45 * args.lr * (1.0 + math.cos(math.pi * (step - warmup) / max(args.steps - warmup, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr
        x = train_sums[torch.randint(0, n_train, (args.batch_size,))].long().to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, vq_loss, _, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1)) + vq_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"[cnndm:s1:{args.variant}] step {step:5d}/{args.steps} loss={loss.item():.4f} lr={lr:.2e} ({time.time()-t0:.1f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_stage1_cnndm(model, val_sums, device, n_eval=args.eval_n)
            history.append({"step": step, **ev})
            print(f"  >>> VAL step {step}: acc={ev['content_token_acc']*100:.2f}% per_lvl={[round(a*100,1) for a in ev['per_level_content_acc']]} util={ev['per_level_util']}", flush=True)
            model.train()

    ckpt_path = out_dir / f"stage1_{args.variant}.pt"
    res_path = out_dir / f"stage1_{args.variant}_results.json"
    torch.save({
        "variant": args.variant,
        "levels": VARIANTS[args.variant]["levels"],
        "level_kinds": VARIANTS[args.variant]["kinds"],
        "vocab_sizes": vocab_sizes,
        "sparsity": VARIANTS[args.variant]["sparsity"],
        "coherence_thresh": args.coherence_thresh,
        "steps": args.steps,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "final_val_eval": history[-1],
    }, ckpt_path)
    with open(res_path, "w") as f:
        json.dump({"variant": args.variant, "history": history}, f, indent=2)
    maybe_push([(str(ckpt_path), f"{HUB_PREFIX}/stage1_{args.variant}.pt"), (str(res_path), f"{HUB_PREFIX}/stage1_{args.variant}_results.json")], args.push_repo, f"Upload CNN/DM Stage 1 {args.variant}")


@torch.no_grad()
def preencode_targets_cnndm(frozen_s1, sums, device, sparsity: int, chunk_size: int = 512):
    n = sums.shape[0]
    levels, kinds = list(frozen_s1.vq.levels), vq_level_kinds(frozen_s1.vq)
    bufs = [
        (torch.empty((n, lv, sparsity), dtype=torch.int16), torch.empty((n, lv, sparsity), dtype=torch.float16))
        if kd == "omp"
        else torch.empty((n, lv), dtype=torch.int16)
        for lv, kd in zip(levels, kinds)
    ]
    use_amp = device.type in ("cuda", "mps")
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = frozen_s1.encode_z(sums[start:end].long().to(device))
        tgts = vq_encode_targets(frozen_s1.vq, z.float())
        for li, kd in enumerate(kinds):
            if kd == "omp":
                bufs[li][0][start:end].copy_(tgts[li][0].cpu().to(torch.int16))
                bufs[li][1][start:end].copy_(tgts[li][1].cpu().to(torch.float16))
            else:
                bufs[li][start:end].copy_(tgts[li].cpu().to(torch.int16))
    return bufs


def run_stage2(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    data = torch.load(ensure_cnndm_data(args.data_repo), map_location="cpu", weights_only=True)
    train_docs, train_sums = data["train_docs"], data["train_sums"]
    val_docs, val_sums = data["val_docs"], data["val_sums"]
    if args.max_train > 0:
        train_docs, train_sums = train_docs[: args.max_train], train_sums[: args.max_train]

    out_dir = ROOT / "artifacts" / HUB_PREFIX
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_path = out_dir / f"stage1_{args.variant}.pt"
    if not s1_path.exists() and args.data_repo:
        hf_hub_download(repo_id=args.data_repo, filename=f"{HUB_PREFIX}/stage1_{args.variant}.pt", local_dir=str(ROOT / "artifacts"))
    ck1 = torch.load(s1_path, map_location="cpu", weights_only=False)
    coh = float(ck1.get("coherence_thresh", 0.60))
    frozen_s1, _, _, _ = build_stage1_cnndm(args.variant, coherence_thresh=coh)
    frozen_s1.load_state_dict(ck1["state_dict"])
    frozen_s1 = frozen_s1.to(device).eval()
    for param in frozen_s1.parameters():
        param.requires_grad_(False)
    dicts_norm = get_normalized_dicts(frozen_s1.vq)

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    gpt2 = GPT2Model.from_pretrained("gpt2").to(device).eval()
    for param in gpt2.parameters():
        param.requires_grad_(False)
    val_refs = [decode_summary_ids(tok, row) for row in val_sums[: args.eval_n]]

    spec = VARIANTS[args.variant]
    gen = XSumV2Generator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=spec["levels"],
        level_kinds=spec["kinds"],
        codebook_vs=spec["vocab_sizes"],
        sparsity=spec["sparsity"],
        head_mode=spec["head_mode"],
        prefix_len=PREFIX_LEN,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
        ctx_dim=768,
    ).to(device)
    print(f"[cnndm:s2:{args.variant}] params={sum(p.numel() for p in gen.parameters())/1e6:.2f}M steps={args.steps}", flush=True)

    cached = preencode_targets_cnndm(frozen_s1, train_sums, device, spec["sparsity"], chunk_size=args.preencode_bs)
    levels, kinds = spec["levels"], spec["kinds"]
    if args.loss_weighting == "pos":
        total_pos = float(sum(levels))
        lvl_weights = [len(levels) * float(lv) / total_pos for lv in levels]
    elif args.loss_weighting == "sqrt":
        raw_w = [math.sqrt(float(lv)) for lv in levels]
        tot_w = sum(raw_w)
        lvl_weights = [len(levels) * w / tot_w for w in raw_w]
    else:
        lvl_weights = [1.0] * len(levels)
    print(f"[cnndm:s2:{args.variant}] loss_weighting={args.loss_weighting} weights={[round(w, 2) for w in lvl_weights]}", flush=True)

    opt = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(400, max(10, args.steps // 15))
    use_amp = device.type in ("cuda", "mps")
    n_train = train_docs.shape[0]
    t0 = time.time()
    history = []

    def save_s2(step_now: int):
        ckpt_path = out_dir / f"stage2_v2_{args.variant}.pt"
        res_path = out_dir / f"stage2_v2_{args.variant}_results.json"
        torch.save({
            "variant": args.variant,
            "levels": levels,
            "level_kinds": kinds,
            "codebook_vs": spec["vocab_sizes"],
            "sparsity": spec["sparsity"],
            "head_mode": spec["head_mode"],
            "coherence_thresh": coh,
            "loss_weighting": args.loss_weighting,
            "prefix_drop_prob": args.prefix_drop_prob,
            "prefix_len": PREFIX_LEN,
            "n_embd": args.n_embd,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "dropout": args.dropout,
            "steps": step_now,
            "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
            "val_history": history,
        }, ckpt_path)
        with open(res_path, "w") as f:
            json.dump({"variant": args.variant, "loss_weighting": args.loss_weighting, "steps": step_now, "val_history": history}, f, indent=2)
        maybe_push(
            [(str(ckpt_path), f"{HUB_PREFIX}/stage2_v2_{args.variant}.pt"), (str(res_path), f"{HUB_PREFIX}/stage2_v2_{args.variant}_results.json")],
            args.push_repo,
            f"Upload CNN/DM Stage 2 {args.variant} step {step_now}",
        )

    gen.train()
    for step in range(1, args.steps + 1):
        lr = args.lr * step / warmup if step <= warmup else (args.lr * 0.05 + 0.475 * args.lr * (1.0 + math.cos(math.pi * (step - warmup) / max(args.steps - warmup, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, n_train, (args.batch_size,))
        d_b = train_docs[idx].long().to(device, non_blocking=True)
        targets = [
            (cached[li][0][idx].long().to(device, non_blocking=True), cached[li][1][idx].float().to(device, non_blocking=True))
            if kd == "omp"
            else cached[li][idx].long().to(device, non_blocking=True)
            for li, kd in enumerate(kinds)
        ]
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d_b, device)
            ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)
        drop_mask = torch.rand(args.batch_size, device=device) < args.prefix_drop_prob if args.prefix_drop_prob > 0 else None

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask, drop_mask=drop_mask, coherence_thresh=coh)
            ce_loss, alpha_loss = 0.0, 0.0
            for li, (kd, v_i, w_i) in enumerate(zip(kinds, spec["vocab_sizes"], lvl_weights)):
                if kd == "omp":
                    slot_logits, alpha_pred = outputs[li]
                    tgt_sup, tgt_alp = targets[li]
                    ce_i = sum(F.cross_entropy(sl.reshape(-1, v_i), tgt_sup[..., k].reshape(-1)) for k, sl in enumerate(slot_logits)) / len(slot_logits)
                    ce_loss = ce_loss + w_i * ce_i
                    alpha_loss = alpha_loss + w_i * F.mse_loss(alpha_pred.float(), tgt_alp.float())
                else:
                    ce_loss = ce_loss + w_i * F.cross_entropy(outputs[li].reshape(-1, v_i), targets[li].reshape(-1))
            loss = ce_loss + alpha_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"[cnndm:s2:{args.variant}] step {step:5d}/{args.steps} loss={loss.item():.4f} lr={lr:.2e} ({time.time()-t0:.1f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            _, ctc_p, dt = generate_cnndm_v2(gen, frozen_s1, gpt2, tok, val_docs[: args.eval_n], device, dicts_norm, coherence_thresh=coh, soft_ema=True, soft_ema_temp=0.70, soft_omp=(spec["sparsity"] > 1), soft_omp_temp=0.50)
            m, _ = score_predictions(ctc_p, val_refs, None, None, device)
            history.append({"step": step, "val_soft_ctc": m})
            print(f"  >>> VAL step {step} (N={args.eval_n}): R1/R2/RL={m['rouge1']:.2f}/{m['rouge2']:.2f}/{m['rougeL']:.2f} rep={m['word_repeat_rate']*100:.1f}% ({dt*1000/args.eval_n:.1f} ms/s)", flush=True)
            save_s2(step)
            gen.train()


@torch.inference_mode()
def benchmark_cnndm_latency(
    models: dict[str, tuple],
    gpt2,
    docs: torch.Tensor,
    device: torch.device,
    n_warmup: int = 3,
    n_iters: int = 12,
) -> dict:
    """Uncontended bs=1 & bs=16 latency benchmark (E2E + NCM-only) for CNN/DM k6 vs k9."""
    use_amp = device.type in ("cuda", "mps")
    results = {}

    def _run_var(var: str, d_batch: torch.Tensor, p_ctx, p_mask, include_gpt2: bool):
        s1, gen, dicts_norm, coh = models[var]
        bs = d_batch.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pc, pm = encode_prefix_with_gpt2(gpt2, d_batch, device) if include_gpt2 else (p_ctx, p_mask)
            hp = gen.encode_prefix(pc)
        z_hat = torch.zeros(bs, CNNDM_SUMMARY_LEN, s1.embed_dim, device=device)
        cur_in = gen.l0_query.expand(bs, -1, -1)
        for li in range(len(gen.levels)):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_out = gen.forward_single_level_hidden(hp, cur_in, li, prefix_pad_mask=pm)
            h_out = h_out.float()
            if gen.level_kinds[li] == "omp":
                res, is_emb = _sample_omp_v2(
                    gen.level_heads[li], h_out, None, dicts_norm[li],
                    soft_omp=True, soft_temp=0.50, coherence_thresh=coh, cfg_scale=0.0,
                )
                z_hat, next_in = _vq_step_from_emb(s1.vq, z_hat, li, res) if is_emb else vq_step_z_hat(s1.vq, z_hat, li, res)
            else:
                logits = gen.level_heads[li](h_out).float()
                probs = (logits / 0.70).softmax(dim=-1)
                emb_w = s1.vq.units[li].embedding.weight.float() if hasattr(s1.vq, "units") else s1.vq.embeddings[li].weight.float()
                q_BLC = probs @ emb_w
                L = s1.vq.levels[-1]
                quantized = (
                    (s1.vq._upsample(q_BLC, L) if hasattr(s1.vq, "units") else s1.vq._up_to_full(q_BLC, li, L))
                    if li != len(s1.vq.levels) - 1
                    else q_BLC
                )
                quantized = s1.vq._apply_quant_resi(quantized, li)
                z_hat = z_hat + quantized
                next_in = s1.vq._downsample(z_hat, s1.vq.levels[li + 1]) if li < len(s1.vq.levels) - 1 else None
            if next_in is not None:
                cur_in = next_in
        _ = s1.decoder(z_hat).argmax(dim=-1)

    for bs in (1, 16):
        d_b = docs[:bs].long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            p_ctx, p_mask = encode_prefix_with_gpt2(gpt2, d_b, device)

        def _time_fn(fn):
            for _ in range(n_warmup):
                fn()
            sync_device(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                fn()
            sync_device(device)
            return round((time.perf_counter() - t0) * 1000.0 / (n_iters * bs), 2)

        row = {}
        for var in ("k6_s2_v1k", "k9_ema"):
            if var not in models:
                continue
            row[f"{var}_e2e_ms"] = _time_fn(lambda v=var: _run_var(v, d_b, p_ctx, p_mask, True))
            row[f"{var}_ncm_ms"] = _time_fn(lambda v=var: _run_var(v, d_b, p_ctx, p_mask, False))
        if "k6_s2_v1k_e2e_ms" in row and "k9_ema_e2e_ms" in row:
            row["e2e_speedup"] = round(row["k9_ema_e2e_ms"] / max(row["k6_s2_v1k_e2e_ms"], 1e-6), 2)
            row["ncm_speedup"] = round(row["k9_ema_ncm_ms"] / max(row["k6_s2_v1k_ncm_ms"], 1e-6), 2)
        results[f"bs{bs}"] = row
    return results


def run_stage3(args):
    import gc

    device = pick_device()
    data = torch.load(ensure_cnndm_data(args.data_repo), map_location="cpu", weights_only=True)
    pool_docs, pool_sums = (data["val_docs"], data["val_sums"]) if args.split == "val" else (data["test_docs"][500:], data["test_sums"][500:])
    k = min(args.n_eval, pool_docs.shape[0]) if args.n_eval > 0 else pool_docs.shape[0]
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(pool_docs.shape[0], size=k, replace=False)) if k < pool_docs.shape[0] else np.arange(pool_docs.shape[0])
    docs, sums = pool_docs[idx], pool_sums[idx]

    out_dir = ROOT / "artifacts" / HUB_PREFIX
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.fetch_hub:
        for var in ("k6_s2_v1k", "k9_ema"):
            for fname in (f"stage1_{var}.pt", f"stage2_v2_{var}.pt"):
                rel = f"{HUB_PREFIX}/{fname}"
                print(f"[cnndm:fetch] Downloading {rel} from {args.data_repo}...", flush=True)
                hf_hub_download(repo_id=args.data_repo, filename=rel, local_dir=str(ROOT / "artifacts"), force_download=True)

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    gpt2 = GPT2Model.from_pretrained("gpt2").to(device).eval()
    for p in gpt2.parameters():
        p.requires_grad_(False)
    refs = [decode_summary_ids(tok, row) for row in sums]

    report = {
        "split": args.split,
        "pool_size": int(pool_docs.shape[0]),
        "n_eval": int(k),
        "seed": int(args.seed),
        "models": {},
        "paired_deltas": {},
    }

    mode_specs = [
        ("hard", dict(soft_ema=False, soft_ema_temp=1.0, soft_omp=False, soft_omp_temp=1.0, cfg_scale=0.0)),
        ("soft_Te0.70_To0.50", dict(soft_ema=True, soft_ema_temp=0.70, soft_omp=True, soft_omp_temp=0.50, cfg_scale=0.0)),
        ("soft_Te0.85_To0.50", dict(soft_ema=True, soft_ema_temp=0.85, soft_omp=True, soft_omp_temp=0.50, cfg_scale=0.0)),
        ("soft_Te0.60_To0.50_cfg0.25", dict(soft_ema=True, soft_ema_temp=0.60, soft_omp=True, soft_omp_temp=0.50, cfg_scale=0.25)),
    ]

    # Stage A: Generate all predictions & benchmark latency BEFORE loading gpt2-medium (avoids MPS swap).
    preds_cache: dict[str, dict[str, tuple[list[str], list[str], float]]] = {}
    loaded_models: dict[str, tuple] = {}
    for var in ("k6_s2_v1k", "k9_ema"):
        s1_p, s2_p = out_dir / f"stage1_{var}.pt", out_dir / f"stage2_v2_{var}.pt"
        if not s1_p.exists() or not s2_p.exists():
            print(f"[cnndm:s3] skipping {var} (checkpoint not found)", flush=True)
            continue
        ck1 = torch.load(s1_p, map_location="cpu", weights_only=False)
        ck2 = torch.load(s2_p, map_location="cpu", weights_only=False)
        coh = float(ck1.get("coherence_thresh", 0.60))
        s1, _, _, _ = build_stage1_cnndm(var, coherence_thresh=coh)
        s1.load_state_dict(ck1["state_dict"])
        s1 = s1.to(device).eval()
        gen = XSumV2Generator(
            vqvae_embed_dim=s1.embed_dim, levels=ck2["levels"], level_kinds=ck2["level_kinds"],
            codebook_vs=ck2["codebook_vs"], sparsity=ck2["sparsity"], head_mode=ck2["head_mode"],
            prefix_len=ck2["prefix_len"], n_embd=ck2["n_embd"], n_layer=ck2["n_layer"], n_head=ck2["n_head"], dropout=0.0,
        ).to(device).eval()
        gen.load_state_dict(ck2["state_dict"])
        dicts_norm = get_normalized_dicts(s1.vq)
        loaded_models[var] = (s1, gen, dicts_norm, coh)

        report["models"][var] = {
            "meta": {
                "steps": int(ck2.get("steps", 0)),
                "levels": list(ck2["levels"]),
                "level_kinds": list(ck2["level_kinds"]),
                "sparsity": int(ck2["sparsity"]),
                "loss_weighting": ck2.get("loss_weighting"),
                "s2_params_m": round(sum(p.numel() for p in gen.parameters()) / 1e6, 2),
            },
            "modes": {},
        }
        preds_cache[var] = {}
        print(f"\n=== CNN/DM {var} GENERATION ON {args.split} (N={k}) ===", flush=True)
        for mname, mkw in mode_specs:
            bs_mode = min(args.batch_size, 16) if mkw["cfg_scale"] > 0.0 else args.batch_size
            raw_p, ctc_p, dt = generate_cnndm_v2(
                gen, s1, gpt2, tok, docs, device, dicts_norm,
                coherence_thresh=coh,
                soft_ema=mkw["soft_ema"],
                soft_ema_temp=mkw["soft_ema_temp"],
                soft_omp=(mkw["soft_omp"] and ck2["sparsity"] > 1),
                soft_omp_temp=mkw["soft_omp_temp"],
                cfg_scale=mkw["cfg_scale"],
                batch_size=bs_mode,
            )
            preds_cache[var][mname] = (raw_p, ctc_p, dt)
            print(f"  [gen:{var}:{mname:26s}] done in {dt:.1f}s ({dt*1000.0/k:.2f} ms/s)", flush=True)

    if args.run_latency and loaded_models:
        print("\n=== UNCONTENDED LATENCY BENCHMARK (bs=1, bs=16) ===", flush=True)
        report["latency_benchmark"] = benchmark_cnndm_latency(loaded_models, gpt2, docs, device)
        for bsk, bsv in report["latency_benchmark"].items():
            print(f"  [{bsk}] {bsv}", flush=True)

    # Free generation models before loading gpt2-medium for PPL scoring.
    del loaded_models, gpt2
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage B: Score ROUGE + text health + GPT-2-Medium PPL + paired bootstrap.
    gpt_lm, gpt_tok = None, None
    if not args.skip_ppl:
        gpt_tok = AutoTokenizer.from_pretrained("gpt2-medium")
        gpt_tok.pad_token = gpt_tok.eos_token
        gpt_lm = AutoModelForCausalLM.from_pretrained("gpt2-medium").to(device).eval()
        for p in gpt_lm.parameters():
            p.requires_grad_(False)

    arrs_raw: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    arrs_ctc: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for var, mode_dict in preds_cache.items():
        arrs_raw[var] = {}
        arrs_ctc[var] = {}
        print(f"\n=== SCORING {var} ON {args.split} (N={k}) ===", flush=True)
        for mname, (raw_p, ctc_p, dt) in mode_dict.items():
            m_raw, a_raw = score_predictions(raw_p, refs, gpt_lm, gpt_tok, device)
            m_ctc, a_ctc = score_predictions(ctc_p, refs, gpt_lm, gpt_tok, device)
            report["models"][var]["modes"][mname] = {
                "raw": m_raw,
                "ctc": m_ctc,
                "ms_per_sum": round(dt * 1000.0 / k, 2),
            }
            arrs_raw[var][mname] = a_raw
            arrs_ctc[var][mname] = a_ctc
            print(
                f"  [{mname:26s}] RAW={m_raw['rouge1']:5.2f}/{m_raw['rouge2']:4.2f}/{m_raw['rougeL']:5.2f} "
                f"(PPL {m_raw.get('ppl_gpt2_med')}) | "
                f"CTC={m_ctc['rouge1']:5.2f}/{m_ctc['rouge2']:4.2f}/{m_ctc['rougeL']:5.2f} "
                f"(rep {m_ctc['word_repeat_rate']*100:4.1f}% avg_w {m_ctc['avg_words']:4.1f} PPL {m_ctc.get('ppl_gpt2_med')})",
                flush=True,
            )

    if "k6_s2_v1k" in arrs_ctc and "k9_ema" in arrs_ctc:
        print("\n=== PAIRED BOOTSTRAP (k6_s2_v1k - k9_ema) ===", flush=True)
        for mname, _ in mode_specs:
            if mname in arrs_ctc["k6_s2_v1k"] and mname in arrs_ctc["k9_ema"]:
                d_ctc = paired_bootstrap_delta(arrs_ctc["k6_s2_v1k"][mname], arrs_ctc["k9_ema"][mname])
                d_raw = paired_bootstrap_delta(arrs_raw["k6_s2_v1k"][mname], arrs_raw["k9_ema"][mname])
                report["paired_deltas"][mname] = {"ctc": d_ctc, "raw": d_raw}
                print(
                    f"  [{mname:26s}] CTC dR1={d_ctc['rouge1']['delta']:+.2f} (p={d_ctc['rouge1']['p_two_sided']:.4f}) "
                    f"dR2={d_ctc['rouge2']['delta']:+.2f} (p={d_ctc['rouge2']['p_two_sided']:.4f}) "
                    f"dRL={d_ctc['rougeL']['delta']:+.2f} (p={d_ctc['rougeL']['p_two_sided']:.4f})",
                    flush=True,
                )

    out_path = Path(args.out_json) if args.out_json else (out_dir / f"stage3_cnndm_{args.split}_n{k}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[cnndm:s3] Saved -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Tier 3: Zero-Tuning 12L CNN/DailyMail (L=64) SNCM v2 vs K=9 EMA")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=list(VARIANTS.keys()), default="k6_s2_v1k")
    p1.add_argument("--coherence-thresh", type=float, default=0.60)
    p1.add_argument("--fine-drop-prob", type=float, default=0.15)
    p1.add_argument("--pre-quant-dropout", type=float, default=S1_PRE_QUANT_DROPOUT)
    p1.add_argument("--steps", type=int, default=10000)
    p1.add_argument("--batch-size", type=int, default=128)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--log-every", type=int, default=500)
    p1.add_argument("--eval-every", type=int, default=2500)
    p1.add_argument("--eval-n", type=int, default=1024)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p1.add_argument("--push-repo", default=None)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=list(VARIANTS.keys()), default="k6_s2_v1k")
    p2.add_argument("--steps", type=int, default=7500)
    p2.add_argument("--batch-size", type=int, default=128)
    p2.add_argument("--n-layer", type=int, default=12)
    p2.add_argument("--n-embd", type=int, default=768)
    p2.add_argument("--n-head", type=int, default=12)
    p2.add_argument("--dropout", type=float, default=0.15)
    p2.add_argument("--loss-weighting", choices=("pos", "sqrt", "equal"), default="sqrt")
    p2.add_argument("--prefix-drop-prob", type=float, default=0.10)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--log-every", type=int, default=250)
    p2.add_argument("--eval-every", type=int, default=2500)
    p2.add_argument("--eval-n", type=int, default=256)
    p2.add_argument("--preencode-bs", type=int, default=1024)
    p2.add_argument("--max-train", type=int, default=0)
    p2.add_argument("--seed", type=int, default=0)
    p2.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p2.add_argument("--push-repo", default=None)

    p3 = sub.add_parser("stage3")
    p3.add_argument("--split", choices=("val", "test_fresh"), default="test_fresh")
    p3.add_argument("--n-eval", type=int, default=1000)
    p3.add_argument("--seed", type=int, default=42)
    p3.add_argument("--batch-size", type=int, default=32)
    p3.add_argument("--fetch-hub", action="store_true")
    p3.add_argument("--run-latency", action="store_true")
    p3.add_argument("--skip-ppl", action="store_true")
    p3.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p3.add_argument("--out-json", default=None)

    args = p.parse_args()
    if args.cmd == "stage1":
        run_stage1(args)
    elif args.cmd == "stage2":
        run_stage2(args)
    else:
        run_stage3(args)


if __name__ == "__main__":
    main()
