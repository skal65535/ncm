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
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from rouge_score import rouge_scorer
from transformers import GPT2Model, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE

BASE_DATA_DIR = os.path.join(ROOT, "artifacts", "xsum_exp")
OUT_DIR = os.path.join(ROOT, "artifacts", "track_a_omp_s2")

IN_VOCAB_SIZE = 50304
EOS_ID = 50256
PAD_ID = 50257
SUMMARY_LEN = 48
PREFIX_LEN = 256

SCHEDULES = {
    "k9": {
        "levels": [4, 6, 10, 14, 20, 26, 32, 40, 48],
        "kinds": ["ema"] * 6 + ["omp"] * 3,
    },
    "k6": {
        "levels": [4, 8, 14, 22, 34, 48],
        "kinds": ["ema"] * 3 + ["omp"] * 3,
    },
    "k6_ema": {
        "levels": [4, 8, 14, 22, 34, 48],
        "kinds": ["ema"] * 6,
    },
    "k5": {
        "levels": [4, 10, 18, 30, 48],
        "kinds": ["ema"] * 3 + ["omp"] * 2,
    },
    "k5_ema": {
        "levels": [4, 10, 18, 30, 48],
        "kinds": ["ema"] * 5,
    },
    "k4": {
        "levels": [4, 12, 26, 48],
        "kinds": ["ema"] * 2 + ["omp"] * 2,
    },
    "k4_ema": {
        "levels": [4, 12, 26, 48],
        "kinds": ["ema"] * 4,
    },
}

# Stage 1 ("Large" Mac MPS config — identical to scripts/train_xsum.py)
S1_EMBED_DIM = 256
S1_CODEBOOK_V = 2048
S1_N_HEADS = 4
S1_DEC_LAYERS = 2

# Stage 2 ("Large" Mac MPS config — identical backbone to scripts/train_xsum.py)
S2_N_EMBD = 384
S2_N_LAYER = 6
S2_N_HEAD = 6
S2_DROPOUT = 0.1


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def get_tokenizer():
    return GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)


def decode_summary_ids(tok, ids):
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    out = []
    for t in ids:
        if t == EOS_ID or t == PAD_ID or t >= 50257:
            break
        out.append(int(t))
    return tok.decode(out, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Stage 1: Multi-Atom Hybrid VQ-VAE Builder & Rich Diagnostics
# ---------------------------------------------------------------------------

def build_stage1_vqvae(
    schedule: str = "k9",
    sparsity: int = 2,
    pursuit: str = "cholesky_omp",
    coherence_thresh: float = 0.60,
    restart_threshold: float = 0.0,
    clean_ste: bool = True,
):
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown schedule: {schedule}")
    levels = list(SCHEDULES[schedule]["levels"])
    kinds = list(SCHEDULES[schedule]["kinds"])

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


def load_stage1_checkpoint(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = VQVAE(
        **ckpt["common"],
        vqvae_vocab_size=ckpt["vqvae_vocab_size"],
        vector_quantizer_config=OmegaConf.create(ckpt["vq_cfg"]),
    )
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    bad = [k for k in missing + unexpected if not k.endswith("ema_usage")]
    assert not bad, f"Unexpected state_dict mismatch: {bad}"
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def vq_level_kinds(vq):
    if hasattr(vq, "kinds"):
        return list(vq.kinds)
    return ["ema"] * len(vq.levels)


@torch.no_grad()
def vq_encode_targets(vq, z):
    if hasattr(vq, "z_to_mixed"):
        return vq.z_to_mixed(z)
    idx = vq.z_to_idx(z)
    out = []
    pos = 0
    for lv in vq.levels:
        out.append(idx[:, pos:pos + lv])
        pos += lv
    return out


@torch.no_grad()
def vq_targets_to_ncm_input(vq, targets):
    if hasattr(vq, "mixed_to_ncm_input"):
        return vq.mixed_to_ncm_input(targets)
    idx = torch.cat(targets, dim=1)
    return vq.idx_to_ncm_input(idx)


@torch.no_grad()
def vq_step_z_hat(vq, z_hat, level_idx, pred):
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
        quantized = vq._upsample(q_BLC, L) if level_idx != len(vq.levels) - 1 else q_BLC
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

class _BlockCfg:
    def __init__(self, n_embd, n_head, dropout):
        self.n_embd = n_embd
        self.n_head = n_head
        self.bias = True
        self.dropout = dropout
        self.use_qk_norm = True


class CoupledMultiAtomHead(nn.Module):
    """Lightweight intra-level sequential micro-head for s >= 1 OMP levels.

    Slot 0: h -> logits_0
    Slot k (k >= 1): h_k = h + MLP([h, d_{i_0}, ..., d_{i_{k-1}}]) -> logits_k
    Alpha: MLP([h, d_{i_0}, ..., d_{i_{s-1}}, pairwise_cos]) -> (alpha_0, ..., alpha_{s-1})

    Adds zero extra Transformer passes while conditioning every subsequent atom and
    the amplitude vector on the exact previously selected dictionary atoms.
    """

    def __init__(self, n_embd: int, vq_dim: int, vocab_size: int, sparsity: int):
        super().__init__()
        self.n_embd = int(n_embd)
        self.vq_dim = int(vq_dim)
        self.vocab_size = int(vocab_size)
        self.sparsity = int(sparsity)

        self.code_heads = nn.ModuleList([
            nn.Linear(n_embd, vocab_size) for _ in range(self.sparsity)
        ])
        self.slot_conds = nn.ModuleList([
            nn.Sequential(
                LayerNorm(n_embd + k * vq_dim, bias=True),
                nn.Linear(n_embd + k * vq_dim, n_embd),
                nn.SiLU(),
                nn.Linear(n_embd, n_embd),
            )
            for k in range(1, self.sparsity)
        ])
        n_pairs = self.sparsity * (self.sparsity - 1) // 2
        alpha_in = n_embd + self.sparsity * vq_dim + n_pairs
        self.alpha_head = nn.Sequential(
            LayerNorm(alpha_in, bias=True),
            nn.Linear(alpha_in, n_embd // 2),
            nn.SiLU(),
            nn.Linear(n_embd // 2, self.sparsity),
        )

    @staticmethod
    def _pairwise_cos(atoms_list):
        pairs = []
        s = len(atoms_list)
        for a in range(s):
            for b in range(a + 1, s):
                pairs.append((atoms_list[a] * atoms_list[b]).sum(dim=-1, keepdim=True))
        return pairs

    def forward_teacher_forced(self, h, tgt_support, D_norm, coherence_thresh: float = 1.0):
        """Returns (logits_list[s], alpha_pred (B, L, s)).

        Masks already-selected ground-truth atoms (and coherent neighbors when
        `coherence_thresh < 1.0`) in slots k >= 1 to match inference.
        """
        logits_list = []
        chosen_atoms = []
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        use_coh = coherence_thresh < 1.0
        if use_coh:
            chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
            selected_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
            D_fp32 = D_norm.float()
        for k in range(self.sparsity):
            if k == 0:
                hk = h
            else:
                cond = torch.cat([h] + chosen_atoms, dim=-1)
                hk = h + self.slot_conds[k - 1](cond)
            logits_k = self.code_heads[k](hk)
            if k > 0:
                if use_coh:
                    exhausted = selected_mask.all(dim=-1, keepdim=True)
                    eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
                    # Never mask the ground-truth label due to floating-point boundary ties
                    eff_mask = eff_mask.scatter(-1, tgt_support[..., k:k + 1], False)
                    logits_k = logits_k.masked_fill(eff_mask, -1e9)
                else:
                    prev_ids = tgt_support[..., :k]  # (B, L, k)
                    logits_k = logits_k.scatter(-1, prev_ids, -1e9)
            logits_list.append(logits_k)
            idx_k = tgt_support[..., k]
            d_k = D_norm[idx_k].to(h.dtype)  # (B, L, vq_dim)
            chosen_atoms.append(d_k)
            if use_coh and k + 1 < self.sparsity:
                with torch.no_grad():
                    chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                    selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                    sim = torch.matmul(D_fp32[idx_k], D_fp32.t()).abs()
                    selected_mask |= (sim >= coherence_thresh)

        parts = [h] + chosen_atoms + self._pairwise_cos(chosen_atoms)
        alpha_pred = self.alpha_head(torch.cat(parts, dim=-1))  # (B, L, s)
        return logits_list, alpha_pred

    @torch.no_grad()
    def sample_level(
        self, h, D_norm, temperature=0.0, top_p=0.9, generator=None,
        coherence_thresh=1.0, clamp_nonneg=True, tail_temperature=None,
    ):
        """Autoregressively samples slots 0..s-1 within the level, then predicts alpha.

        When `tail_temperature` is set (e.g. 0.0), slot 0 uses `temperature` while
        refinement slots 1..s-1 use `tail_temperature`.
        """
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        chosen_ids = []
        chosen_atoms = []
        chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        selected_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        D_fp32 = D_norm.float()

        for k in range(self.sparsity):
            if k == 0:
                hk = h
            else:
                cond = torch.cat([h] + chosen_atoms, dim=-1)
                hk = h + self.slot_conds[k - 1](cond)
            logits_k = self.code_heads[k](hk).float()
            if k > 0:
                exhausted = selected_mask.all(dim=-1, keepdim=True)
                eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
                logits_k = logits_k.masked_fill(eff_mask, float("-inf"))

            temp_k = temperature if (k == 0 or tail_temperature is None) else float(tail_temperature)
            if temp_k > 0.0 and device.type == "mps":
                idx_k = sample_logits(logits_k.cpu(), temperature=temp_k, top_p=top_p, generator=generator).to(device)
            else:
                idx_k = sample_logits(logits_k, temperature=temp_k, top_p=top_p, generator=generator)

            chosen_ids.append(idx_k)
            d_k_fp32 = D_fp32[idx_k]  # (B, L, vq_dim)
            chosen_atoms.append(d_k_fp32.to(h.dtype))

            if k + 1 < self.sparsity:
                chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                if coherence_thresh < 1.0:
                    sim = torch.matmul(d_k_fp32, D_fp32.t()).abs()
                    selected_mask |= (sim >= coherence_thresh)

        support = torch.stack(chosen_ids, dim=-1)  # (B, L, s)
        parts = [h] + chosen_atoms + self._pairwise_cos(chosen_atoms)
        alpha_pred = self.alpha_head(torch.cat(parts, dim=-1)).float()
        if clamp_nonneg:
            alpha_pred = alpha_pred.clamp_min(0.0)
        return support, alpha_pred


class SharedCoupledMultiAtomHead(nn.Module):
    """Parameter-lean recurrent intra-level coupled head for arbitrary s >= 1.

    Uses ONE shared vocabulary classifier across all s slots (all slots draw from the
    same dictionary) plus a recurrent residual state updated with the previously chosen
    atom and running mean atom:
      h_0 = h + slot_emb[0] -> shared_code_head(h_0)
      h_k = h_{k-1} + MLP([h_{k-1}, d_{k-1}, mean(d_{0..k-1}), slot_emb[k]])
    Alpha head uses [h, d_0..d_{s-1}, pairwise_cos] just like CoupledMultiAtomHead.
    """

    def __init__(self, n_embd: int, vq_dim: int, vocab_size: int, sparsity: int):
        super().__init__()
        self.n_embd = int(n_embd)
        self.vq_dim = int(vq_dim)
        self.vocab_size = int(vocab_size)
        self.sparsity = int(sparsity)

        self.code_head = nn.Linear(n_embd, vocab_size)
        self.slot_emb = nn.Embedding(self.sparsity, n_embd)
        nn.init.normal_(self.slot_emb.weight, mean=0.0, std=0.02)

        step_in = n_embd + 2 * vq_dim + n_embd
        self.step_cond = nn.Sequential(
            LayerNorm(step_in, bias=True),
            nn.Linear(step_in, n_embd),
            nn.SiLU(),
            nn.Linear(n_embd, n_embd),
        )
        n_pairs = self.sparsity * (self.sparsity - 1) // 2
        alpha_in = n_embd + self.sparsity * vq_dim + n_pairs
        self.alpha_head = nn.Sequential(
            LayerNorm(alpha_in, bias=True),
            nn.Linear(alpha_in, n_embd // 2),
            nn.SiLU(),
            nn.Linear(n_embd // 2, self.sparsity),
        )

    def forward_teacher_forced(self, h, tgt_support, D_norm, coherence_thresh: float = 1.0):
        logits_list = []
        chosen_atoms = []
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        use_coh = coherence_thresh < 1.0
        if use_coh:
            chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
            selected_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
            D_fp32 = D_norm.float()
        state = h
        running_sum = None
        for k in range(self.sparsity):
            se = self.slot_emb.weight[k].view(1, 1, -1).expand(B, L, -1).to(h.dtype)
            if k == 0:
                hk = state + se
            else:
                mean_d = running_sum / float(k)
                cond = torch.cat([state, chosen_atoms[-1], mean_d, se], dim=-1)
                state = state + self.step_cond(cond)
                hk = state
            logits_k = self.code_head(hk)
            if k > 0:
                if use_coh:
                    exhausted = selected_mask.all(dim=-1, keepdim=True)
                    eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
                    eff_mask = eff_mask.scatter(-1, tgt_support[..., k:k + 1], False)
                    logits_k = logits_k.masked_fill(eff_mask, -1e9)
                else:
                    prev_ids = tgt_support[..., :k]
                    logits_k = logits_k.scatter(-1, prev_ids, -1e9)
            logits_list.append(logits_k)
            idx_k = tgt_support[..., k]
            d_k = D_norm[idx_k].to(h.dtype)
            chosen_atoms.append(d_k)
            running_sum = d_k if running_sum is None else (running_sum + d_k)
            if use_coh and k + 1 < self.sparsity:
                with torch.no_grad():
                    chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                    selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                    sim = torch.matmul(D_fp32[idx_k], D_fp32.t()).abs()
                    selected_mask |= (sim >= coherence_thresh)

        parts = [h] + chosen_atoms + CoupledMultiAtomHead._pairwise_cos(chosen_atoms)
        alpha_pred = self.alpha_head(torch.cat(parts, dim=-1))
        return logits_list, alpha_pred

    @torch.no_grad()
    def sample_level(
        self, h, D_norm, temperature=0.0, top_p=0.9, generator=None,
        coherence_thresh=1.0, clamp_nonneg=True, tail_temperature=None,
    ):
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        chosen_ids = []
        chosen_atoms = []
        chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        selected_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        D_fp32 = D_norm.float()
        state = h
        running_sum = None

        for k in range(self.sparsity):
            se = self.slot_emb.weight[k].view(1, 1, -1).expand(B, L, -1).to(h.dtype)
            if k == 0:
                hk = state + se
            else:
                mean_d = running_sum / float(k)
                cond = torch.cat([state, chosen_atoms[-1], mean_d, se], dim=-1)
                state = state + self.step_cond(cond)
                hk = state
            logits_k = self.code_head(hk).float()
            if k > 0:
                exhausted = selected_mask.all(dim=-1, keepdim=True)
                eff_mask = torch.where(exhausted, chosen_mask, selected_mask)
                logits_k = logits_k.masked_fill(eff_mask, float("-inf"))

            temp_k = temperature if (k == 0 or tail_temperature is None) else float(tail_temperature)
            if temp_k > 0.0 and device.type == "mps":
                idx_k = sample_logits(logits_k.cpu(), temperature=temp_k, top_p=top_p, generator=generator).to(device)
            else:
                idx_k = sample_logits(logits_k, temperature=temp_k, top_p=top_p, generator=generator)

            chosen_ids.append(idx_k)
            d_k_fp32 = D_fp32[idx_k]
            d_k = d_k_fp32.to(h.dtype)
            chosen_atoms.append(d_k)
            running_sum = d_k if running_sum is None else (running_sum + d_k)

            if k + 1 < self.sparsity:
                chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                selected_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
                if coherence_thresh < 1.0:
                    sim = torch.matmul(d_k_fp32, D_fp32.t()).abs()
                    selected_mask |= (sim >= coherence_thresh)

        support = torch.stack(chosen_ids, dim=-1)
        parts = [h] + chosen_atoms + CoupledMultiAtomHead._pairwise_cos(chosen_atoms)
        alpha_pred = self.alpha_head(torch.cat(parts, dim=-1)).float()
        if clamp_nonneg:
            alpha_pred = alpha_pred.clamp_min(0.0)
        return support, alpha_pred


class IndependentMultiAtomHead(nn.Module):
    """Ablation control: independent linear heads for all s slots and alpha from h alone."""

    def __init__(self, n_embd: int, vocab_size: int, sparsity: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.sparsity = int(sparsity)
        self.code_heads = nn.ModuleList([
            nn.Linear(n_embd, vocab_size) for _ in range(self.sparsity)
        ])
        self.alpha_head = nn.Linear(n_embd, self.sparsity)

    def forward_teacher_forced(self, h, tgt_support, D_norm, coherence_thresh: float = 1.0):
        del tgt_support, D_norm, coherence_thresh
        logits_list = [head(h) for head in self.code_heads]
        alpha_pred = self.alpha_head(h)
        return logits_list, alpha_pred

    @torch.no_grad()
    def sample_level(
        self, h, D_norm, temperature=0.0, top_p=0.9, generator=None,
        coherence_thresh=1.0, clamp_nonneg=True, tail_temperature=None,
    ):
        del D_norm, coherence_thresh
        B, L, _ = h.shape
        device = h.device
        V = self.vocab_size
        chosen_ids = []
        chosen_mask = torch.zeros(B, L, V, dtype=torch.bool, device=device)
        for k in range(self.sparsity):
            logits_k = self.code_heads[k](h).float()
            if k > 0:
                logits_k = logits_k.masked_fill(chosen_mask, float("-inf"))
            temp_k = temperature if (k == 0 or tail_temperature is None) else float(tail_temperature)
            if temp_k > 0.0 and device.type == "mps":
                idx_k = sample_logits(logits_k.cpu(), temperature=temp_k, top_p=top_p, generator=generator).to(device)
            else:
                idx_k = sample_logits(logits_k, temperature=temp_k, top_p=top_p, generator=generator)
            chosen_ids.append(idx_k)
            if k + 1 < self.sparsity:
                chosen_mask.scatter_(-1, idx_k.unsqueeze(-1), True)
        support = torch.stack(chosen_ids, dim=-1)
        alpha_pred = self.alpha_head(h).float()
        if clamp_nonneg:
            alpha_pred = alpha_pred.clamp_min(0.0)
        return support, alpha_pred


class MultiAtomXSumGenerator(nn.Module):
    """Conditional Next-Concept Generator supporting arbitrary schedules, s >= 1 OMP,
    and coupled vs. independent intra-level multi-atom heads."""

    def __init__(
        self,
        vqvae_embed_dim,
        levels,
        level_kinds,
        codebook_v,
        sparsity=2,
        head_mode="coupled",
        prefix_len=PREFIX_LEN,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
        ctx_dim=768,
    ):
        super().__init__()
        if head_mode not in ("coupled", "shared_coupled", "independent"):
            raise ValueError(
                f"head_mode must be 'coupled', 'shared_coupled', or 'independent', got {head_mode!r}"
            )
        self.levels = list(levels)
        self.level_kinds = list(level_kinds)
        self.codebook_v = int(codebook_v)
        self.sparsity = int(sparsity)
        self.head_mode = head_mode
        self.prefix_len = int(prefix_len)
        self.n_embd = int(n_embd)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)

        self.ctx_proj = nn.Linear(ctx_dim, n_embd, bias=True)
        self.ctx_ln = LayerNorm(n_embd, bias=True)

        self.wte = nn.Linear(vqvae_embed_dim, n_embd, bias=True)
        self.wle = nn.Embedding(len(self.levels), n_embd)
        self.l0_query = nn.Parameter(torch.zeros(1, self.levels[0], vqvae_embed_dim))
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

        # Output heads per level
        heads = []
        for kind in self.level_kinds:
            if kind == "ema":
                heads.append(nn.Linear(n_embd, self.codebook_v))
            else:
                if head_mode == "coupled":
                    heads.append(CoupledMultiAtomHead(n_embd, vqvae_embed_dim, self.codebook_v, self.sparsity))
                elif head_mode == "shared_coupled":
                    heads.append(SharedCoupledMultiAtomHead(n_embd, vqvae_embed_dim, self.codebook_v, self.sparsity))
                else:
                    heads.append(IndependentMultiAtomHead(n_embd, self.codebook_v, self.sparsity))
        self.level_heads = nn.ModuleList(heads)

        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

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
        self, prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=None,
        coherence_thresh: float = 1.0, return_hidden: bool = False,
    ):
        """Teacher-forced forward across all K levels in parallel."""
        h_prefix = self.ctx_ln(self.ctx_proj(prefix_ctx))
        h_target = self.wte(x_target) + self.wle(self.level_id_target)
        h = self.drop(torch.cat([h_prefix, h_target], dim=1))

        mask = self.attn_mask
        if prefix_pad_mask is not None:
            mask = mask + self._prefix_pad_bias(prefix_pad_mask, h.shape[1], mask.dtype, h.device)

        rope = (self.rope_cos, self.rope_sin)
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=rope)
        h = self.ln_f(h)[:, self.prefix_len:, :]

        outputs = []
        h_levels = []
        pos = 0
        for i, lv in enumerate(self.levels):
            hi = h[:, pos:pos + lv, :]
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

        cos = getattr(self, f"rope_cos_gen_{level_idx}")
        sin = getattr(self, f"rope_sin_gen_{level_idx}")
        for blk in self.blocks:
            h = blk(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        return self.ln_f(h)[:, P:, :]


@torch.no_grad()
def encode_prefix_with_gpt2(gpt2, prefix_ids, device):
    pad_mask = (prefix_ids == PAD_ID)
    safe_ids = prefix_ids.masked_fill(pad_mask, EOS_ID)
    attn_mask = (~pad_mask).long()
    all_pad = attn_mask.sum(dim=1) == 0
    if all_pad.any():
        attn_mask[all_pad, 0] = 1
    use_amp = (device.type in ("mps", "cuda"))
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        h = gpt2(input_ids=safe_ids, attention_mask=attn_mask).last_hidden_state
    return h.float(), pad_mask


def sample_logits(logits, temperature=0.0, top_p=0.9, generator=None):
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        remove = cum - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        flat_p = probs.reshape(-1, probs.shape[-1])
        sampled_sorted = torch.multinomial(flat_p, 1, generator=generator).view(*probs.shape[:-1], 1)
        return sorted_idx.gather(-1, sampled_sorted).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    flat_p = probs.reshape(-1, probs.shape[-1])
    return torch.multinomial(flat_p, 1, generator=generator).view(*probs.shape[:-1])


@torch.no_grad()
def get_normalized_dicts(vq):
    kinds = vq_level_kinds(vq)
    out = []
    for li, k in enumerate(kinds):
        if k == "omp":
            out.append(F.normalize(vq.units[li].dictionary.detach().float(), p=2, dim=-1))
        else:
            out.append(None)
    return out


@torch.no_grad()
def generate_summaries_batch(
    gen, frozen_s1, gpt2, prefix_ids, device, dicts_norm,
    temperature=0.0, top_p=0.9, seed=0, coherence_thresh=1.0, clamp_nonneg=True,
    tail_temperature=None,
):
    gen.eval()
    B = prefix_ids.shape[0]
    prefix_ids = prefix_ids.long().to(device)
    prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, prefix_ids, device)
    h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))

    g_cpu = torch.Generator(device=device if device.type != "mps" else "cpu")
    g_cpu.manual_seed(seed)

    z_hat = torch.zeros(B, SUMMARY_LEN, frozen_s1.embed_dim, device=device)
    cur_in = gen.l0_query.expand(B, -1, -1)

    use_amp = (device.type in ("mps", "cuda"))
    for li in range(len(gen.levels)):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
        if gen.level_kinds[li] == "omp":
            sup, alp = gen.level_heads[li].sample_level(
                h_out, dicts_norm[li],
                temperature=temperature, top_p=top_p, generator=g_cpu,
                coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
                tail_temperature=tail_temperature,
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

    dec_logits = frozen_s1.decoder(z_hat)
    return dec_logits.argmax(dim=-1).cpu()


def text_health_metrics(texts):
    all_words = []
    word_rep_hits, word_rep_total = 0, 0
    char_rep_hits, char_rep_total = 0, 0
    for s in texts:
        ws = s.lower().split()
        all_words.extend(ws)
        for a, b in zip(ws, ws[1:]):
            word_rep_total += 1
            if a == b:
                word_rep_hits += 1
        for a, b in zip(s, s[1:]):
            char_rep_total += 1
            if a == b:
                char_rep_hits += 1
    cnt = Counter(all_words)
    tot = max(sum(cnt.values()), 1)
    H = -sum((c / tot) * math.log(c / tot) for c in cnt.values())
    return {
        "word_entropy_H": round(H, 4),
        "word_repeat_rate": round(word_rep_hits / max(word_rep_total, 1), 4),
        "char_repeat_rate": round(char_rep_hits / max(char_rep_total, 1), 4),
        "avg_words": round(len(all_words) / max(len(texts), 1), 2),
    }


@torch.no_grad()
def reconstruct_teacher_forced_z_hat(
    gen, vq, h_levels, outputs, dicts_norm, coherence_thresh: float = 1.0, clamp_nonneg: bool = True
):
    """Reconstruct z_hat from teacher-forced per-level hidden states cleanly.

    For OMP levels, runs greedy `sample_level` on `h_levels[li]` so every slot is
    distinct, coherence-masked, and paired with `alpha_pred` conditioned on the actual
    predicted atoms (never mixing argmax support with GT-conditioned alpha).
    """
    B = h_levels[0].shape[0]
    L_out = vq.levels[-1]
    z_hat_pred = torch.zeros(B, L_out, vq.embed_dim, device=h_levels[0].device, dtype=torch.float32)
    for li in range(len(gen.levels)):
        if gen.level_kinds[li] == "omp":
            sup_g, alp_g = gen.level_heads[li].sample_level(
                h_levels[li], dicts_norm[li],
                temperature=0.0, coherence_thresh=coherence_thresh, clamp_nonneg=clamp_nonneg,
            )
            z_hat_pred, _ = vq_step_z_hat(vq, z_hat_pred, li, (sup_g, alp_g))
        else:
            pred_idx = outputs[li].argmax(-1)
            z_hat_pred, _ = vq_step_z_hat(vq, z_hat_pred, li, pred_idx)
    return z_hat_pred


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
