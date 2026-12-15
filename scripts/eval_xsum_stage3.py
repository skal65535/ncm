"""Stage 3: XSum 100M 12L Post-Training Verification, Larger Control-Group Eval & Forensic Audit.

Designed to run right after Stage 1 + Stage 2 (`scripts/train_xsum_v2_12l.py`) completes,
and fully smoke-testable in advance on local checkpoints.

Capabilities:
  1. Strict dev/test & larger control-group evaluation across multiple splits:
     - `val`             : untouched official XSum val split (11,332 BBC articles)
     - `test_fresh`      : untouched official XSum test[500:11334] (10,834 articles, zero overlap with test_samples_500)
     - `test_full`       : full official XSum test[0:11334] (deterministic subset via --n-eval & --seed)
     - `test256`         : legacy test[0:256] slice for apples-to-apples continuity with RESULT3.md §E4
     - `cnndm_zero_shot` : out-of-domain CNN/DailyMail test articles (11,490 articles) with zero retraining
  2. Paired head-to-head comparison (`k6_s2_v1k` SNCM v2 vs. 12L `K=9 EMA` baseline) on the exact same N articles:
     - ROUGE-1 / ROUGE-2 / ROUGE-L, word repetition rate, Shannon word entropy H, GPT-2-Medium PPL
     - 1,000-resample paired bootstrap 95% confidence intervals & two-sided p-values (ΔR1, ΔR2, ΔRL)
  3. Zero-cost forensic oracle-swap waterfall + alpha-regression check + slot-truncation audit on `k6_s2_v1k`.
  4. Uncontended E2E + NCM-only latency benchmark (bs=1 and bs=16) for both models.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Model, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_xsum import (
    EOS_ID,
    PAD_ID,
    SUMMARY_LEN,
    XSumNextConceptGenerator,
    decode_summary_ids,
    encode_prefix_with_gpt2,
    load_stage1_checkpoint as load_s1_ema,
)
from scripts.train_xsum_omp_s2 import (
    get_normalized_dicts,
    pick_device,
    text_health_metrics,
    vq_encode_targets,
    vq_step_z_hat,
)
from scripts.train_xsum_v2_12l import (
    HUB_PREFIX,
    XSumV2Generator,
    _collapse_ctc_xsum,
    _sample_omp_v2,
    _vq_step_from_emb,
    build_stage1_model,
    ensure_xsum_data,
    load_stage1_v2,
    sync_device,
)


def decode_refs_from_tokens(tok, sum_tokens: torch.Tensor) -> list[str]:
    """Decode ground-truth reference summaries directly from token tensor (any split)."""
    return [decode_summary_ids(tok, row) for row in sum_tokens]


def load_control_split(
    split: str,
    n_eval: int,
    seed: int,
    tok,
    data_repo: str = "skal65535/ncm-omp-xsum",
) -> tuple[torch.Tensor, torch.Tensor, list[str], dict]:
    """Load (docs, sums, refs, meta) for the requested control-group split."""
    if split == "cnndm_zero_shot":
        cnndm_path = ROOT / "artifacts" / "cnndm_exp" / "cnndm_tokens.pt"
        if not cnndm_path.exists():
            raise FileNotFoundError(f"CNN/DM tokens not found at {cnndm_path}")
        d = torch.load(cnndm_path, map_location="cpu", weights_only=True)
        pool_docs, pool_sums = d["test_docs"], d["test_sums"]
        pool_len = pool_docs.shape[0]
        rng = np.random.default_rng(seed)
        k = min(n_eval, pool_len) if n_eval > 0 else pool_len
        idx = rng.permutation(pool_len)[:k] if k < pool_len else np.arange(pool_len)
        docs = pool_docs[idx]
        sums = pool_sums[idx]
        # Truncate CNN/DM L=64 summary tokens to XSum SUMMARY_LEN=48 for oracle targets if needed,
        # while scoring ROUGE against the full decoded ground-truth summary.
        refs = decode_refs_from_tokens(tok, sums)
        sums_48 = sums[:, :SUMMARY_LEN].clone()
        return docs, sums_48, refs, {"split": split, "pool_size": int(pool_len), "n_eval": int(k), "seed": seed}

    tok_path, samples_path = ensure_xsum_data(data_repo)
    d = torch.load(tok_path, map_location="cpu", weights_only=True)

    if split == "test256":
        pool_docs, pool_sums = d["test_docs"][:256], d["test_sums"][:256]
        with open(samples_path) as f:
            j = json.load(f)
        k = min(n_eval, 256) if n_eval > 0 else 256
        docs, sums = pool_docs[:k], pool_sums[:k]
        refs = [s["summary"] for s in j[:k]]
        return docs, sums, refs, {"split": split, "pool_size": 256, "n_eval": int(k), "seed": seed}

    if split == "val":
        pool_docs, pool_sums = d["val_docs"], d["val_sums"]
    elif split == "test_fresh":
        # Strictly exclude test[0:500] (test_samples_500.json) — 10,834 100% untouched BBC test articles!
        pool_docs, pool_sums = d["test_docs"][500:], d["test_sums"][500:]
    elif split == "test_full":
        pool_docs, pool_sums = d["test_docs"], d["test_sums"]
    else:
        raise ValueError(f"Unknown split: {split}")

    pool_len = pool_docs.shape[0]
    k = min(n_eval, pool_len) if n_eval > 0 else pool_len
    if k < pool_len:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(pool_len, size=k, replace=False))
        docs = pool_docs[idx]
        sums = pool_sums[idx]
    else:
        docs, sums = pool_docs, pool_sums

    refs = decode_refs_from_tokens(tok, sums)
    return docs, sums, refs, {"split": split, "pool_size": int(pool_len), "n_eval": int(k), "seed": seed}


def load_v2_models(s1_path: Path, s2_path: Path, device: torch.device):
    """Load Stage 1 + Stage 2 v2 (`k6_s2_v1k`) checkpoints cleanly."""
    s1, ck1 = load_stage1_v2(str(s1_path), device)
    variant = ck1.get("variant", "k6_s2_v1k")
    coh = float(ck1.get("coherence_thresh", 0.60))
    for p in s1.parameters():
        p.requires_grad_(False)

    ck2 = torch.load(s2_path, map_location="cpu", weights_only=False)
    gen = XSumV2Generator(
        vqvae_embed_dim=s1.embed_dim,
        levels=ck2["levels"],
        level_kinds=ck2["level_kinds"],
        codebook_vs=ck2["codebook_vs"],
        sparsity=ck2["sparsity"],
        head_mode=ck2.get("head_mode", "shared_coupled"),
        prefix_len=ck2.get("prefix_len", 256),
        n_embd=ck2["n_embd"],
        n_layer=ck2["n_layer"],
        n_head=ck2["n_head"],
        dropout=0.0,
        ctx_dim=768,
    )
    gen.load_state_dict(ck2["state_dict"])
    gen = gen.to(device).eval()
    dicts_norm = get_normalized_dicts(s1.vq)
    meta = {
        "variant": variant,
        "steps": ck2.get("steps"),
        "n_layer": ck2["n_layer"],
        "n_embd": ck2["n_embd"],
        "levels": ck2["levels"],
        "level_kinds": ck2["level_kinds"],
        "codebook_vs": ck2["codebook_vs"],
        "sparsity": ck2["sparsity"],
        "coherence_thresh": coh,
        "s2_params_m": round(sum(p.numel() for p in gen.parameters()) / 1e6, 2),
    }
    return s1, gen, dicts_norm, meta


def load_ema_k9_baseline(device: torch.device):
    """Load the 100M 12L K=9 EMA showcase baseline for paired comparison."""
    s1_path = ROOT / "artifacts" / "xsum_exp" / "stage1_baseline.pt"
    s2_path = ROOT / "artifacts" / "showcase_12l" / "stage2_showcase12l_ema_k9.pt"
    s1, _ = load_s1_ema(str(s1_path), device)
    ck = torch.load(s2_path, map_location="cpu", weights_only=False)
    gen = XSumNextConceptGenerator(
        vqvae_embed_dim=s1.embed_dim,
        levels=ck["levels"],
        level_kinds=ck["level_kinds"],
        codebook_v=ck["codebook_v"],
        prefix_len=ck.get("prefix_len", 256),
        n_embd=ck["n_embd"],
        n_layer=ck["n_layer"],
        n_head=ck["n_head"],
        dropout=0.0,
        ctx_dim=768,
    )
    gen.load_state_dict(ck["state_dict"])
    gen = gen.to(device).eval()
    meta = {
        "variant": "ema_k9_12l",
        "steps": ck.get("steps", 7500),
        "n_layer": ck["n_layer"],
        "n_embd": ck["n_embd"],
        "levels": ck["levels"],
        "s2_params_m": round(sum(p.numel() for p in gen.parameters()) / 1e6, 2),
    }
    return s1, gen, meta


@torch.inference_mode()
def generate_v2(
    gen: XSumV2Generator,
    s1,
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
    sums_for_oracle: torch.Tensor | None = None,
    oracle_until: int = -1,
    use_gt_support_pred_alpha: bool = False,
    max_slots: int | None = None,
) -> tuple[list[str], list[str], float]:
    """Generate (raw_preds, ctc_preds, elapsed_s) for XSumV2Generator."""
    n = docs.shape[0]
    raw_preds, ctc_preds = [], []
    use_amp = device.type in ("cuda", "mps")
    sync_device(device)
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        d = docs[start:end].long().to(device)
        B = d.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            h_pref = gen.encode_prefix(prefix_ctx)
            h_u_pref = gen.null_ctx.expand_as(h_pref) if cfg_scale > 0.0 else None

        gt_targets = None
        if (oracle_until >= 0 or use_gt_support_pred_alpha) and sums_for_oracle is not None:
            s_b = sums_for_oracle[start:end].long().to(device)
            z_gt = s1.encode_z(s_b)
            gt_targets = vq_encode_targets(s1.vq, z_gt.float())

        z_hat = torch.zeros(B, SUMMARY_LEN, s1.embed_dim, device=device)
        cur_in = gen.l0_query.expand(B, -1, -1)

        for li in range(len(gen.levels)):
            if li <= oracle_until and gt_targets is not None:
                z_hat, next_in = vq_step_z_hat(s1.vq, z_hat, li, gt_targets[li])
            else:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    h_out = gen.forward_single_level_hidden(h_pref, cur_in, li, prefix_pad_mask=pad_mask)
                    h_u = (
                        gen.forward_single_level_hidden(h_u_pref, cur_in, li, prefix_pad_mask=None)
                        if h_u_pref is not None
                        else None
                    )
                h_out = h_out.float()
                h_u = h_u.float() if h_u is not None else None
                if gen.level_kinds[li] == "omp":
                    if use_gt_support_pred_alpha and gt_targets is not None:
                        gt_sup, _ = gt_targets[li]
                        _, alp_pred = gen.level_heads[li].forward_teacher_forced(
                            h_out, gt_sup, dicts_norm[li], coherence_thresh=coherence_thresh
                        )
                        z_hat, next_in = vq_step_z_hat(
                            s1.vq, z_hat, li, (gt_sup, alp_pred.float().clamp_min(0.0))
                        )
                    elif max_slots is not None and not soft_omp:
                        sup, alp = gen.level_heads[li].sample_level(
                            h_out, dicts_norm[li], temperature=0.0, coherence_thresh=coherence_thresh, clamp_nonneg=True
                        )
                        if max_slots < alp.shape[-1]:
                            alp = alp.clone()
                            alp[..., max_slots:] = 0.0
                        z_hat, next_in = vq_step_z_hat(s1.vq, z_hat, li, (sup, alp))
                    else:
                        res, is_emb = _sample_omp_v2(
                            gen.level_heads[li],
                            h_out,
                            h_u,
                            dicts_norm[li],
                            soft_omp=soft_omp,
                            soft_temp=soft_omp_temp,
                            coherence_thresh=coherence_thresh,
                            cfg_scale=cfg_scale,
                        )
                        if is_emb:
                            z_hat, next_in = _vq_step_from_emb(s1.vq, z_hat, li, res)
                        else:
                            z_hat, next_in = vq_step_z_hat(s1.vq, z_hat, li, res)
                else:
                    logits = gen.level_heads[li](h_out).float()
                    if h_u is not None and cfg_scale > 0.0:
                        logits_u = gen.level_heads[li](h_u).float()
                        logits = logits + cfg_scale * (logits - logits_u)
                    if soft_ema:
                        probs = (logits / soft_ema_temp).softmax(dim=-1)
                        q_BLC = probs @ s1.vq.units[li].embedding.weight.float()
                        z_hat, next_in = _vq_step_from_emb(s1.vq, z_hat, li, q_BLC)
                    else:
                        idx = logits.argmax(dim=-1)
                        z_hat, next_in = vq_step_z_hat(s1.vq, z_hat, li, idx)
            if next_in is not None:
                cur_in = next_in

        ids = s1.decoder(z_hat).argmax(dim=-1).cpu()
        for row in ids:
            raw_preds.append(decode_summary_ids(tok, row))
            ctc_preds.append(_collapse_ctc_xsum(tok, row))

    sync_device(device)
    return raw_preds, ctc_preds, time.perf_counter() - t0


@torch.inference_mode()
def generate_ema_k9(
    gen: XSumNextConceptGenerator,
    s1,
    gpt2,
    tok,
    docs: torch.Tensor,
    device: torch.device,
    soft_ema: bool = False,
    soft_ema_temp: float = 1.0,
    batch_size: int = 32,
) -> tuple[list[str], list[str], float]:
    """Generate (raw_preds, ctc_preds, elapsed_s) for 12L K=9 EMA baseline."""
    n = docs.shape[0]
    raw_preds, ctc_preds = [], []
    use_amp = device.type in ("cuda", "mps")
    sync_device(device)
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        d = docs[start:end].long().to(device)
        B = d.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            h_pref = gen.ctx_ln(gen.ctx_proj(prefix_ctx))

        z_hat = torch.zeros(B, SUMMARY_LEN, s1.embed_dim, device=device)
        cur_in = gen.l0_query.expand(B, -1, -1)

        for li in range(len(gen.levels)):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = gen.forward_single_level(h_pref, cur_in, li, prefix_pad_mask=pad_mask)
            logits = logits.float()
            if soft_ema:
                probs = (logits / soft_ema_temp).softmax(dim=-1)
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
            else:
                idx = logits.argmax(dim=-1)
                z_hat, next_in = vq_step_z_hat(s1.vq, z_hat, li, idx)
            if next_in is not None:
                cur_in = next_in

        ids = s1.decoder(z_hat).argmax(dim=-1).cpu()
        for row in ids:
            raw_preds.append(decode_summary_ids(tok, row))
            ctc_preds.append(_collapse_ctc_xsum(tok, row))

    sync_device(device)
    return raw_preds, ctc_preds, time.perf_counter() - t0


@torch.inference_mode()
def score_predictions(
    preds: list[str],
    refs: list[str],
    gpt_lm,
    gpt_tok,
    device: torch.device,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Compute corpus metrics AND per-example ROUGE arrays (for paired bootstrap)."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []
    for p, r in zip(preds, refs):
        sc = scorer.score(r, p)
        r1.append(sc["rouge1"].fmeasure * 100.0)
        r2.append(sc["rouge2"].fmeasure * 100.0)
        rl.append(sc["rougeL"].fmeasure * 100.0)
    arrs = {"rouge1": np.array(r1), "rouge2": np.array(r2), "rougeL": np.array(rl)}
    m = {
        "rouge1": round(float(arrs["rouge1"].mean()), 2),
        "rouge2": round(float(arrs["rouge2"].mean()), 2),
        "rougeL": round(float(arrs["rougeL"].mean()), 2),
        **text_health_metrics(preds),
    }

    if gpt_lm is not None and gpt_tok is not None:
        use_amp = device.type in ("cuda", "mps")
        tot_nll, tot_tok = 0.0, 0
        sent_ppls = []
        for s_i in range(0, len(preds), 32):
            chunk = [t if t.strip() else "." for t in preds[s_i : s_i + 32]]
            enc = gpt_tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=96)
            g_ids = enc["input_ids"].to(device)
            g_m = enc["attention_mask"].to(device)
            if g_ids.shape[1] < 2:
                continue
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                g_lg = gpt_lm(input_ids=g_ids, attention_mask=g_m).logits[:, :-1, :]
            loss_t = F.cross_entropy(
                g_lg.float().reshape(-1, g_lg.size(-1)),
                g_ids[:, 1:].reshape(-1),
                reduction="none",
            ).view_as(g_ids[:, 1:])
            tm = g_m[:, 1:].float()
            tot_nll += float((loss_t * tm).sum().item())
            tot_tok += int(tm.sum().item())
            per_s = (loss_t * tm).sum(dim=1) / tm.sum(dim=1).clamp_min(1.0)
            sent_ppls.extend(torch.exp(per_s.clamp_max(20.0)).cpu().tolist())
        m["ppl_gpt2_med"] = round(math.exp(tot_nll / max(tot_tok, 1)), 2)
        m["median_ppl_gpt2_med"] = round(float(np.median(sent_ppls)), 2) if sent_ppls else None
    return m, arrs


def paired_bootstrap_delta(
    cand: dict[str, np.ndarray],
    base: dict[str, np.ndarray],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute paired bootstrap mean delta, 95% CI, and two-sided p-value for ROUGE-1/2/L."""
    rng = np.random.default_rng(seed)
    n = len(cand["rouge1"])
    out = {}
    idx = rng.integers(0, n, size=(n_resamples, n))
    for k in ("rouge1", "rouge2", "rougeL"):
        diff = cand[k] - base[k]
        obs = float(diff.mean())
        boot = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_le = float((boot <= 0.0).mean())
        p_ge = float((boot >= 0.0).mean())
        p_two = min(1.0, 2.0 * min(p_le, p_ge))
        out[k] = {
            "delta": round(obs, 3),
            "ci95_lo": round(float(lo), 3),
            "ci95_hi": round(float(hi), 3),
            "p_two_sided": round(p_two, 4),
        }
    return out


@torch.inference_mode()
def benchmark_latency(
    gen_v2, s1_v2, dicts_norm, coh,
    gen_ema, s1_ema, gpt2, docs: torch.Tensor, device: torch.device,
    n_warmup: int = 2, n_iters: int = 8,
) -> dict:
    """Uncontended E2E and NCM-only latency benchmark at bs=1 and bs=16."""
    use_amp = device.type in ("cuda", "mps")
    results = {}

    for bs in (1, min(16, docs.shape[0])):
        d = docs[:bs].long().to(device)
        # Pre-compute prefix for NCM-only timing
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            p_ctx, p_mask = encode_prefix_with_gpt2(gpt2, d, device)

        def _run_v2(include_gpt2: bool):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pc, pm = encode_prefix_with_gpt2(gpt2, d, device) if include_gpt2 else (p_ctx, p_mask)
                hp = gen_v2.encode_prefix(pc)
            z_hat = torch.zeros(bs, SUMMARY_LEN, s1_v2.embed_dim, device=device)
            cur_in = gen_v2.l0_query.expand(bs, -1, -1)
            for li in range(len(gen_v2.levels)):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    h_out = gen_v2.forward_single_level_hidden(hp, cur_in, li, prefix_pad_mask=pm)
                h_out = h_out.float()
                if gen_v2.level_kinds[li] == "omp":
                    res, is_emb = _sample_omp_v2(
                        gen_v2.level_heads[li], h_out, None, dicts_norm[li],
                        soft_omp=True, soft_temp=0.5, coherence_thresh=coh, cfg_scale=0.0,
                    )
                    z_hat, next_in = _vq_step_from_emb(s1_v2.vq, z_hat, li, res) if is_emb else vq_step_z_hat(s1_v2.vq, z_hat, li, res)
                else:
                    logits = gen_v2.level_heads[li](h_out).float()
                    probs = (logits / 0.85).softmax(dim=-1)
                    q_BLC = probs @ s1_v2.vq.units[li].embedding.weight.float()
                    z_hat, next_in = _vq_step_from_emb(s1_v2.vq, z_hat, li, q_BLC)
                if next_in is not None:
                    cur_in = next_in
            _ = s1_v2.decoder(z_hat).argmax(dim=-1)

        def _run_ema(include_gpt2: bool):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pc, pm = encode_prefix_with_gpt2(gpt2, d, device) if include_gpt2 else (p_ctx, p_mask)
                hp = gen_ema.ctx_ln(gen_ema.ctx_proj(pc))
            z_hat = torch.zeros(bs, SUMMARY_LEN, s1_ema.embed_dim, device=device)
            cur_in = gen_ema.l0_query.expand(bs, -1, -1)
            for li in range(len(gen_ema.levels)):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = gen_ema.forward_single_level(hp, cur_in, li, prefix_pad_mask=pm)
                probs = (logits.float() / 0.70).softmax(dim=-1)
                emb_w = s1_ema.vq.units[li].embedding.weight.float() if hasattr(s1_ema.vq, "units") else s1_ema.vq.embeddings[li].weight.float()
                q_BLC = probs @ emb_w
                L = s1_ema.vq.levels[-1]
                quantized = (
                    (s1_ema.vq._upsample(q_BLC, L) if hasattr(s1_ema.vq, "units") else s1_ema.vq._up_to_full(q_BLC, li, L))
                    if li != len(s1_ema.vq.levels) - 1
                    else q_BLC
                )
                quantized = s1_ema.vq._apply_quant_resi(quantized, li)
                z_hat = z_hat + quantized
                next_in = s1_ema.vq._downsample(z_hat, s1_ema.vq.levels[li + 1]) if li < len(s1_ema.vq.levels) - 1 else None
                if next_in is not None:
                    cur_in = next_in
            _ = s1_ema.decoder(z_hat).argmax(dim=-1)

        def _time_fn(fn):
            for _ in range(n_warmup):
                fn()
            sync_device(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                fn()
            sync_device(device)
            return round((time.perf_counter() - t0) * 1000.0 / (n_iters * bs), 2)

        v2_e2e = _time_fn(lambda: _run_v2(True))
        v2_ncm = _time_fn(lambda: _run_v2(False))
        ema_e2e = _time_fn(lambda: _run_ema(True))
        ema_ncm = _time_fn(lambda: _run_ema(False))
        results[f"bs{bs}"] = {
            "k6_s2_v1k_e2e_ms": v2_e2e,
            "ema_k9_e2e_ms": ema_e2e,
            "e2e_speedup": round(ema_e2e / max(v2_e2e, 1e-6), 2),
            "k6_s2_v1k_ncm_ms": v2_ncm,
            "ema_k9_ncm_ms": ema_ncm,
            "ncm_speedup": round(ema_ncm / max(v2_ncm, 1e-6), 2),
        }
    return results


def run_forensic_audit(
    gen_v2, s1_v2, dicts_norm, coh, gpt2, tok, docs, sums, refs, gpt_lm, gpt_tok, device, batch_size: int
) -> dict:
    """Oracle-swap waterfall + alpha-regression check + slot-truncation audit on k6_s2_v1k."""
    k_total = len(gen_v2.levels)
    first_omp = next((i for i, kd in enumerate(gen_v2.level_kinds) if kd == "omp"), k_total - 1)
    audit = {}

    cases = [
        ("A1_full_oracle", dict(oracle_until=k_total - 1)),
        ("A2_gt_support_pred_alpha", dict(oracle_until=first_omp - 1, use_gt_support_pred_alpha=True)),
    ]
    for lv in range(k_total - 2, -1, -1):
        cases.append((f"A_oracle_L0_to_L{lv}", dict(oracle_until=lv)))
    cases.append(("A_free_run_hard", dict(oracle_until=-1)))
    for s_keep in range(1, gen_v2.sparsity + 1):
        cases.append((f"slot_trunc_s{s_keep}", dict(oracle_until=-1, max_slots=s_keep)))

    print("\n=== FORENSIC ORACLE-SWAP WATERFALL & SLOT TRUNCATION ===", flush=True)
    for name, kw in cases:
        _, ctc_p, _ = generate_v2(
            gen_v2, s1_v2, gpt2, tok, docs, device, dicts_norm,
            coherence_thresh=coh, soft_ema=False, soft_omp=False, cfg_scale=0.0,
            batch_size=batch_size, sums_for_oracle=sums, **kw,
        )
        m, _ = score_predictions(ctc_p, refs, gpt_lm, gpt_tok, device)
        audit[name] = m
        print(
            f"  [{name:26s}] CTC R1/R2/RL = {m['rouge1']:5.2f} / {m['rouge2']:5.2f} / {m['rougeL']:5.2f} | "
            f"rep={m['word_repeat_rate']*100:4.1f}% | PPL={m.get('ppl_gpt2_med')}",
            flush=True,
        )
    return audit


def main():
    p = argparse.ArgumentParser(description="Stage 3: XSum 100M 12L control-group eval & forensic audit")
    p.add_argument("--variant", default="k6_s2_v1k")
    p.add_argument("--hub-prefix", default=HUB_PREFIX)
    p.add_argument("--split", choices=("val", "test_fresh", "test_full", "test256", "cnndm_zero_shot"), default="test_fresh")
    p.add_argument("--n-eval", type=int, default=1000, help="Number of articles to evaluate (0 = entire split)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--audit-n", type=int, default=256, help="Articles for forensic oracle-swap waterfall")
    p.add_argument("--fetch-hub", action="store_true", help="Download latest showcase_12l_v2 checkpoints from HF Hub")
    p.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p.add_argument("--skip-ema", action="store_true", help="Skip K=9 EMA paired baseline")
    p.add_argument("--skip-ppl", action="store_true", help="Skip GPT-2-Medium perplexity scoring (faster smoke test)")
    p.add_argument("--run-audit", action="store_true", help="Run oracle-swap waterfall + slot-truncation audit")
    p.add_argument("--run-latency", action="store_true", help="Run uncontended bs=1/16 E2E + NCM latency benchmark")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    device = pick_device()
    print(f"[stage3] device={device} variant={args.variant} split={args.split} n_eval={args.n_eval}", flush=True)

    hub_prefix = args.hub_prefix
    s1_rel = f"{hub_prefix}/stage1_{args.variant}.pt"
    s2_rel = f"{hub_prefix}/stage2_v2_{args.variant}.pt"
    s1_path = ROOT / "artifacts" / s1_rel
    s2_path = ROOT / "artifacts" / s2_rel
    if args.fetch_hub or not s1_path.exists() or not s2_path.exists():
        print(f"[fetch] Downloading {s1_rel} & {s2_rel} from {args.data_repo}...", flush=True)
        hf_hub_download(repo_id=args.data_repo, filename=s1_rel, local_dir=str(ROOT / "artifacts"), force_download=args.fetch_hub)
        hf_hub_download(repo_id=args.data_repo, filename=s2_rel, local_dir=str(ROOT / "artifacts"), force_download=args.fetch_hub)

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    gpt2 = GPT2Model.from_pretrained("gpt2").to(device).eval()
    for param in gpt2.parameters():
        param.requires_grad_(False)

    gpt_lm, gpt_tok = None, None
    if not args.skip_ppl:
        gpt_tok = AutoTokenizer.from_pretrained("gpt2-medium")
        gpt_tok.pad_token = gpt_tok.eos_token
        gpt_lm = AutoModelForCausalLM.from_pretrained("gpt2-medium").to(device).eval()
        for param in gpt_lm.parameters():
            param.requires_grad_(False)

    docs, sums, refs, split_meta = load_control_split(args.split, args.n_eval, args.seed, tok, args.data_repo)
    print(f"[data] loaded {split_meta}", flush=True)

    s1_v2, gen_v2, dicts_norm, v2_meta = load_v2_models(s1_path, s2_path, device)
    coh = v2_meta["coherence_thresh"]
    print(f"[model] v2={v2_meta}", flush=True)

    report: dict = {"split": split_meta, "v2_meta": v2_meta, "v2_modes": {}, "ema_modes": {}, "paired_deltas": {}}

    v2_grid = [
        ("hard", dict(soft_ema=False, soft_omp=False, cfg_scale=0.0)),
        ("soft_Te0.70_To0.50", dict(soft_ema=True, soft_ema_temp=0.70, soft_omp=True, soft_omp_temp=0.50, cfg_scale=0.0)),
        ("soft_Te0.60_To0.40", dict(soft_ema=True, soft_ema_temp=0.60, soft_omp=True, soft_omp_temp=0.40, cfg_scale=0.0)),
        ("soft_Te0.50_To0.35", dict(soft_ema=True, soft_ema_temp=0.50, soft_omp=True, soft_omp_temp=0.35, cfg_scale=0.0)),
        ("soft_Te0.70_To0.50_cfg0.25", dict(soft_ema=True, soft_ema_temp=0.70, soft_omp=True, soft_omp_temp=0.50, cfg_scale=0.25)),
        ("soft_Te0.60_To0.40_cfg0.25", dict(soft_ema=True, soft_ema_temp=0.60, soft_omp=True, soft_omp_temp=0.40, cfg_scale=0.25)),
    ]
    v2_arrs = {}
    print(f"\n=== V2 ({args.variant}) ON {args.split} (N={split_meta['n_eval']}) ===", flush=True)
    for name, kw in v2_grid:
        raw_p, ctc_p, dt = generate_v2(
            gen_v2, s1_v2, gpt2, tok, docs, device, dicts_norm,
            coherence_thresh=coh, batch_size=args.batch_size, **kw,
        )
        m_raw, _ = score_predictions(raw_p, refs, gpt_lm, gpt_tok, device)
        m_ctc, arr_ctc = score_predictions(ctc_p, refs, gpt_lm, gpt_tok, device)
        m_raw["ms_per_sum"] = round(dt * 1000.0 / len(refs), 2)
        m_ctc["ms_per_sum"] = m_raw["ms_per_sum"]
        report["v2_modes"][name] = {"raw": m_raw, "ctc": m_ctc}
        v2_arrs[name] = arr_ctc
        print(
            f"  [{name:26s}] RAW={m_raw['rouge1']:5.2f}/{m_raw['rouge2']:4.2f}/{m_raw['rougeL']:5.2f} (PPL {m_raw.get('ppl_gpt2_med')}) | "
            f"CTC={m_ctc['rouge1']:5.2f}/{m_ctc['rouge2']:4.2f}/{m_ctc['rougeL']:5.2f} (rep {m_ctc['word_repeat_rate']*100:4.1f}% PPL {m_ctc.get('ppl_gpt2_med')})",
            flush=True,
        )

    s1_ema, gen_ema = None, None
    if not args.skip_ema:
        s1_ema, gen_ema, ema_meta = load_ema_k9_baseline(device)
        report["ema_meta"] = ema_meta
        ema_grid = [
            ("hard", dict(soft_ema=False)),
            ("soft_Te0.70", dict(soft_ema=True, soft_ema_temp=0.70)),
            ("soft_Te0.60", dict(soft_ema=True, soft_ema_temp=0.60)),
        ]
        ema_arrs = {}
        print(f"\n=== BASELINE (12L K=9 EMA) ON {args.split} (N={split_meta['n_eval']}) ===", flush=True)
        for name, kw in ema_grid:
            raw_p, ctc_p, dt = generate_ema_k9(
                gen_ema, s1_ema, gpt2, tok, docs, device, batch_size=args.batch_size, **kw
            )
            m_raw, _ = score_predictions(raw_p, refs, gpt_lm, gpt_tok, device)
            m_ctc, arr_ctc = score_predictions(ctc_p, refs, gpt_lm, gpt_tok, device)
            m_raw["ms_per_sum"] = round(dt * 1000.0 / len(refs), 2)
            m_ctc["ms_per_sum"] = m_raw["ms_per_sum"]
            report["ema_modes"][name] = {"raw": m_raw, "ctc": m_ctc}
            ema_arrs[name] = arr_ctc
            print(
                f"  [{name:26s}] RAW={m_raw['rouge1']:5.2f}/{m_raw['rouge2']:4.2f}/{m_raw['rougeL']:5.2f} (PPL {m_raw.get('ppl_gpt2_med')}) | "
                f"CTC={m_ctc['rouge1']:5.2f}/{m_ctc['rouge2']:4.2f}/{m_ctc['rougeL']:5.2f} (rep {m_ctc['word_repeat_rate']*100:4.1f}% PPL {m_ctc.get('ppl_gpt2_med')})",
                flush=True,
            )

        print("\n=== PAIRED BOOTSTRAP SIGNIFICANCE (1,000 resamples, CTC) ===", flush=True)
        pairs = [
            ("hard_vs_ema_hard", "hard", "hard"),
            ("soft070_050_vs_ema_soft070", "soft_Te0.70_To0.50", "soft_Te0.70"),
            ("soft060_040_vs_ema_soft060", "soft_Te0.60_To0.40", "soft_Te0.60"),
            ("soft070_050_cfg025_vs_ema_soft070", "soft_Te0.70_To0.50_cfg0.25", "soft_Te0.70"),
            ("soft060_040_cfg025_vs_ema_soft060", "soft_Te0.60_To0.40_cfg0.25", "soft_Te0.60"),
        ]
        for label, v2_k, ema_k in pairs:
            delta = paired_bootstrap_delta(v2_arrs[v2_k], ema_arrs[ema_k])
            report["paired_deltas"][label] = delta
            print(
                f"  [{label:34s}] "
                + " | ".join(
                    f"{m}: {v['delta']:+.2f} [{v['ci95_lo']:+.2f}, {v['ci95_hi']:+.2f}] p={v['p_two_sided']:.4f}"
                    for m, v in delta.items()
                ),
                flush=True,
            )

    if args.run_audit:
        na = min(args.audit_n, docs.shape[0])
        report["forensic_audit"] = run_forensic_audit(
            gen_v2, s1_v2, dicts_norm, coh, gpt2, tok,
            docs[:na], sums[:na], refs[:na], gpt_lm, gpt_tok, device, args.batch_size,
        )

    if args.run_latency and gen_ema is not None:
        print("\n=== UNCONTENDED LATENCY BENCHMARK ===", flush=True)
        lat = benchmark_latency(gen_v2, s1_v2, dicts_norm, coh, gen_ema, s1_ema, gpt2, docs, device)
        report["latency"] = lat
        for k, v in lat.items():
            print(f"  [{k}] {v}", flush=True)

    out_path = Path(args.out_json) if args.out_json else (ROOT / "artifacts" / hub_prefix / f"stage3_{args.variant}_{args.split}_n{split_meta['n_eval']}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[stage3] Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
