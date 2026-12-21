"""Option (A): Zero-Training EOS/Length Debiasing + Iso-Latency MBR Reranking on XSum 12L.

Strict dev/test hygiene:
  1. Part 1 (VAL N=256): Sweep EOS/PAD logit bias (`eos_bias in {0, -1, -2, -3, -4}`) on
     `k6_s2_v1k` (soft Te=0.70, To=0.50 + CTC) to test how much of the ROUGE-1 gap to K=9 EMA
     is purely due to shorter summaries (`avg_w=17.5` vs `19.4`).
  2. Part 2 (UNSEEN test_fresh N=256): Paired iso-latency MBR comparison:
     - `k6_s2_v1k` M=1 (baseline + best val eos_bias) and M=8 drafts (L0..L1 sample T=0.8 top-p=0.9)
     - `12L K=9 EMA` M=1 and M=6 drafts (matched wall-clock latency budget since k6 is 1.43x faster)
     Scored with ROUGE-1/2/L, avg_w, rep, GPT-2-Medium PPL, and 1,000-resample paired bootstrap CIs.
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
import sacrebleu
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Model, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.summarization import paired_bootstrap_delta, score_predictions
from evaluation.xsum import (
    load_control_split,
    load_ema_k9_baseline,
    load_v2_models,
)
from sncm.generators.xsum import EOS_ID, PAD_ID, SUMMARY_LEN, encode_prefix_with_gpt2
from sncm.generators.multi_atom import pick_device, vq_step_z_hat
from sncm.generators.xsum_v2 import _collapse_ctc_xsum, _sample_omp_v2, _vq_step_from_emb, sync_device


def sample_top_p(logits: torch.Tensor, temp: float = 0.80, top_p: float = 0.90) -> torch.Tensor:
    """Nucleus (top-p) sampling on last dim of logits (..., V)."""
    probs = (logits / temp).softmax(dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum_p = sorted_p.cumsum(dim=-1)
    mask = (cum_p - sorted_p) > top_p
    sorted_p = sorted_p.masked_fill(mask, 0.0)
    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    draw = torch.multinomial(sorted_p.reshape(-1, sorted_p.size(-1)), 1).view(sorted_p.shape[:-1])
    return sorted_idx.gather(-1, draw.unsqueeze(-1)).squeeze(-1)


def mbr_pick_chrf(pool: list[str]) -> str:
    """Pick the consensus summary in pool maximizing average pairwise chrF++."""
    m = len(pool)
    if m == 1:
        return pool[0]
    metric = sacrebleu.metrics.CHRF(word_order=2)
    best_i, best_sc = 0, -1.0
    for i in range(m):
        sc = 0.0
        for j in range(m):
            if i != j:
                sc += metric.sentence_score(pool[i], [pool[j]]).score
        if sc > best_sc:
            best_sc = sc
            best_i = i
    return pool[best_i]


@torch.inference_mode()
def generate_v2_z_hat(
    gen, s1, gpt2, docs: torch.Tensor, device: torch.device, dicts_norm, coh: float,
    soft_ema_temp: float = 0.70, soft_omp_temp: float = 0.50, cfg_scale: float = 0.0,
    sample_levels: int = 0, sample_temp: float = 0.80, sample_top_p_val: float = 0.90,
    batch_size: int = 32,
) -> tuple[torch.Tensor, float]:
    """Return decoder logits or z_hat (N, L, D) on CPU/device cleanly."""
    n = docs.shape[0]
    use_amp = device.type in ("cuda", "mps")
    z_all = []
    sync_device(device)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        d = docs[start : start + batch_size].long().to(device)
        B = d.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            p_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            h_pref = gen.encode_prefix(p_ctx)
            h_u_pref = gen.null_ctx.expand_as(h_pref) if cfg_scale > 0.0 else None
        z_hat = torch.zeros(B, SUMMARY_LEN, s1.embed_dim, device=device)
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
                    soft_omp=True, soft_temp=soft_omp_temp, coherence_thresh=coh, cfg_scale=cfg_scale,
                )
                z_hat, next_in = _vq_step_from_emb(s1.vq, z_hat, li, res) if is_emb else vq_step_z_hat(s1.vq, z_hat, li, res)
            else:
                logits = gen.level_heads[li](h_out).float()
                if h_u is not None and cfg_scale > 0.0:
                    logits = logits + cfg_scale * (logits - gen.level_heads[li](h_u).float())
                if li < sample_levels:
                    idx = sample_top_p(logits, temp=sample_temp, top_p=sample_top_p_val)
                    z_hat, next_in = vq_step_z_hat(s1.vq, z_hat, li, idx)
                else:
                    probs = (logits / soft_ema_temp).softmax(dim=-1)
                    q_BLC = probs @ s1.vq.units[li].embedding.weight.float()
                    z_hat, next_in = _vq_step_from_emb(s1.vq, z_hat, li, q_BLC)
            if next_in is not None:
                cur_in = next_in
        z_all.append(z_hat.cpu())
    sync_device(device)
    return torch.cat(z_all, dim=0), time.perf_counter() - t0


@torch.inference_mode()
def decode_z_hat_with_eos_bias(s1, z_all: torch.Tensor, tok, device: torch.device, eos_bias: float = 0.0, batch_size: int = 64) -> list[str]:
    preds = []
    for start in range(0, z_all.shape[0], batch_size):
        zb = z_all[start : start + batch_size].to(device)
        lg = s1.decoder(zb).float()
        if eos_bias != 0.0:
            lg[..., EOS_ID] = lg[..., EOS_ID] + eos_bias
            lg[..., PAD_ID] = lg[..., PAD_ID] + eos_bias
        ids = lg.argmax(dim=-1).cpu()
        for row in ids:
            preds.append(_collapse_ctc_xsum(tok, row))
    return preds


@torch.inference_mode()
def run_mbr_v2(
    gen, s1, gpt2, tok, docs: torch.Tensor, device: torch.device, dicts_norm, coh: float,
    M: int = 8, sample_levels: int = 2, soft_ema_temp: float = 0.70, soft_omp_temp: float = 0.50,
    eos_bias: float = 0.0, batch_size: int = 32,
) -> tuple[list[str], float, float]:
    """Generate M drafts per article and select consensus winner by pairwise chrF++."""
    torch.manual_seed(42)
    n = docs.shape[0]
    all_pools: list[list[str]] = [[] for _ in range(n)]
    t_gen = 0.0
    for _ in range(M):
        z_all, dt = generate_v2_z_hat(
            gen, s1, gpt2, docs, device, dicts_norm, coh,
            soft_ema_temp=soft_ema_temp, soft_omp_temp=soft_omp_temp,
            sample_levels=sample_levels, sample_temp=0.80, sample_top_p_val=0.90,
            batch_size=batch_size,
        )
        t_gen += dt
        preds = decode_z_hat_with_eos_bias(s1, z_all, tok, device, eos_bias=eos_bias)
        for i, p in enumerate(preds):
            all_pools[i].append(p)
    t_vote0 = time.perf_counter()
    winners = [mbr_pick_chrf(pool) for pool in all_pools]
    t_vote = time.perf_counter() - t_vote0
    uniq = float(np.mean([len(set(p)) for p in all_pools]))
    return winners, (t_gen + t_vote) * 1000.0 / n, uniq


@torch.inference_mode()
def run_mbr_ema(
    gen, s1, gpt2, tok, docs: torch.Tensor, device: torch.device,
    M: int = 6, sample_levels: int = 2, soft_ema_temp: float = 0.70, batch_size: int = 32,
) -> tuple[list[str], float, float]:
    torch.manual_seed(42)
    n = docs.shape[0]
    use_amp = device.type in ("cuda", "mps")
    all_pools: list[list[str]] = [[] for _ in range(n)]
    sync_device(device)
    t0 = time.perf_counter()
    for _ in range(M):
        for start in range(0, n, batch_size):
            d = docs[start : start + batch_size].long().to(device)
            B = d.shape[0]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                p_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
                h_pref = gen.ctx_ln(gen.ctx_proj(p_ctx))
            z_hat = torch.zeros(B, SUMMARY_LEN, s1.embed_dim, device=device)
            cur_in = gen.l0_query.expand(B, -1, -1)
            for li in range(len(gen.levels)):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = gen.forward_single_level(h_pref, cur_in, li, prefix_pad_mask=pad_mask)
                logits = logits.float()
                if li < sample_levels:
                    idx = sample_top_p(logits, temp=0.80, top_p=0.90)
                    z_hat, next_in = vq_step_z_hat(s1.vq, z_hat, li, idx)
                else:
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
                if next_in is not None:
                    cur_in = next_in
            ids = s1.decoder(z_hat).argmax(dim=-1).cpu()
            for bi, row in enumerate(ids):
                all_pools[start + bi].append(_collapse_ctc_xsum(tok, row))
    sync_device(device)
    t_gen = time.perf_counter() - t0
    t_vote0 = time.perf_counter()
    winners = [mbr_pick_chrf(pool) for pool in all_pools]
    t_vote = time.perf_counter() - t_vote0
    uniq = float(np.mean([len(set(p)) for p in all_pools]))
    return winners, (t_gen + t_vote) * 1000.0 / n, uniq


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = pick_device()
    tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(device).eval()
    gpt_tok = AutoTokenizer.from_pretrained("gpt2-medium", local_files_only=True)
    gpt_tok.pad_token = gpt_tok.eos_token
    gpt_lm = AutoModelForCausalLM.from_pretrained("gpt2-medium", local_files_only=True).to(device).eval()

    p = argparse.ArgumentParser()
    p.add_argument("--hub-prefix", default="showcase_12l_v2")
    args = p.parse_args()
    hp = args.hub_prefix

    s1_v2, gen_v2, dicts_norm, v2_meta = load_v2_models(
        ROOT / "artifacts" / hp / "stage1_k6_s2_v1k.pt",
        ROOT / "artifacts" / hp / "stage2_v2_k6_s2_v1k.pt",
        device,
    )
    coh = v2_meta["coherence_thresh"]
    report = {"val_eos_sweep": {}, "test_fresh_n256": {}, "paired_deltas": {}}

    # PART 1: Strict VAL (N=256) EOS/length bias sweep on k6_s2_v1k
    val_docs, _, val_refs, _ = load_control_split("val", 256, 42, tok)
    print("\n=== PART 1: STRICT VAL (N=256) EOS/LENGTH DEBIASING ON k6_s2_v1k ===", flush=True)
    z_val, _ = generate_v2_z_hat(gen_v2, s1_v2, gpt2, val_docs, device, dicts_norm, coh, soft_ema_temp=0.70, soft_omp_temp=0.50)
    best_bias, best_r1 = 0.0, -1.0
    for bias in (0.0, -1.0, -2.0, -3.0, -4.0):
        preds = decode_z_hat_with_eos_bias(s1_v2, z_val, tok, device, eos_bias=bias)
        m, _ = score_predictions(preds, val_refs, gpt_lm, gpt_tok, device)
        report["val_eos_sweep"][str(bias)] = m
        print(
            f"  [eos_bias={bias:+.1f}] R1/R2/RL={m['rouge1']:5.2f}/{m['rouge2']:4.2f}/{m['rougeL']:5.2f} | "
            f"avg_w={m['avg_words']:4.1f} | rep={m['word_repeat_rate']*100:4.1f}% | PPL={m['ppl_gpt2_med']:5.1f}",
            flush=True,
        )
        if m["rouge1"] > best_r1:
            best_r1 = m["rouge1"]
            best_bias = bias
    print(f"  >>> Best VAL eos_bias = {best_bias:+.1f} (R1={best_r1:.2f})", flush=True)

    # PART 2: Unseen test_fresh (N=256) iso-latency MBR + length confirmation vs 12L K=9 EMA
    tf_docs, _, tf_refs, _ = load_control_split("test_fresh", 256, 42, tok)
    print("\n=== PART 2: UNSEEN test_fresh (N=256) ISO-LATENCY MBR & LENGTH CHECK ===", flush=True)
    arrs = {}

    z_tf, dt_m1 = generate_v2_z_hat(gen_v2, s1_v2, gpt2, tf_docs, device, dicts_norm, coh, soft_ema_temp=0.70, soft_omp_temp=0.50)
    for label, b in [("k6_M1_bias0", 0.0), (f"k6_M1_bestbias_{best_bias:+.1f}", best_bias)]:
        ps = decode_z_hat_with_eos_bias(s1_v2, z_tf, tok, device, eos_bias=b)
        m, a = score_predictions(ps, tf_refs, gpt_lm, gpt_tok, device)
        m["ms_per_sum"] = round(dt_m1 * 1000.0 / 256, 2)
        report["test_fresh_n256"][label] = m
        arrs[label] = a
        print(f"  [{label:28s}] R1/R2/RL={m['rouge1']:5.2f}/{m['rouge2']:4.2f}/{m['rougeL']:5.2f} | avg_w={m['avg_words']:4.1f} | PPL={m['ppl_gpt2_med']:5.1f} ({m['ms_per_sum']:.1f} ms/s)", flush=True)

    for label, b in [("k6_MBR_M8_bias0", 0.0), (f"k6_MBR_M8_bestbias_{best_bias:+.1f}", best_bias)]:
        ps, ms, uq = run_mbr_v2(gen_v2, s1_v2, gpt2, tok, tf_docs, device, dicts_norm, coh, M=8, sample_levels=2, eos_bias=b)
        m, a = score_predictions(ps, tf_refs, gpt_lm, gpt_tok, device)
        m["ms_per_sum"] = round(ms, 2)
        m["avg_unique_drafts"] = round(uq, 2)
        report["test_fresh_n256"][label] = m
        arrs[label] = a
        print(f"  [{label:28s}] R1/R2/RL={m['rouge1']:5.2f}/{m['rouge2']:4.2f}/{m['rougeL']:5.2f} | avg_w={m['avg_words']:4.1f} | PPL={m['ppl_gpt2_med']:5.1f} | uniq={uq:.1f}/8 ({ms:.1f} ms/s)", flush=True)

    del s1_v2, gen_v2, dicts_norm
    if device.type == "mps":
        torch.mps.empty_cache()

    s1_ema, gen_ema, _ = load_ema_k9_baseline(device)
    for label, M_val, sl in [("ema_k9_M1_Te070", 1, 0), ("ema_k9_MBR_M6_Te070", 6, 2)]:
        ps, ms, uq = run_mbr_ema(gen_ema, s1_ema, gpt2, tok, tf_docs, device, M=M_val, sample_levels=sl, soft_ema_temp=0.70)
        m, a = score_predictions(ps, tf_refs, gpt_lm, gpt_tok, device)
        m["ms_per_sum"] = round(ms, 2)
        m["avg_unique_drafts"] = round(uq, 2)
        report["test_fresh_n256"][label] = m
        arrs[label] = a
        print(f"  [{label:28s}] R1/R2/RL={m['rouge1']:5.2f}/{m['rouge2']:4.2f}/{m['rougeL']:5.2f} | avg_w={m['avg_words']:4.1f} | PPL={m['ppl_gpt2_med']:5.1f} | uniq={uq:.1f}/{M_val} ({ms:.1f} ms/s)", flush=True)

    print("\n=== PAIRED BOOTSTRAP (UNSEEN test_fresh N=256) ===", flush=True)
    for lbl, ck, bk in [
        ("k6_M1_bestbias_vs_ema_M1", f"k6_M1_bestbias_{best_bias:+.1f}", "ema_k9_M1_Te070"),
        ("k6_MBR_M8_vs_ema_M1", "k6_MBR_M8_bias0", "ema_k9_M1_Te070"),
        ("k6_MBR_M8_bestbias_vs_ema_M1", f"k6_MBR_M8_bestbias_{best_bias:+.1f}", "ema_k9_M1_Te070"),
        ("k6_MBR_M8_bestbias_vs_ema_MBR_M6", f"k6_MBR_M8_bestbias_{best_bias:+.1f}", "ema_k9_MBR_M6_Te070"),
    ]:
        d = paired_bootstrap_delta(arrs[ck], arrs[bk])
        report["paired_deltas"][lbl] = d
        print(
            f"  [{lbl:34s}] "
            + " | ".join(f"{m}:{v['delta']:+.2f} [{v['ci95_lo']:+.2f},{v['ci95_hi']:+.2f}] p={v['p_two_sided']:.4f}" for m, v in d.items()),
            flush=True,
        )

    out_path = ROOT / "artifacts" / hp / "option_a_mbr_length_results.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[option-a] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
