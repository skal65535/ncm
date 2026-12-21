"""Tier 2 Control Group: Zero-Tuning Out-of-Distribution Evaluation of WMT14 Fr->En Models.

Tests frozen WMT14 Fr->En checkpoints (`k8_s2_v2k` vs `k11_ema`) with their EXACT already-shipped
decoding settings (zero re-tuning!) across 5,509 completely unseen Fr->En sentences spanning
3 distinct domains:
  1. FLORES-200 (`fra_Latn -> eng_Latn`, dev + devtest, N = 2,009): Wikipedia, science, health, travel, sports
  2. WMT15 `newstest2015` (N = 1,500): unseen 2015 news (temporal shift)
  3. OPUS-100 `en-fr` test (N = 2,000): informal movie subtitles, dialogue, web, legal (radical domain shift)

Reports SacreBLEU (cased & lc), chrF++, word repetition rate, word entropy H, matched GPT-2-Medium PPL,
and 1,000-resample paired bootstrap 95% CIs & two-sided p-values (`k8_s2_v2k` minus `k11_ema`).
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
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sncm.generators.translation import (
    PREFIX_LEN,
    WMT14OptionAGenerator,
    _sample_omp_with_cfg,
    decode_qwen_ids,
    get_normalized_dicts,
    get_qwen_tokenizer,
    load_stage1_checkpoint,
    pick_device,
    sync_device,
    text_health_metrics,
    vq_step_z_hat_from_emb_v2,
    vq_step_z_hat_v2,
)


def collapse_adjacent_tokens(ids: list[int], eos_id: int, pad_id: int) -> list[int]:
    out, prev = [], None
    for tid in ids:
        if tid == eos_id:
            break
        if tid == pad_id:
            continue
        if tid == prev:
            continue
        out.append(tid)
        prev = tid
    return out


def encode_french_sources(tok, sources: list[str], pad_id: int) -> torch.Tensor:
    rows = []
    for s in sources:
        ids = tok(s, add_special_tokens=False, truncation=True, max_length=PREFIX_LEN)["input_ids"]
        rows.append(ids + [pad_id] * (PREFIX_LEN - len(ids)))
    return torch.tensor(rows, dtype=torch.long)


def load_variant(art_dir: Path, variant: str, device: torch.device):
    s1, s1_ckpt = load_stage1_checkpoint(str(art_dir / f"stage1_{variant}.pt"), device)
    dicts_norm = get_normalized_dicts(s1.vq)
    ckpt = torch.load(art_dir / f"stage2_v2_{variant}.pt", map_location="cpu", weights_only=False)
    codebook_v = ckpt.get("codebook_vs", int(ckpt["codebook_v"]))
    gen = WMT14OptionAGenerator(
        in_vocab_size=int(ckpt["in_vocab_size"]),
        vqvae_embed_dim=int(s1.embed_dim),
        levels=list(ckpt["levels"]),
        level_kinds=list(ckpt["level_kinds"]),
        codebook_v=codebook_v,
        sparsity=int(ckpt["sparsity"]),
        head_mode=str(ckpt["head_mode"]),
        prefix_len=int(ckpt["prefix_len"]),
        n_embd=int(ckpt["n_embd"]),
        n_layer=int(ckpt["n_layer"]),
        n_head=int(ckpt["n_head"]),
        dropout=0.0,
    ).to(device)
    gen.load_state_dict(ckpt["state_dict"], strict=True)
    gen.eval()
    coh = float(ckpt.get("coherence_thresh", s1_ckpt.get("coherence_thresh", 0.60)))
    return s1, gen, dicts_norm, coh


@torch.inference_mode()
def translate_all(
    gen: WMT14OptionAGenerator,
    frozen_s1,
    prefix_ids: torch.Tensor,
    tok,
    pad_id: int,
    eos_id: int,
    device: torch.device,
    dicts_norm,
    coherence_thresh: float = 0.60,
    soft_ema: bool = True,
    soft_ema_temp: float = 1.0,
    soft_omp: bool = True,
    soft_omp_temp: float = 0.5,
    hard_l0: bool = False,
    cfg_scale: float = 0.0,
    batch_size: int = 64,
) -> tuple[list[str], list[str], float]:
    n = prefix_ids.shape[0]
    vq = frozen_s1.vq
    L_out = vq.levels[-1]
    use_amp = device.type in ("cuda", "mps")
    raw_hyps, ctc_hyps = [], []

    sync_device(device)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        p_b = prefix_ids[start:end].long().to(device)
        B = p_b.shape[0]
        pad_mask = p_b == pad_id

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_prefix = gen.encode_prefix_tokens(p_b)

        h_uncond_prefix, uncond_pad_mask = None, None
        if cfg_scale > 0.0:
            uncond_ids = torch.full_like(p_b, pad_id)
            uncond_ids[:, 0] = int(eos_id)
            uncond_pad_mask = uncond_ids == pad_id
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_uncond_prefix = gen.encode_prefix_tokens(uncond_ids)

        z_hat = torch.zeros(B, L_out, frozen_s1.embed_dim, device=device)
        cur_in = gen.l0_query.expand(B, -1, -1)

        for li in range(len(gen.levels)):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
                h_u = (
                    gen.forward_single_level_hidden(h_uncond_prefix, cur_in, li, prefix_pad_mask=uncond_pad_mask)
                    if h_uncond_prefix is not None
                    else None
                )
            h_out = h_out.float()
            if h_u is not None:
                h_u = h_u.float()

            if gen.level_kinds[li] == "omp":
                res, is_emb = _sample_omp_with_cfg(
                    gen.level_heads[li],
                    h_out,
                    h_u,
                    dicts_norm[li],
                    soft_omp=soft_omp,
                    soft_temp=soft_omp_temp,
                    coherence_thresh=coherence_thresh,
                    cfg_scale=cfg_scale,
                )
                z_hat, next_in = (
                    vq_step_z_hat_from_emb_v2(vq, z_hat, li, res)
                    if is_emb
                    else vq_step_z_hat_v2(vq, z_hat, li, res)
                )
            else:
                logits = gen.level_heads[li](h_out).float()
                if h_u is not None:
                    logits_u = gen.level_heads[li](h_u).float()
                    logits = logits + cfg_scale * (logits - logits_u)
                use_soft_here = soft_ema and not (hard_l0 and li == 0)
                if use_soft_here:
                    probs = (logits / soft_ema_temp).softmax(dim=-1)
                    emb_w = (
                        vq.units[li].embedding.weight.float()
                        if hasattr(vq, "units")
                        else vq.embeddings[li].weight.float()
                    )
                    q_BLC = probs @ emb_w
                    z_hat, next_in = vq_step_z_hat_from_emb_v2(vq, z_hat, li, q_BLC)
                else:
                    pred = logits.argmax(dim=-1)
                    z_hat, next_in = vq_step_z_hat_v2(vq, z_hat, li, pred)
            if next_in is not None:
                cur_in = next_in

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            dec_logits = frozen_s1.decoder(z_hat)
        ids_cpu = dec_logits.argmax(dim=-1).cpu()
        for row in ids_cpu:
            raw_hyps.append(decode_qwen_ids(tok, row, eos_id, pad_id))
            c_ids = collapse_adjacent_tokens(row.tolist(), eos_id, pad_id)
            ctc_hyps.append(tok.decode(c_ids, skip_special_tokens=True).strip())

    sync_device(device)
    return raw_hyps, ctc_hyps, time.perf_counter() - t0


@torch.inference_mode()
def score_gpt2_medium_ppl(gpt_lm, gpt_tok, texts: list[str], device: torch.device, batch_size: int = 32) -> dict:
    use_amp = device.type in ("cuda", "mps")
    tot_nll, tot_tok = 0.0, 0
    sent_ppls = []
    for s_i in range(0, len(texts), batch_size):
        chunk = [t if t.strip() else "." for t in texts[s_i : s_i + batch_size]]
        enc = gpt_tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128)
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
    return {
        "corpus_ppl": round(math.exp(tot_nll / max(tot_tok, 1)), 2),
        "median_sent_ppl": round(float(np.median(sent_ppls)), 2) if sent_ppls else None,
    }


def paired_bootstrap_sacrebleu(cand: list[str], base: list[str], refs: list[str], n_resamples: int = 1000, seed: int = 42) -> dict:
    """Fast sentence-level paired bootstrap for BLEU and chrF++ (cand minus base)."""
    bleu_m = sacrebleu.metrics.BLEU(effective_order=True)
    chrf_m = sacrebleu.metrics.CHRF(word_order=2)
    b_diff = np.array([bleu_m.sentence_score(c, [r]).score - bleu_m.sentence_score(b, [r]).score for c, b, r in zip(cand, base, refs)])
    c_diff = np.array([chrf_m.sentence_score(c, [r]).score - chrf_m.sentence_score(b, [r]).score for c, b, r in zip(cand, base, refs)])

    # Corpus-level delta via exact SacreBLEU + paired bootstrap on sentence-level deltas for CI/p-value
    corp_bleu_delta = sacrebleu.corpus_bleu(cand, [refs]).score - sacrebleu.corpus_bleu(base, [refs]).score
    corp_chrf_delta = sacrebleu.corpus_chrf(cand, [refs], word_order=2).score - sacrebleu.corpus_chrf(base, [refs], word_order=2).score

    rng = np.random.default_rng(seed)
    n = len(refs)
    idx = rng.integers(0, n, size=(n_resamples, n))

    def _stats(arr, corp_d):
        boot = arr[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_two = min(1.0, 2.0 * min(float((boot <= 0.0).mean()), float((boot >= 0.0).mean())))
        return {
            "corpus_delta": round(float(corp_d), 2),
            "sent_mean_delta": round(float(arr.mean()), 2),
            "sent_ci95": [round(float(lo), 2), round(float(hi), 2)],
            "p_two_sided": round(p_two, 4),
        }

    return {"bleu": _stats(b_diff, corp_bleu_delta), "chrf": _stats(c_diff, corp_chrf_delta)}


def grade_hyps(hyps: list[str], refs: list[str], dt: float, gpt_lm, gpt_tok, device) -> dict:
    bleu_c = sacrebleu.corpus_bleu(hyps, [refs]).score
    bleu_lc = sacrebleu.corpus_bleu(hyps, [refs], lowercase=True).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    health = text_health_metrics(hyps)
    out = {
        "bleu": round(float(bleu_c), 2),
        "bleu_lc": round(float(bleu_lc), 2),
        "chrf": round(float(chrf), 2),
        "word_repeat_rate": health["word_repeat_rate"],
        "word_entropy_H": health["word_entropy_H"],
        "ms_per_sent": round(dt * 1000.0 / len(refs), 2),
    }
    if gpt_lm is not None and gpt_tok is not None:
        ppl = score_gpt2_medium_ppl(gpt_lm, gpt_tok, hyps, device)
        out["ppl"] = ppl["corpus_ppl"]
        out["median_ppl"] = ppl["median_sent_ppl"]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ood-json", default=str(ROOT / "artifacts/wmt14_fren_v2/ood_control_sets.json"))
    p.add_argument("--out-json", default=str(ROOT / "artifacts/wmt14_fren_v2/tier2_ood_control_results.json"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-n", type=int, default=0, help="Optional cap per dataset (0 = full)")
    args = p.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = pick_device()
    art_dir = ROOT / "artifacts/wmt14_fren_v2"
    tok, eos_id, pad_id = get_qwen_tokenizer()

    with open(args.ood_json) as f:
        ood_sets = json.load(f)

    encoded = {}
    for ds_name, ds in ood_sets.items():
        srcs = ds["sources"][: args.max_n] if args.max_n > 0 else ds["sources"]
        refs = ds["references"][: args.max_n] if args.max_n > 0 else ds["references"]
        encoded[ds_name] = (encode_french_sources(tok, srcs, pad_id), srcs, refs)
        print(f"[ood] {ds_name:20s} N={len(srcs):4d}", flush=True)

    configs = {
        "k8_s2_v2k": [
            ("cfg0_shipped_Te085_To070", dict(soft_ema=True, soft_ema_temp=0.85, soft_omp=True, soft_omp_temp=0.70, hard_l0=False, cfg_scale=0.0)),
            ("cfg025_Te100_To050", dict(soft_ema=True, soft_ema_temp=1.0, soft_omp=True, soft_omp_temp=0.50, hard_l0=False, cfg_scale=0.25)),
        ],
        "k11_ema": [
            ("cfg0_hardL0_soft", dict(soft_ema=True, soft_ema_temp=1.0, soft_omp=False, hard_l0=True, cfg_scale=0.0)),
            ("cfg025_hardL0_soft", dict(soft_ema=True, soft_ema_temp=1.0, soft_omp=False, hard_l0=True, cfg_scale=0.25)),
        ],
    }

    report: dict = {"device": str(device), "ref_ppls": {}, "datasets": {k: {"n": len(v[1]), "description": ood_sets[k]["description"], "results": {}, "paired_deltas": {}} for k, v in encoded.items()}}
    cached_raw: dict[str, dict[str, list[str]]] = {k: {} for k in encoded}
    cached_ctc: dict[str, dict[str, list[str]]] = {k: {} for k in encoded}

    # Phase A: Generate & grade BLEU/chrF++/rep one model at a time (zero MPS contention with GPT-2-Medium!)
    for variant in ("k8_s2_v2k", "k11_ema"):
        print(f"\n=== LOADING {variant} ===", flush=True)
        s1, gen, dicts_norm, coh = load_variant(art_dir, variant, device)
        for ds_name, (p_ids, srcs, refs) in encoded.items():
            for cfg_name, kw in configs[variant]:
                bs_eff = max(16, args.batch_size // 2) if kw.get("cfg_scale", 0.0) > 0 else args.batch_size
                raw_h, ctc_h, dt = translate_all(
                    gen, s1, p_ids, tok, pad_id, eos_id, device, dicts_norm,
                    coherence_thresh=coh, batch_size=bs_eff, **kw,
                )
                m_raw = grade_hyps(raw_h, refs, dt, None, None, device)
                m_ctc = grade_hyps(ctc_h, refs, dt, None, None, device)
                key = f"{variant}__{cfg_name}"
                report["datasets"][ds_name]["results"][key] = {"raw": m_raw, "ctc": m_ctc}
                cached_raw[ds_name][key] = raw_h
                cached_ctc[ds_name][key] = ctc_h
                print(
                    f"  [{ds_name:18s} | {key:36s}] "
                    f"RAW={m_raw['bleu']:5.2f} ({m_raw['bleu_lc']:5.2f} lc) / chrF {m_raw['chrf']:5.2f} / rep {m_raw['word_repeat_rate']*100:4.2f}% | "
                    f"CTC={m_ctc['bleu']:5.2f} ({m_ctc['bleu_lc']:5.2f} lc) / chrF {m_ctc['chrf']:5.2f} / rep {m_ctc['word_repeat_rate']*100:4.2f}% ({m_ctc['ms_per_sent']:.1f} ms/s)",
                    flush=True,
                )
                if device.type == "mps":
                    torch.mps.empty_cache()
        del s1, gen, dicts_norm
        if device.type == "mps":
            torch.mps.empty_cache()

    # Phase B: Score GPT-2-Medium PPL cleanly with all translators freed from MPS!
    print("\n=== SCORING GPT-2-MEDIUM PPL ===", flush=True)
    gpt_tok = AutoTokenizer.from_pretrained("gpt2-medium", local_files_only=True)
    gpt_tok.pad_token = gpt_tok.eos_token
    gpt_lm = AutoModelForCausalLM.from_pretrained("gpt2-medium", local_files_only=True).to(device).eval()
    for ds_name, (_, _, refs) in encoded.items():
        report["ref_ppls"][ds_name] = score_gpt2_medium_ppl(gpt_lm, gpt_tok, refs, device)["corpus_ppl"]
        print(f"  [ref PPL] {ds_name:18s} = {report['ref_ppls'][ds_name]}", flush=True)
        for key in cached_ctc[ds_name]:
            p_raw = score_gpt2_medium_ppl(gpt_lm, gpt_tok, cached_raw[ds_name][key], device)
            p_ctc = score_gpt2_medium_ppl(gpt_lm, gpt_tok, cached_ctc[ds_name][key], device)
            report["datasets"][ds_name]["results"][key]["raw"]["ppl"] = p_raw["corpus_ppl"]
            report["datasets"][ds_name]["results"][key]["raw"]["median_ppl"] = p_raw["median_sent_ppl"]
            report["datasets"][ds_name]["results"][key]["ctc"]["ppl"] = p_ctc["corpus_ppl"]
            report["datasets"][ds_name]["results"][key]["ctc"]["median_ppl"] = p_ctc["median_sent_ppl"]
            print(f"  [PPL] {ds_name:18s} | {key:36s} | RAW={p_raw['corpus_ppl']:6.2f} | CTC={p_ctc['corpus_ppl']:6.2f}", flush=True)
    del gpt_lm
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n=== PAIRED BOOTSTRAP SIGNIFICANCE (k8_s2_v2k vs k11_ema, CTC, 1,000 resamples) ===", flush=True)
    for ds_name, (_, _, refs) in encoded.items():
        for label, k8_k, k11_k in [
            ("CFG0_shipped_vs_k11_CFG0", "k8_s2_v2k__cfg0_shipped_Te085_To070", "k11_ema__cfg0_hardL0_soft"),
            ("CFG025_vs_k11_CFG025", "k8_s2_v2k__cfg025_Te100_To050", "k11_ema__cfg025_hardL0_soft"),
        ]:
            d = paired_bootstrap_sacrebleu(cached_ctc[ds_name][k8_k], cached_ctc[ds_name][k11_k], refs)
            report["datasets"][ds_name]["paired_deltas"][label] = d
            print(
                f"  [{ds_name:18s} | {label:25s}] "
                f"ΔBLEU={d['bleu']['corpus_delta']:+.2f} (sent {d['bleu']['sent_mean_delta']:+.2f} {d['bleu']['sent_ci95']} p={d['bleu']['p_two_sided']:.4f}) | "
                f"ΔchrF++={d['chrf']['corpus_delta']:+.2f} (sent {d['chrf']['sent_mean_delta']:+.2f} {d['chrf']['sent_ci95']} p={d['chrf']['p_two_sided']:.4f})",
                flush=True,
            )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[tier2-ood] ALL DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
