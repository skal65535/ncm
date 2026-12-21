"""Track C4: Deep Generation Quality Audit on Saved XSum and CNN/DailyMail Models.

Evaluates all saved Stage 2 checkpoints (N=256 held-out test articles, both Greedy T=0.0
and Sampled T=0.7) with metrics beyond ROUGE:
  - Distinct-1 / Distinct-2 / Distinct-3 (corpus-level n-gram lexical diversity)
  - Bigram repeat rate & adjacent word-repeat rate
  - External GPT-2-Medium (355M) Fluency PPL (median & mean token-weighted NLL)
  - Semantic Cosine Similarity to gold reference (mean-pooled last hidden state of frozen GPT-2-Medium)
  - ROUGE-1 / ROUGE-2 / ROUGE-L (verified side-by-side)

Saves full results to `artifacts/track_c/c4_quality_audit.json`.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer
from transformers import GPT2LMHeadModel, GPT2Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sncm.generators.xsum import (
    PREFIX_LEN,
    S2_DROPOUT,
    S2_N_EMBD,
    S2_N_HEAD,
    S2_N_LAYER,
    XSumNextConceptGenerator,
    decode_summary_ids,
    encode_prefix_with_gpt2,
    get_tokenizer,
    load_stage1_checkpoint as load_s1_xsum,
    sample_logits,
    text_health_metrics,
    vq_step_z_hat,
)
from sncm.generators.multi_atom import (
    MultiAtomXSumGenerator,
    get_normalized_dicts,
    load_stage1_checkpoint as load_s1_track_a,
    pick_device,
)


def distinct_n(texts, n):
    total = 0
    uniq = set()
    for t in texts:
        ws = t.lower().split()
        for i in range(len(ws) - n + 1):
            uniq.add(tuple(ws[i:i + n]))
            total += 1
    return round(len(uniq) / max(total, 1), 4)


def bigram_repeat_rate(texts):
    """Fraction of bigrams in a summary that already appeared earlier in the same summary."""
    hits, total = 0, 0
    for t in texts:
        ws = t.lower().split()
        seen = set()
        for i in range(len(ws) - 1):
            bg = (ws[i], ws[i + 1])
            total += 1
            if bg in seen:
                hits += 1
            seen.add(bg)
    return round(hits / max(total, 1), 4)


@torch.no_grad()
def gpt2_medium_fluency_and_sim(lm_med, tok, preds, refs, device, batch_size=32):
    """Compute token-weighted GPT-2-Medium PPL and mean-pooled semantic cosine similarity."""
    total_nll = 0.0
    total_toks = 0
    per_doc_ppls = []
    sims = []

    use_amp = device.type in ("mps", "cuda")

    def encode_texts(text_list):
        encs = [tok.encode(t if t.strip() else ".", add_special_tokens=False)[:96] for t in text_list]
        encs = [e if len(e) >= 2 else [tok.eos_token_id, tok.eos_token_id] for e in encs]
        max_l = max(len(e) for e in encs)
        ids = torch.full((len(encs), max_l), tok.eos_token_id, dtype=torch.long)
        mask = torch.zeros((len(encs), max_l), dtype=torch.long)
        for i, e in enumerate(encs):
            ids[i, :len(e)] = torch.tensor(e, dtype=torch.long)
            mask[i, :len(e)] = 1
        return ids.to(device), mask.to(device)

    for start in range(0, len(preds), batch_size):
        p_batch = preds[start:start + batch_size]
        r_batch = refs[start:start + batch_size]
        p_ids, p_mask = encode_texts(p_batch)
        r_ids, r_mask = encode_texts(r_batch)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            p_out = lm_med(input_ids=p_ids, attention_mask=p_mask, output_hidden_states=True)
            r_out = lm_med.transformer(input_ids=r_ids, attention_mask=r_mask)

        # Fluency NLL on valid non-pad prediction tokens
        logits = p_out.logits[:, :-1, :].float()
        labels = p_ids[:, 1:]
        valid = p_mask[:, 1:].bool()
        tok_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="none")
        tok_loss = tok_loss.view_as(labels)
        for i in range(labels.shape[0]):
            m = valid[i]
            n_t = int(m.sum().item())
            if n_t > 0:
                doc_nll = float(tok_loss[i][m].sum().item())
                total_nll += doc_nll
                total_toks += n_t
                per_doc_ppls.append(math.exp(min(doc_nll / n_t, 20.0)))

        # Mean-pooled last hidden state cosine similarity vs gold reference
        p_h = p_out.hidden_states[-1].float()
        r_h = r_out.last_hidden_state.float()
        p_vec = (p_h * p_mask.unsqueeze(-1)).sum(dim=1) / p_mask.sum(dim=1, keepdim=True).clamp_min(1)
        r_vec = (r_h * r_mask.unsqueeze(-1)).sum(dim=1) / r_mask.sum(dim=1, keepdim=True).clamp_min(1)
        cos = F.cosine_similarity(p_vec, r_vec, dim=-1).cpu().tolist()
        sims.extend(cos)

    return {
        "gpt2m_ppl": round(math.exp(min(total_nll / max(total_toks, 1), 20.0)), 1),
        "gpt2m_median_ppl": round(float(np.median(per_doc_ppls)), 1) if per_doc_ppls else 0.0,
        "sem_cos_sim": round(float(np.mean(sims)), 4) if sims else 0.0,
    }


@torch.no_grad()
def generate_all(
    kind, s2_path, test_docs, gpt2, tok, device,
    temperature=0.0, tail_temperature=None, n_eval=256, batch_size=32,
):
    ckpt = torch.load(s2_path, map_location="cpu", weights_only=False)
    s1_path = ckpt["stage1_ckpt"]
    if not os.path.isabs(s1_path):
        s1_path = os.path.join(ROOT, s1_path)
    frozen_s1, _ = (load_s1_xsum if kind == "std" else load_s1_track_a)(s1_path, device)
    levels = list(ckpt["levels"])
    level_kinds = list(ckpt["level_kinds"])
    L_out = levels[-1]
    use_amp = device.type in ("mps", "cuda")

    if kind == "std":
        gen = XSumNextConceptGenerator(
            vqvae_embed_dim=frozen_s1.embed_dim,
            levels=levels,
            level_kinds=level_kinds,
            codebook_v=ckpt["codebook_v"],
            prefix_len=PREFIX_LEN,
            n_embd=S2_N_EMBD,
            n_layer=S2_N_LAYER,
            n_head=S2_N_HEAD,
            dropout=S2_DROPOUT,
        ).to(device).eval()
        gen.load_state_dict(ckpt["state_dict"])
        dicts_norm = None
    else:
        gen = MultiAtomXSumGenerator(
            vqvae_embed_dim=frozen_s1.embed_dim,
            levels=levels,
            level_kinds=level_kinds,
            codebook_v=ckpt["codebook_v"],
            sparsity=int(ckpt["sparsity"]),
            head_mode=ckpt["head_mode"],
            prefix_len=PREFIX_LEN,
            n_embd=S2_N_EMBD,
            n_layer=S2_N_LAYER,
            n_head=S2_N_HEAD,
            dropout=S2_DROPOUT,
        ).to(device).eval()
        gen.load_state_dict(ckpt["state_dict"])
        dicts_norm = get_normalized_dicts(frozen_s1.vq)
        coh = float(ckpt["coherence_thresh"])
        clamp_nonneg = bool(ckpt["clamp_nonneg"])

    preds_text = []
    for start in range(0, n_eval, batch_size):
        prefix_ids = test_docs[start:start + batch_size].long().to(device)
        B = prefix_ids.shape[0]
        prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, prefix_ids, device)
        h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
        g_cpu = torch.Generator(device=device if device.type != "mps" else "cpu")
        g_cpu.manual_seed(42 + start)

        z_hat = torch.zeros(B, L_out, frozen_s1.embed_dim, device=device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        for li in range(len(levels)):
            if kind == "std":
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    out = gen.forward_single_level(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
                if level_kinds[li] == "omp":
                    logits, alpha_pred = out
                    if temperature > 0.0 and device.type == "mps":
                        idx = sample_logits(logits.cpu(), temperature=temperature, top_p=0.9, generator=g_cpu).to(device)
                    else:
                        idx = sample_logits(logits, temperature=temperature, top_p=0.9, generator=g_cpu)
                    pred = (idx.unsqueeze(-1), alpha_pred.float().clamp_min(0.0))
                else:
                    if temperature > 0.0 and device.type == "mps":
                        pred = sample_logits(out.cpu(), temperature=temperature, top_p=0.9, generator=g_cpu).to(device)
                    else:
                        pred = sample_logits(out, temperature=temperature, top_p=0.9, generator=g_cpu)
            else:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
                if level_kinds[li] == "omp":
                    pred = gen.level_heads[li].sample_level(
                        h_out, dicts_norm[li], temperature=temperature, top_p=0.9,
                        generator=g_cpu, coherence_thresh=coh, clamp_nonneg=clamp_nonneg,
                        tail_temperature=tail_temperature,
                    )
                else:
                    logits = gen.level_heads[li](h_out)
                    if temperature > 0.0 and device.type == "mps":
                        pred = sample_logits(logits.cpu(), temperature=temperature, top_p=0.9, generator=g_cpu).to(device)
                    else:
                        pred = sample_logits(logits, temperature=temperature, top_p=0.9, generator=g_cpu)
            z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
            if next_in is not None:
                cur_in = next_in

        tok_ids = frozen_s1.decoder(z_hat).argmax(dim=-1).cpu()
        for row in tok_ids:
            preds_text.append(decode_summary_ids(tok, row))
    return preds_text


def main():
    os.makedirs(os.path.join(ROOT, "artifacts", "track_c"), exist_ok=True)
    device = pick_device()
    tok = get_tokenizer()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    print(f"[C4] Loading GPT-2 124M prefix encoder & GPT-2-Medium 355M evaluator on {device}...", flush=True)
    gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(device).eval()
    lm_med = GPT2LMHeadModel.from_pretrained("gpt2-medium", local_files_only=True).to(device).eval()

    xsum_data = torch.load(os.path.join(ROOT, "artifacts", "xsum_exp", "xsum_tokens.pt"), map_location="cpu", weights_only=True)
    with open(os.path.join(ROOT, "artifacts", "xsum_exp", "test_samples_500.json")) as f:
        xsum_refs = [m["summary"] for m in json.load(f)][:256]

    cnndm_data = torch.load(os.path.join(ROOT, "artifacts", "cnndm_exp", "cnndm_tokens.pt"), map_location="cpu", weights_only=True)
    with open(os.path.join(ROOT, "artifacts", "cnndm_exp", "test_samples_500.json")) as f:
        cnndm_refs = [m["summary"] for m in json.load(f)][:256]

    specs = [
        ("xsum", "K=9 EMA baseline (s0)", "std", "artifacts/xsum_exp/stage2_baseline.pt"),
        ("xsum", "K=9 s=1 hybrid_v4 (s0)", "std", "artifacts/xsum_exp/stage2_hybrid_signed_v4.pt"),
        ("xsum", "K=9 A1 s=2 indep (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_a1_chol_s2_indep.pt"),
        ("xsum", "K=9 A1 s=2 coupled (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_a1_chol_s2_coupled.pt"),
        ("xsum", "K=6 A2 EMA control (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_a2_k6_ema.pt"),
        ("xsum", "K=6 A2 s=2 coupled (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_a2_k6_chol_s2_coupled.pt"),
        ("xsum", "K=6 s=4 coupled (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_s4_k6_coupled_s0.pt"),
        ("xsum", "K=5 s=4 coupled (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_s4_k5_coupled_s0.pt"),
        ("xsum", "K=5 s=4 shared (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_s4_k5_shared_s0.pt"),
        ("xsum", "K=5 s=6 shared (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_s6_k5_shared_s0.pt"),
        ("xsum", "K=5 s=8 shared (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_s8_k5_shared_s0.pt"),
        ("xsum", "K=4 s=4 coupled (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_s4_k4_coupled_s0.pt"),
        ("xsum", "K=4 s=4 shared (s0)", "track_a", "artifacts/track_a_omp_s2/stage2_s4_k4_shared_s0.pt"),
        ("cnndm", "CNN/DM K=9 EMA baseline", "std", "artifacts/cnndm_exp/stage2_baseline.pt"),
        ("cnndm", "CNN/DM K=9 s=1 hybrid", "std", "artifacts/cnndm_exp/stage2_hybrid_signed.pt"),
        ("cnndm", "CNN/DM K=6 A3 s=2 coupled", "track_a", "artifacts/track_a_cnndm_s2/stage2_a3_cnndm_k6_chol_s2_coupled.pt"),
        ("cnndm", "CNN/DM K=5 s=4 coupled", "track_a", "artifacts/track_a_cnndm_s2/stage2_s4_cnndm_k5_coupled_s0.pt"),
        ("cnndm", "CNN/DM K=6 4+2 s=4 coupled", "track_a", "artifacts/track_a_cnndm_s2/stage2_s4_cnndm_k6_4e2o_coupled_s0.pt"),
    ]

    out_path = os.path.join(ROOT, "artifacts", "track_c", "c4_quality_audit.json")
    resume = "--resume" in sys.argv[1:]
    results = {}
    if resume and os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
    t0 = time.time()
    for ds, name, kind, rel_path in specs:
        full_path = os.path.join(ROOT, rel_path)
        if not os.path.exists(full_path):
            print(f"[skip] {name}: missing {rel_path}", flush=True)
            continue
        docs = xsum_data["test_docs"] if ds == "xsum" else cnndm_data["test_docs"]
        refs = xsum_refs if ds == "xsum" else cnndm_refs
        modes = [("greedy", 0.0, None), ("sampled", 0.7, None)]
        if kind == "track_a":
            ckpt_meta = torch.load(full_path, map_location="cpu", weights_only=False)
            if int(ckpt_meta.get("sparsity", 1)) > 1:
                modes.append(("tail_greedy", 0.7, 0.0))
        results.setdefault(name, {})
        for mode, temp, tail_temp in modes:
            if resume and mode in results[name]:
                continue
            preds = generate_all(
                kind, full_path, docs, gpt2, tok, device,
                temperature=temp, tail_temperature=tail_temp, n_eval=256,
            )
            r1, r2, rL = [], [], []
            for p, r in zip(preds, refs):
                sc = scorer.score(r, p)
                r1.append(sc["rouge1"].fmeasure * 100.0)
                r2.append(sc["rouge2"].fmeasure * 100.0)
                rL.append(sc["rougeL"].fmeasure * 100.0)
            health = text_health_metrics(preds)
            flu = gpt2_medium_fluency_and_sim(lm_med, tok, preds, refs, device)
            entry = {
                "rouge1": round(float(np.mean(r1)), 2),
                "rouge2": round(float(np.mean(r2)), 2),
                "rougeL": round(float(np.mean(rL)), 2),
                "distinct1": distinct_n(preds, 1),
                "distinct2": distinct_n(preds, 2),
                "distinct3": distinct_n(preds, 3),
                "bigram_repeat": bigram_repeat_rate(preds),
                **health,
                **flu,
            }
            results[name][mode] = entry
            print(
                f"[C4] {name:26s} {mode:11s} | R1/2/L={entry['rouge1']:5.2f}/{entry['rouge2']:4.2f}/{entry['rougeL']:5.2f} "
                f"| D2={entry['distinct2']:.3f} D3={entry['distinct3']:.3f} bgRep={entry['bigram_repeat']*100:4.1f}% "
                f"| GPT2M-PPL={entry['gpt2m_ppl']:6.1f} | SemCos={entry['sem_cos_sim']:.4f}",
                flush=True,
            )

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[C4] Done in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
