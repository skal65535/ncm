"""Apples-to-apples uncontended MPS inference latency benchmark for Track A models.

Measures both end-to-end latency (GPT-2 prefix + K-level NCM rollout + Stage 1 decoder)
and NCM-rollout-only latency (K sequential levels + decoder, excluding shared frozen GPT-2)
over 256 held-out XSum test articles (batch size 32) after warmup.
"""
import json
import os
import sys
import time

import torch
from transformers import GPT2Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sncm.generators.xsum import (
    XSumNextConceptGenerator,
    encode_prefix_with_gpt2,
    load_stage1_checkpoint as load_s1_xsum,
    vq_level_kinds,
    vq_step_z_hat,
    S1_CODEBOOK_V,
    PREFIX_LEN,
    S2_N_EMBD,
    S2_N_LAYER,
    S2_N_HEAD,
    S2_DROPOUT,
    SUMMARY_LEN,
)
from sncm.generators.multi_atom import (
    MultiAtomXSumGenerator,
    get_normalized_dicts,
    load_stage1_checkpoint as load_s1_track_a,
    pick_device,
    sync_device,
)


@torch.no_grad()
def bench_xsum_s1_or_ema(s2_path, test_docs, gpt2, device, batch_size=32, n_eval=256):
    ckpt = torch.load(s2_path, map_location="cpu", weights_only=False)
    s1_path = ckpt["stage1_ckpt"]
    frozen_s1, _ = load_s1_xsum(s1_path, device)
    levels = list(ckpt["levels"])
    kinds = list(ckpt["level_kinds"])
    gen = XSumNextConceptGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=kinds,
        codebook_v=ckpt["codebook_v"],
        prefix_len=PREFIX_LEN,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
    ).to(device).eval()
    gen.load_state_dict(ckpt["state_dict"])
    use_amp = device.type in ("mps", "cuda")

    def run_once(prefix_ids):
        B = prefix_ids.shape[0]
        prefix_ids = prefix_ids.long().to(device)
        t0 = time.perf_counter()
        prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, prefix_ids, device)
        sync_device(device)
        t_ncm0 = time.perf_counter()
        h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
        z_hat = torch.zeros(B, SUMMARY_LEN, frozen_s1.embed_dim, device=device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        for li in range(len(levels)):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = gen.forward_single_level(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
            if kinds[li] == "omp":
                logits, alpha_pred = out
                idx = logits.argmax(dim=-1)
                pred = (idx.unsqueeze(-1), alpha_pred.float().clamp_min(0.0))
            else:
                pred = out.argmax(dim=-1)
            z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
            if next_in is not None:
                cur_in = next_in
        _ = frozen_s1.decoder(z_hat).argmax(dim=-1)
        sync_device(device)
        t1 = time.perf_counter()
        return t1 - t0, t1 - t_ncm0

    # Warmup
    for _ in range(2):
        run_once(test_docs[:batch_size])

    tot_s, ncm_s = 0.0, 0.0
    for start in range(0, n_eval, batch_size):
        dt, dn = run_once(test_docs[start:start + batch_size])
        tot_s += dt
        ncm_s += dn
    n_s1 = sum(p.numel() for p in frozen_s1.parameters()) / 1e6
    n_s2 = sum(p.numel() for p in gen.parameters()) / 1e6
    return {
        "K": len(levels),
        "s1_params_M": round(n_s1, 2),
        "s2_params_M": round(n_s2, 2),
        "total_params_M": round(n_s1 + n_s2, 2),
        "e2e_ms_per_sum": round(1000.0 * tot_s / n_eval, 2),
        "ncm_ms_per_sum": round(1000.0 * ncm_s / n_eval, 2),
        "e2e_sum_per_s": round(n_eval / tot_s, 1),
        "ncm_sum_per_s": round(n_eval / ncm_s, 1),
    }


@torch.no_grad()
def bench_track_a(s2_path, test_docs, gpt2, device, batch_size=32, n_eval=256):
    ckpt = torch.load(s2_path, map_location="cpu", weights_only=False)
    frozen_s1, _ = load_s1_track_a(ckpt["stage1_ckpt"], device)
    levels = list(ckpt["levels"])
    kinds = list(ckpt["level_kinds"])
    sparsity = int(ckpt["sparsity"])
    coh = float(ckpt["coherence_thresh"])
    clamp_nonneg = bool(ckpt["clamp_nonneg"])
    dicts_norm = get_normalized_dicts(frozen_s1.vq)

    gen = MultiAtomXSumGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=kinds,
        codebook_v=ckpt["codebook_v"],
        sparsity=sparsity,
        head_mode=ckpt["head_mode"],
        prefix_len=PREFIX_LEN,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
    ).to(device).eval()
    gen.load_state_dict(ckpt["state_dict"])
    use_amp = device.type in ("mps", "cuda")

    def run_once(prefix_ids):
        B = prefix_ids.shape[0]
        prefix_ids = prefix_ids.long().to(device)
        t0 = time.perf_counter()
        prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, prefix_ids, device)
        sync_device(device)
        t_ncm0 = time.perf_counter()
        h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
        z_hat = torch.zeros(B, SUMMARY_LEN, frozen_s1.embed_dim, device=device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        for li in range(len(levels)):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
            if kinds[li] == "omp":
                sup, alp = gen.level_heads[li].sample_level(
                    h_out, dicts_norm[li], temperature=0.0,
                    coherence_thresh=coh, clamp_nonneg=clamp_nonneg,
                )
                pred = (sup, alp)
            else:
                pred = gen.level_heads[li](h_out).argmax(dim=-1)
            z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
            if next_in is not None:
                cur_in = next_in
        _ = frozen_s1.decoder(z_hat).argmax(dim=-1)
        sync_device(device)
        t1 = time.perf_counter()
        return t1 - t0, t1 - t_ncm0

    for _ in range(2):
        run_once(test_docs[:batch_size])

    tot_s, ncm_s = 0.0, 0.0
    for start in range(0, n_eval, batch_size):
        dt, dn = run_once(test_docs[start:start + batch_size])
        tot_s += dt
        ncm_s += dn
    n_s1 = sum(p.numel() for p in frozen_s1.parameters()) / 1e6
    n_s2 = sum(p.numel() for p in gen.parameters()) / 1e6
    return {
        "K": len(levels),
        "s1_params_M": round(n_s1, 2),
        "s2_params_M": round(n_s2, 2),
        "total_params_M": round(n_s1 + n_s2, 2),
        "e2e_ms_per_sum": round(1000.0 * tot_s / n_eval, 2),
        "ncm_ms_per_sum": round(1000.0 * ncm_s / n_eval, 2),
        "e2e_sum_per_s": round(n_eval / tot_s, 1),
        "ncm_sum_per_s": round(n_eval / ncm_s, 1),
    }


def main():
    device = pick_device()
    data = torch.load(os.path.join(ROOT, "artifacts", "xsum_exp", "xsum_tokens.pt"), map_location="cpu", weights_only=True)
    test_docs = data["test_docs"]
    gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(device).eval()

    models = [
        ("K=9 baseline EMA", "xsum", os.path.join(ROOT, "artifacts", "xsum_exp", "stage2_baseline.pt")),
        ("K=9 hybrid s=1", "xsum", os.path.join(ROOT, "artifacts", "xsum_exp", "stage2_hybrid_signed_v4.pt")),
        ("K=9 A1 s=2 indep", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_a1_chol_s2_indep.pt")),
        ("K=9 A1 s=2 coupled", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_a1_chol_s2_coupled.pt")),
        ("K=6 A2 EMA control", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_a2_k6_ema.pt")),
        ("K=6 A2 s=2 coupled", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_a2_k6_chol_s2_coupled.pt")),
        ("K=6 s=4 coupled", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k6_coupled_s0.pt")),
        ("K=5 s=4 coupled", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k5_coupled_s0.pt")),
        ("K=5 s=4 shared", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k5_shared_s0.pt")),
        ("K=5 s=6 shared", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s6_k5_shared_s0.pt")),
        ("K=5 s=8 shared", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s8_k5_shared_s0.pt")),
        ("K=4 s=4 coupled", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k4_coupled_s0.pt")),
        ("K=4 s=4 shared", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k4_shared_s0.pt")),
    ]

    # Warm up MPS clocks/shaders before timing the first model
    if os.path.exists(models[0][2]):
        _ = bench_xsum_s1_or_ema(models[0][2], test_docs, gpt2, device)

    results = {}
    for name, kind, path in models:
        if not os.path.exists(path):
            print(f"[skip] {name}: {path} not found", flush=True)
            continue
        res = bench_xsum_s1_or_ema(path, test_docs, gpt2, device) if kind == "xsum" else bench_track_a(path, test_docs, gpt2, device)
        results[name] = res
        print(
            f"[bench] {name:22s} K={res['K']} params={res['total_params_M']:5.2f}M "
            f"e2e={res['e2e_ms_per_sum']:5.2f}ms/sum ({res['e2e_sum_per_s']:5.1f}/s) "
            f"ncm_only={res['ncm_ms_per_sum']:5.2f}ms/sum ({res['ncm_sum_per_s']:5.1f}/s)",
            flush=True,
        )

    out_path = os.path.join(ROOT, "artifacts", "track_a_omp_s2", "latency_benchmark.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[bench] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
