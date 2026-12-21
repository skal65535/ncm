"""Measure static weight+buffer footprint, inference peak MPS memory, and Stage 2 training peak MPS memory.

Apples-to-apples comparison across XSum K=9 EMA baseline and depth-cut multi-atom OMP checkpoints
at batch size 32 on Apple Metal GPU (MPS).
"""
import gc
import os
import sys
import time
import torch
import torch.nn.functional as F
from transformers import GPT2Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sncm.generators.xsum import (
    PREFIX_LEN, SUMMARY_LEN, S2_N_EMBD, S2_N_LAYER, S2_N_HEAD, S2_DROPOUT,
    XSumNextConceptGenerator, encode_prefix_with_gpt2,
    load_stage1_checkpoint as load_stage1, vq_step_z_hat,
)
from sncm.generators.multi_atom import (
    MultiAtomXSumGenerator, load_stage1_checkpoint as load_s1_track_a, get_normalized_dicts,
)


def mps_sync_mem():
    torch.mps.synchronize()
    cur = torch.mps.current_allocated_memory() / (1024 ** 2)
    drv = torch.mps.driver_allocated_memory() / (1024 ** 2)
    return cur, drv


def reset_mps():
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()
    torch.mps.synchronize()


def module_bytes_mb(mod):
    p_bytes = sum(p.numel() * p.element_size() for p in mod.parameters())
    b_bytes = sum(b.numel() * b.element_size() for b in mod.buffers())
    p_count = sum(p.numel() for p in mod.parameters()) / 1e6
    return p_count, p_bytes / (1024 ** 2), b_bytes / (1024 ** 2)


def measure_one(name, kind, s2_path, test_docs, gpt2, device, bs=32):
    reset_mps()
    base_cur, _ = mps_sync_mem()

    ckpt = torch.load(s2_path, map_location="cpu", weights_only=False)
    if kind == "xsum":
        frozen_s1, _ = load_stage1(ckpt["stage1_ckpt"], device)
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
        ).to(device)
        gen.load_state_dict(ckpt["state_dict"])
        dicts_norm = None
    else:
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
        ).to(device)
        gen.load_state_dict(ckpt["state_dict"])

    s1_p, s1_pmb, s1_bmb = module_bytes_mb(frozen_s1)
    s2_p, s2_pmb, s2_bmb = module_bytes_mb(gen)

    # 1) Inference peak allocated MPS memory
    gen.eval()
    prefix_ids = test_docs[:bs].long().to(device)
    with torch.no_grad():
        prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, prefix_ids, device)
    torch.mps.synchronize()
    inf_base, _ = mps_sync_mem()

    inf_peak = inf_base
    with torch.no_grad():
        for _ in range(3):
            h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
            z_hat = torch.zeros(bs, SUMMARY_LEN, frozen_s1.embed_dim, device=device)
            cur_in = gen.l0_query.expand(bs, -1, -1)
            for li in range(len(levels)):
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    if kind == "xsum":
                        out = gen.forward_single_level(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
                    else:
                        h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
                cur_m, _ = mps_sync_mem()
                if cur_m > inf_peak:
                    inf_peak = cur_m
                if kind == "xsum":
                    if kinds[li] == "omp":
                        logits, alpha_pred = out
                        pred = (logits.argmax(dim=-1).unsqueeze(-1), alpha_pred.float().clamp_min(0.0))
                    else:
                        pred = out.argmax(dim=-1)
                else:
                    if kinds[li] == "omp":
                        pred = gen.level_heads[li].sample_level(
                            h_out, dicts_norm[li], temperature=0.0,
                            coherence_thresh=coh, clamp_nonneg=clamp_nonneg,
                        )
                    else:
                        pred = gen.level_heads[li](h_out).argmax(dim=-1)
                z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, pred)
                if next_in is not None:
                    cur_in = next_in
                cur_m, _ = mps_sync_mem()
                if cur_m > inf_peak:
                    inf_peak = cur_m
            dec_logits = frozen_s1.decoder(z_hat)
            cur_m, _ = mps_sync_mem()
            if cur_m > inf_peak:
                inf_peak = cur_m
            _ = dec_logits.argmax(dim=-1)
            del dec_logits, h_prefix, z_hat, cur_in

    # 2) Stage 2 training forward+backward peak memory and step time (bs=32)
    gen.train()
    T = sum(levels)
    x_target = torch.randn(bs, T, frozen_s1.embed_dim, device=device)
    if kind == "xsum":
        targets = [torch.randint(0, ckpt["codebook_v"], (bs, lv), device=device) for lv in levels]
    else:
        targets = []
        for li, lv in enumerate(levels):
            if kinds[li] == "omp":
                sup = torch.randint(0, ckpt["codebook_v"], (bs, lv, sparsity), device=device)
                alp = torch.rand(bs, lv, sparsity, device=device)
                targets.append((sup, alp))
            else:
                targets.append(torch.randint(0, ckpt["codebook_v"], (bs, lv), device=device))

    opt = torch.optim.AdamW(gen.parameters(), lr=5e-4)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type="mps", dtype=torch.bfloat16):
        if kind == "xsum":
            outs = gen(prefix_ctx, x_target, prefix_pad_mask=pad_mask)
            loss = sum(F.cross_entropy(outs[i].reshape(-1, ckpt["codebook_v"]), targets[i].reshape(-1)) for i in range(len(levels))) / len(levels)
        else:
            outs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask, coherence_thresh=coh)
            loss = 0.0
            for i in range(len(levels)):
                if kinds[i] == "omp":
                    ll, ap = outs[i]
                    ts, ta = targets[i]
                    loss = loss + sum(F.cross_entropy(ll[s].reshape(-1, ckpt["codebook_v"]), ts[:, :, s].reshape(-1)) for s in range(sparsity)) / sparsity
                    loss = loss + F.mse_loss(ap.float(), ta.float())
                else:
                    loss = loss + F.cross_entropy(outs[i].reshape(-1, ckpt["codebook_v"]), targets[i].reshape(-1))
            loss = loss / len(levels)
    loss.backward()
    opt.step()
    del outs, loss
    reset_mps()

    trn_peak = 0.0
    t0 = time.perf_counter()
    n_steps = 5
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="mps", dtype=torch.bfloat16):
            if kind == "xsum":
                outs = gen(prefix_ctx, x_target, prefix_pad_mask=pad_mask)
                loss = sum(F.cross_entropy(outs[i].reshape(-1, ckpt["codebook_v"]), targets[i].reshape(-1)) for i in range(len(levels))) / len(levels)
            else:
                outs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask, coherence_thresh=coh)
                loss = 0.0
                for i in range(len(levels)):
                    if kinds[i] == "omp":
                        ll, ap = outs[i]
                        ts, ta = targets[i]
                        loss = loss + sum(F.cross_entropy(ll[s].reshape(-1, ckpt["codebook_v"]), ts[:, :, s].reshape(-1)) for s in range(sparsity)) / sparsity
                        loss = loss + F.mse_loss(ap.float(), ta.float())
                    else:
                        loss = loss + F.cross_entropy(outs[i].reshape(-1, ckpt["codebook_v"]), targets[i].reshape(-1))
                loss = loss / len(levels)
        m_fwd, _ = mps_sync_mem()
        loss.backward()
        m_bwd, _ = mps_sync_mem()
        opt.step()
        m_opt, _ = mps_sync_mem()
        trn_peak = max(trn_peak, m_fwd, m_bwd, m_opt)
        del outs, loss
    torch.mps.synchronize()
    step_ms = 1000.0 * (time.perf_counter() - t0) / n_steps

    print(
        f"{name:20s} | K={len(levels)} T={T:3d} | "
        f"Params={s1_p+s2_p:5.2f}M (S1={s1_p:5.2f}M S2={s2_p:5.2f}M) | "
        f"NCM W+Buf={s1_pmb+s1_bmb+s2_pmb+s2_bmb:6.1f}MB (buf={s1_bmb+s2_bmb:4.1f}MB) | "
        f"InfPeakΔ={inf_peak-base_cur:6.1f}MB | "
        f"S2TrnPeakΔ={trn_peak-base_cur:6.1f}MB | "
        f"S2Step={step_ms:6.1f}ms",
        flush=True,
    )

    del gen, frozen_s1, opt, x_target, targets, prefix_ctx, pad_mask, prefix_ids
    reset_mps()


def main():
    device = torch.device("mps")
    data = torch.load(os.path.join(ROOT, "artifacts", "xsum_exp", "xsum_tokens.pt"), map_location="cpu", weights_only=True)
    test_docs = data["test_docs"]
    gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(device).eval()

    models = [
        ("K=9 EMA baseline", "xsum", os.path.join(ROOT, "artifacts", "xsum_exp", "stage2_baseline.pt")),
        ("K=6 s=2 coupled", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_a2_k6_chol_s2_coupled.pt")),
        ("K=5 s=4 coupled", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k5_coupled_s0.pt")),
        ("K=5 s=4 shared", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k5_shared_s0.pt")),
        ("K=4 s=4 coupled", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k4_coupled_s0.pt")),
        ("K=4 s=4 shared", "track_a", os.path.join(ROOT, "artifacts", "track_a_omp_s2", "stage2_s4_k4_shared_s0.pt")),
    ]
    for name, kind, path in models:
        measure_one(name, kind, path, test_docs, gpt2, device, bs=32)


if __name__ == "__main__":
    main()
