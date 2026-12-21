"""XSum control splits, checkpoint loading and generation."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from sncm.generators.multi_atom import (
    get_normalized_dicts,
    vq_encode_targets,
    vq_step_z_hat,
)
from sncm.generators.xsum import (
    SUMMARY_LEN,
    XSumNextConceptGenerator,
    decode_summary_ids,
    encode_prefix_with_gpt2,
)
from sncm.generators.xsum import (
    load_stage1_checkpoint as load_s1_ema,
)
from sncm.generators.xsum_v2 import (
    XSumV2Generator,
    _collapse_ctc_xsum,
    _sample_omp_v2,
    _vq_step_from_emb,
    ensure_xsum_data,
    load_stage1_v2,
    sync_device,
)


ROOT = Path(__file__).resolve().parent.parent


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
        # Exclude the examples used in test_samples_500.json.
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
