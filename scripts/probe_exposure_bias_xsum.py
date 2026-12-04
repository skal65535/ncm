"""Exposure-bias probe for Track B's XSum Stage 1/Stage 2 variants (RESULT3.md SSB follow-up).

Ports scripts/probe_exposure_bias.py's methodology (built for Large TinyStories, RESULT2.md
SS22.4) to XSum's conditional (frozen-GPT-2-prefix) setting: runs the same 9-level cascade
twice on real held-out (article, summary) pairs -- once teacher-forced (each level's input
built from the TRUE accumulated codes, `evaluate_stage2`'s path) and once self-conditioned
(each level's input built from the model's OWN previously predicted codes, exactly
`generate_summaries_batch`'s greedy decoding path) -- tracking per-level code accuracy,
predictive entropy, cumulative latent rel-MSE, and (for any non-"ema" level) alpha-calibration
MAE. No retraining: reuses existing frozen Stage 1 + Stage 2 checkpoints.

Motivated by Track B's B5 result (TRACK_B.md SSB5): B5 (gradient-trained codebook + cosine
selection on L6-L8) completely fixed B2's codebook collapse there (util 10-27% -> 99%) yet
produced the worst free-running Stage 2 generation of any Track B variant. This probe checks
whether B5's self-conditioned degradation at L6-L8 explains that gap, against baseline,
hybrid_signed_v4, b1_spherical, and b2_gradtrained as reference points.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F
from transformers import GPT2Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_xsum import (  # noqa: E402
    OUT_DIR, LEVELS,
    load_stage1_checkpoint, vq_level_kinds, vq_encode_targets, vq_targets_to_ncm_input,
    vq_step_z_hat, XSumNextConceptGenerator, encode_prefix_with_gpt2, pick_device,
)

VARIANTS = ["baseline", "hybrid_signed_v4", "b1_spherical", "b2_gradtrained", "b5_combined"]
N_EVAL = 512
CHUNK = 32


def load_stage2_checkpoint(variant, device):
    ckpt = torch.load(os.path.join(OUT_DIR, f"stage2_{variant}.pt"), map_location="cpu", weights_only=False)
    gen = XSumNextConceptGenerator(
        vqvae_embed_dim=ckpt["vqvae_embed_dim"],
        levels=ckpt["levels"],
        level_kinds=ckpt["level_kinds"],
        codebook_v=ckpt["codebook_v"],
        prefix_len=ckpt["prefix_len"],
        n_embd=ckpt["n_embd"],
        n_layer=ckpt["n_layer"],
        n_head=ckpt["n_head"],
        dropout=ckpt["dropout"],
    ).to(device)
    gen.load_state_dict(ckpt["state_dict"])
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen


def _entropy(logits):
    probs = F.softmax(logits.float(), dim=-1)
    return (-(probs * probs.clamp_min(1e-9).log()).sum(-1)).mean().item()


@torch.no_grad()
def _probe_chunk(gen, frozen_s1, gpt2, level_kinds, docs, sums, device):
    B = docs.shape[0]
    z = frozen_s1.encode_z(sums)
    targets = vq_encode_targets(frozen_s1.vq, z)
    ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
    x_target = torch.cat([gen.l0_query.expand(B, -1, -1), ncm_in], dim=1)
    prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, docs, device)

    # --- Teacher-forced: one shot, each level's input built from TRUE earlier codes ---
    tf_outputs = gen(prefix_ctx, x_target, prefix_pad_mask=pad_mask)
    z_hat_tf = torch.zeros_like(z)
    per_level = []
    for li in range(len(LEVELS)):
        kind = level_kinds[li]
        if kind != "ema":
            logits, alpha_pred = tf_outputs[li]
            tgt_sup, tgt_alp = targets[li]
            pred_idx = logits.argmax(-1)
            correct = (pred_idx == tgt_sup.squeeze(-1)).float().sum().item()
            alpha_pred = alpha_pred.float().clamp_min(0.0)
            alpha_abs_err = (alpha_pred - tgt_alp.float()).abs().sum().item()
            z_hat_tf, _ = vq_step_z_hat(frozen_s1.vq, z_hat_tf, li, (pred_idx.unsqueeze(-1), alpha_pred))
        else:
            logits = tf_outputs[li]
            pred_idx = logits.argmax(-1)
            correct = (pred_idx == targets[li]).float().sum().item()
            alpha_abs_err = None
            z_hat_tf, _ = vq_step_z_hat(frozen_s1.vq, z_hat_tf, li, pred_idx)
        rel_mse_tf = ((z_hat_tf - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item()
        per_level.append({
            "level": li, "kind": kind, "n": pred_idx.numel(),
            "tf_correct": correct, "tf_entropy": _entropy(logits), "tf_alpha_abs_err": alpha_abs_err,
            "tf_cum_rel_mse": rel_mse_tf,
        })

    # --- Self-conditioned: sequential cascade, each level conditions on the model's OWN
    #     previously predicted codes (exactly generate_summaries_batch's greedy path) ---
    h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
    cur_in = gen.l0_query.expand(B, -1, -1)
    z_hat_sc = torch.zeros_like(z)
    for li in range(len(LEVELS)):
        kind = level_kinds[li]
        out = gen.forward_single_level(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
        if kind != "ema":
            logits, alpha_pred = out
            tgt_sup, tgt_alp = targets[li]
            pred_idx = logits.argmax(-1)
            correct = (pred_idx == tgt_sup.squeeze(-1)).float().sum().item()
            alpha_pred = alpha_pred.float().clamp_min(0.0)
            alpha_abs_err = (alpha_pred - tgt_alp.float()).abs().sum().item()
            pred = (pred_idx.unsqueeze(-1), alpha_pred)
        else:
            logits = out
            pred_idx = logits.argmax(-1)
            correct = (pred_idx == targets[li]).float().sum().item()
            alpha_abs_err = None
            pred = pred_idx
        z_hat_sc, next_in = vq_step_z_hat(frozen_s1.vq, z_hat_sc, li, pred)
        rel_mse_sc = ((z_hat_sc - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item()
        per_level[li].update({
            "sc_correct": correct, "sc_entropy": _entropy(logits), "sc_alpha_abs_err": alpha_abs_err,
            "sc_cum_rel_mse": rel_mse_sc,
        })
        if next_in is not None:
            cur_in = next_in

    return per_level


@torch.no_grad()
def probe_variant(variant, gpt2, device, chunk_size=CHUNK):
    frozen_s1, _ = load_stage1_checkpoint(os.path.join(OUT_DIR, f"stage1_{variant}.pt"), device)
    gen = load_stage2_checkpoint(variant, device)
    level_kinds = vq_level_kinds(frozen_s1.vq)

    data = torch.load(os.path.join(OUT_DIR, "xsum_tokens.pt"), map_location="cpu", weights_only=True)
    test_docs_all = data["test_docs"][:N_EVAL].long()
    test_sums_all = data["test_sums"][:N_EVAL].long()

    agg = None
    n_chunks = 0
    for start in range(0, test_docs_all.shape[0], chunk_size):
        docs = test_docs_all[start:start + chunk_size].to(device)
        sums = test_sums_all[start:start + chunk_size].to(device)
        chunk = _probe_chunk(gen, frozen_s1, gpt2, level_kinds, docs, sums, device)
        if agg is None:
            agg = chunk
        else:
            for li in range(len(LEVELS)):
                for key in ("tf_correct", "sc_correct", "n"):
                    agg[li][key] += chunk[li][key]
                for key in ("tf_alpha_abs_err", "sc_alpha_abs_err"):
                    if agg[li][key] is not None:
                        agg[li][key] += chunk[li][key]
                for key in ("tf_entropy", "sc_entropy", "tf_cum_rel_mse", "sc_cum_rel_mse"):
                    agg[li][key] += chunk[li][key]
        n_chunks += 1
        print(f"    chunk {start}:{start+docs.shape[0]} done", flush=True)

    per_level = []
    for li in range(len(LEVELS)):
        d = agg[li]
        n = d["n"]
        entry = {
            "level": li, "kind": d["kind"],
            "tf_acc": d["tf_correct"] / n, "sc_acc": d["sc_correct"] / n,
            "tf_entropy": d["tf_entropy"] / n_chunks, "sc_entropy": d["sc_entropy"] / n_chunks,
            "tf_cum_rel_mse": d["tf_cum_rel_mse"] / n_chunks, "sc_cum_rel_mse": d["sc_cum_rel_mse"] / n_chunks,
            "tf_alpha_mae": (d["tf_alpha_abs_err"] / n) if d["tf_alpha_abs_err"] is not None else None,
            "sc_alpha_mae": (d["sc_alpha_abs_err"] / n) if d["sc_alpha_abs_err"] is not None else None,
        }
        per_level.append(entry)
    return per_level


def main():
    device = pick_device()
    gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(device).eval()
    for p in gpt2.parameters():
        p.requires_grad_(False)

    report = {}
    for variant in VARIANTS:
        print(f"[probe] {variant} ...", flush=True)
        report[variant] = probe_variant(variant, gpt2, device)

    out_path = os.path.join(OUT_DIR, "exposure_bias_probe_xsum.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_path}")

    for variant, per_level in report.items():
        print(f"\n=== {variant} ===")
        hdr = f"{'L':>2} {'kind':>4} {'TFacc':>7} {'SCacc':>7} {'TFent':>6} {'SCent':>6} {'TFmse':>7} {'SCmse':>7} {'TFaMAE':>7} {'SCaMAE':>7}"
        print(hdr)
        for d in per_level:
            a_tf = f"{d['tf_alpha_mae']:.4f}" if d["tf_alpha_mae"] is not None else "   -   "
            a_sc = f"{d['sc_alpha_mae']:.4f}" if d["sc_alpha_mae"] is not None else "   -   "
            print(
                f"{d['level']:2d} {d['kind']:>4} {d['tf_acc']*100:6.2f}% {d['sc_acc']*100:6.2f}% "
                f"{d['tf_entropy']:6.3f} {d['sc_entropy']:6.3f} {d['tf_cum_rel_mse']:7.4f} "
                f"{d['sc_cum_rel_mse']:7.4f} {a_tf} {a_sc}"
            )


if __name__ == "__main__":
    main()
