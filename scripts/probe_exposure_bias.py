"""Exposure-bias probe for the Large TinyStories Stage 1/Stage 2 OMP V-sweep (RESULT2.md SS22).

Teacher-forced eval conditions each level's prediction on the TRUE accumulated codes of
earlier levels (via `vq_targets_to_ncm_input`'s teacher-forced `ncm_in`). Free-running
generation instead conditions each level on the model's OWN previously *predicted* codes
(`generate_stories_batch`'s sequential `forward_single_level` + `vq_step_z_hat` loop). This
script isolates that specific gap -- self-conditioned cascade vs. teacher-forced cascade, on
the SAME real validation stories, both decoded greedily so the only difference is which codes
feed the next level's input -- without any retraining, reusing the 4 existing frozen
Stage1+Stage2 checkpoints in artifacts/ts_large/.

Reports, per level: TF vs. self-conditioned code-prediction accuracy, predictive entropy, and
cumulative latent rel-MSE, plus (for OMP levels) the true-vs-predicted alpha calibration MAE.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_tinystories_large import (  # noqa: E402
    OUT_DIR, LEVELS, PAD_ID,
    load_stage1_checkpoint, vq_level_kinds, vq_encode_targets, vq_targets_to_ncm_input,
    vq_step_z_hat, LargeTSNextConceptGenerator, pick_device,
)

VARIANTS = ["baseline", "hybrid_signed", "hybrid_signed_omp1024", "hybrid_signed_omp512"]
N_EVAL = 512  # matches evaluate_stage2's existing teacher-forced eval size


def load_stage2_checkpoint(variant, device):
    ckpt = torch.load(os.path.join(OUT_DIR, f"stage2_{variant}.pt"), map_location="cpu", weights_only=False)
    gen = LargeTSNextConceptGenerator(
        vqvae_embed_dim=ckpt["vqvae_embed_dim"],
        levels=ckpt["levels"],
        level_kinds=ckpt["level_kinds"],
        codebook_v=ckpt["codebook_v"],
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
def _probe_chunk(gen, frozen_s1, level_kinds, val_ids, device):
    B = val_ids.shape[0]
    z = frozen_s1.encode_z(val_ids)
    targets = vq_encode_targets(frozen_s1.vq, z)
    ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
    x_target = torch.cat([gen.l0_query.expand(B, -1, -1), ncm_in], dim=1)
    prefix_emb = frozen_s1.encoder.wte(torch.full((B, 1), PAD_ID, dtype=torch.long, device=device))

    # --- Teacher-forced: one shot, each level's input built from TRUE earlier codes ---
    tf_outputs = gen(prefix_emb, x_target)
    z_hat_tf = torch.zeros_like(z)
    per_level = []
    for li in range(len(LEVELS)):
        kind = level_kinds[li]
        if kind == "omp":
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
    #     previously predicted codes (exactly the `generate_stories_batch` code path) ---
    h_prefix = gen.wte(prefix_emb)
    cur_in = gen.l0_query.expand(B, -1, -1)
    z_hat_sc = torch.zeros_like(z)
    for li in range(len(LEVELS)):
        kind = level_kinds[li]
        out = gen.forward_single_level(h_prefix, cur_in, li)
        if kind == "omp":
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
def probe_variant(variant, device, chunk_size=32):
    frozen_s1, _ = load_stage1_checkpoint(os.path.join(OUT_DIR, f"stage1_{variant}.pt"), device)
    gen = load_stage2_checkpoint(variant, device)
    level_kinds = vq_level_kinds(frozen_s1.vq)

    data = torch.load(os.path.join(OUT_DIR, "ts_tokens.pt"), map_location="cpu", weights_only=True)
    val_ids_all = data["val_ids"][:N_EVAL].long()

    agg = None
    n_chunks = 0
    for start in range(0, val_ids_all.shape[0], chunk_size):
        val_ids = val_ids_all[start : start + chunk_size].to(device)
        chunk = _probe_chunk(gen, frozen_s1, level_kinds, val_ids, device)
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
        print(f"    chunk {start}:{start+val_ids.shape[0]} done", flush=True)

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
    report = {}
    for variant in VARIANTS:
        print(f"[probe] {variant} ...", flush=True)
        report[variant] = probe_variant(variant, device)

    out_path = os.path.join(OUT_DIR, "exposure_bias_probe.json")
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
