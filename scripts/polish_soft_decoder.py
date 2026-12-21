"""Path A: Soft-Latent Decoder Polish (Zero-Overhead Stage 1 Decoder Fine-Tuning).

Hypothesis:
  In Stage 1, the 1-layer VQ-VAE decoder ONLY ever sees exact hard ground-truth
  codebook vectors (`z_hat_oracle`). At Stage 2 inference, however, soft expected
  decoding feeds the decoder probability-weighted mixtures (`sum_k p_k d_k`) whose
  norms and local geometry are smoother than hard Stage 1 vectors. Deeper EMA
  hierarchies (K=9/11) mask this exposure shift with 3 extra fine passes, whereas
  shallower SNCM hierarchies (K=6/8) expose it directly to the decoder.

Fix (0.0 ms inference overhead, strictly train-split only):
  Freeze Stage 1 encoder, Stage 1 codebooks, and the entire Stage 2 generator.
  Fine-tune ONLY `s1.decoder` on position-aligned soft latents synthesized from a
  single parallel teacher-forced pass of frozen Stage 2, mixing 3 regimes per step:
    - 50% all-level soft latents (Te ~ U[0.55, 0.90], To ~ U[0.40, 0.70])
    - 30% hard-coarse + soft-fine latents (last 2 levels soft, earlier levels GT)
    - 20% exact Stage 1 hard oracle latents (anchor preserving discrete ceiling)

Supports strictly apples-to-apples polishing on BOTH SNCM and matched EMA across:
  - `--task cnndm`      (`k6_s2_v1k`, `k9_ema`)
  - `--task xsum`       (`k6_s2_v1k` Goldilocks, `ema_k9`)
  - `--task wmt14_fren` (`k8_s2_v2k`, `k11_ema`)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import GPT2Model, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.summarization import score_predictions
from evaluation.xsum import (
    load_ema_k9_baseline,
    load_v2_models,
)
from sncm.generators.cnndm import (
    CNNDM_SUMMARY_LEN,
    build_stage1_cnndm,
    ensure_cnndm_data,
    generate_cnndm_v2,
)
from sncm.generators.xsum import (
    EOS_ID as XSUM_EOS_ID,
    PAD_ID as XSUM_PAD_ID,
    SUMMARY_LEN as XSUM_SUMMARY_LEN,
    decode_summary_ids,
    encode_prefix_with_gpt2,
    vq_level_kinds,
)
from sncm.generators.multi_atom import (
    get_normalized_dicts,
    pick_device,
    vq_encode_targets,
    vq_step_z_hat,
    vq_targets_to_ncm_input,
)
from sncm.generators.xsum_v2 import (
    XSumV2Generator,
    _collapse_ctc_xsum,
    ensure_xsum_data,
    sync_device,
)


def _add_level_emb(vq, z_hat: torch.Tensor, li: int, q_blc: torch.Tensor) -> torch.Tensor:
    """Upsample + apply quant_resi and accumulate q_blc into z_hat (supports learned_l1_cascade, Hybrid & RVQ)."""
    L = vq.levels[-1]
    if li != len(vq.levels) - 1:
        quantized = vq._up_to_full(q_blc, li, L) if hasattr(vq, "_up_to_full") else vq._upsample(q_blc, L)
    else:
        quantized = q_blc
    quantized = vq._apply_quant_resi(quantized, li)
    return z_hat + quantized


def _step_gt_target(vq, z_hat: torch.Tensor, li: int, target) -> torch.Tensor:
    """Exact GT step supporting both standard VQ and learned_l1_cascade (_up_to_full)."""
    if hasattr(vq, "_up_to_full"):
        from sncm.generators.translation import vq_step_z_hat_v2
        z_next, _ = vq_step_z_hat_v2(vq, z_hat, li, target)
        return z_next
    z_next, _ = vq_step_z_hat(vq, z_hat, li, target)
    return z_next


def _ema_weight(vq, li: int) -> torch.Tensor:
    return vq.units[li].embedding.weight.float() if hasattr(vq, "units") else vq.embeddings[li].weight.float()


def polish_primary_metric(task: str) -> str:
    """Free-running validation metric used to select the best polished decoder."""
    return "val_bleu_ctc" if task == "wmt14_fren" else "val_rouge1"


def is_better_polish_eval(
    ev: dict,
    best_metric: float,
    best_ce: float,
    metric_key: str,
) -> bool:
    """Prefer higher free-running validation metric; break exact ties by lower val_ce_soft."""
    cur_m = float(ev.get(metric_key, float("-inf")))
    if cur_m > best_metric:
        return True
    if cur_m == best_metric and float(ev["val_ce_soft"]) < best_ce:
        return True
    return False


@torch.no_grad()
def synthesize_soft_latents(
    s1,
    gen,
    outputs: list,
    gt_targets: list,
    dicts_norm,
    kinds: list[str],
    seq_len: int,
    te: float,
    to: float,
    mode: str,
    device: torch.device,
    hard_l0: bool = False,
) -> torch.Tensor:
    """Build position-aligned z_hat from frozen Stage 2 parallel teacher-forced outputs.

    mode:
      - 'soft_all'  : all levels reconstructed softly from Stage 2 logits (L0 hard if hard_l0=True)
      - 'soft_fine' : coarse levels (0..K-3) exact GT, final 2 levels soft from Stage 2
      - 'oracle'    : all levels exact Stage 1 GT
    """
    B = gt_targets[0][0].shape[0] if isinstance(gt_targets[0], tuple) else gt_targets[0].shape[0]
    C = s1.embed_dim
    z_hat = torch.zeros(B, seq_len, C, device=device, dtype=torch.float32)
    k_total = len(kinds)
    soft_start = 0 if mode == "soft_all" else (max(0, k_total - 2) if mode == "soft_fine" else k_total)

    for li, kd in enumerate(kinds):
        if li < soft_start:
            z_hat = _step_gt_target(s1.vq, z_hat, li, gt_targets[li])
            continue
        if kd == "omp":
            slot_logits, alpha_pred = outputs[li]
            D_f = dicts_norm[li].float()
            lv = slot_logits[0].shape[1]
            q_omp = torch.zeros(B, lv, C, device=device, dtype=torch.float32)
            alp = alpha_pred.float().clamp_min(0.0)
            for sk, sl in enumerate(slot_logits):
                p_k = (sl.float() / to).softmax(dim=-1)
                q_omp = q_omp + alp[..., sk : sk + 1] * (p_k @ D_f)
            z_hat = _add_level_emb(s1.vq, z_hat, li, q_omp)
        else:
            logits = outputs[li].float()
            w_emb = _ema_weight(s1.vq, li)
            if hard_l0 and li == 0:
                idx0 = logits.argmax(dim=-1)
                q_ema = F.embedding(idx0, w_emb)
            else:
                probs = (logits / te).softmax(dim=-1)
                q_ema = probs @ w_emb
            z_hat = _add_level_emb(s1.vq, z_hat, li, q_ema)
    return z_hat


def maybe_push(file_pairs: list[tuple[str, str]], repo_id: str | None, commit_msg: str) -> None:
    if not repo_id:
        return
    api = HfApi()
    for local_path, path_in_repo in file_pairs:
        print(f"[push] {local_path} -> {repo_id}/{path_in_repo}", flush=True)
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            commit_message=commit_msg,
        )


def _ensure_hub_file(repo_id: str, rel_path: str) -> Path:
    local_p = ROOT / "artifacts" / rel_path
    if not local_p.exists():
        print(f"[fetch] Downloading {rel_path} from {repo_id}...", flush=True)
        hf_hub_download(repo_id=repo_id, filename=rel_path, local_dir=str(ROOT / "artifacts"))
    return local_p


def load_task_bundle(task: str, variant: str, data_repo: str, device: torch.device):
    """Load (s1, gen, dicts_norm, coh, gpt2, tok, train_src, train_tgt, val_src, val_tgt, pad_id, seq_len, meta)."""
    if task == "cnndm":
        data = torch.load(ensure_cnndm_data(data_repo), map_location="cpu", weights_only=True)
        s1_rel = f"cnndm_12l_v2/stage1_{variant}.pt"
        s2_rel = f"cnndm_12l_v2/stage2_v2_{variant}.pt"
        s1_p = _ensure_hub_file(data_repo, s1_rel)
        s2_p = _ensure_hub_file(data_repo, s2_rel)
        ck1 = torch.load(s1_p, map_location="cpu", weights_only=False)
        ck2 = torch.load(s2_p, map_location="cpu", weights_only=False)
        coh = float(ck1.get("coherence_thresh", 0.60))
        s1, _, _, _ = build_stage1_cnndm(variant, coherence_thresh=coh)
        s1.load_state_dict(ck1["state_dict"])
        s1 = s1.to(device)
        gen = XSumV2Generator(
            vqvae_embed_dim=s1.embed_dim, levels=ck2["levels"], level_kinds=ck2["level_kinds"],
            codebook_vs=ck2["codebook_vs"], sparsity=ck2["sparsity"], head_mode=ck2["head_mode"],
            prefix_len=ck2["prefix_len"], n_embd=ck2["n_embd"], n_layer=ck2["n_layer"], n_head=ck2["n_head"], dropout=0.0,
        ).to(device).eval()
        gen.load_state_dict(ck2["state_dict"])
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        gpt2 = GPT2Model.from_pretrained("gpt2").to(device).eval()
        dicts_norm = get_normalized_dicts(s1.vq)
        meta = {
            "task": task, "variant": variant, "s1_ckpt_template": ck1,
            "out_dir": ROOT / "artifacts/cnndm_12l_v2",
            "hub_prefix": "cnndm_12l_v2",
            "gen_kind": "v2", "default_te": 0.70, "default_to": 0.50,
        }
        return (
            s1, gen, dicts_norm, coh, gpt2, tok,
            data["train_docs"], data["train_sums"], data["val_docs"], data["val_sums"],
            XSUM_PAD_ID, CNNDM_SUMMARY_LEN, meta,
        )

    if task == "xsum":
        tok_path, _ = ensure_xsum_data(data_repo)
        data = torch.load(tok_path, map_location="cpu", weights_only=True)
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        gpt2 = GPT2Model.from_pretrained("gpt2").to(device).eval()
        if variant == "k6_s2_v1k":
            s1_p = _ensure_hub_file(data_repo, "showcase_12l_v2_goldilocks/stage1_k6_s2_v1k.pt")
            s2_p = _ensure_hub_file(data_repo, "showcase_12l_v2_goldilocks/stage2_v2_k6_s2_v1k.pt")
            ck1 = torch.load(s1_p, map_location="cpu", weights_only=False)
            s1, gen, dicts_norm, v2_meta = load_v2_models(s1_p, s2_p, device)
            meta = {
                "task": task, "variant": variant, "s1_ckpt_template": ck1,
                "out_dir": ROOT / "artifacts/showcase_12l_v2_goldilocks",
                "hub_prefix": "showcase_12l_v2_goldilocks",
                "gen_kind": "v2", "default_te": 0.70, "default_to": 0.50,
            }
            return (
                s1, gen, dicts_norm, float(v2_meta["coherence_thresh"]), gpt2, tok,
                data["train_docs"], data["train_sums"], data["val_docs"], data["val_sums"],
                XSUM_PAD_ID, XSUM_SUMMARY_LEN, meta,
            )
        if variant == "ema_k9":
            s1_p = _ensure_hub_file(data_repo, "xsum_exp/stage1_baseline.pt")
            _ensure_hub_file(data_repo, "showcase_12l/stage2_showcase12l_ema_k9.pt")
            ck1 = torch.load(s1_p, map_location="cpu", weights_only=False)
            s1, gen, _ = load_ema_k9_baseline(device)
            dicts_norm = get_normalized_dicts(s1.vq)
            meta = {
                "task": task, "variant": variant, "s1_ckpt_template": ck1,
                "out_dir": ROOT / "artifacts/showcase_12l_v2_goldilocks",
                "hub_prefix": "showcase_12l_v2_goldilocks",
                "gen_kind": "ema_k9", "default_te": 0.70, "default_to": 0.50,
            }
            return (
                s1, gen, dicts_norm, 0.60, gpt2, tok,
                data["train_docs"], data["train_sums"], data["val_docs"], data["val_sums"],
                XSUM_PAD_ID, XSUM_SUMMARY_LEN, meta,
            )
        raise ValueError(f"Unsupported xsum variant: {variant}")

    if task == "wmt14_fren":
        from sncm.generators.translation import (
            WMT14OptionAGenerator,
            get_qwen_tokenizer,
            load_stage1_checkpoint as load_fren_s1,
        )
        tok_path = _ensure_hub_file(data_repo, "wmt14_fren_v2/wmt14_fren_tokens.pt")
        data = torch.load(tok_path, map_location="cpu", weights_only=True)
        s1_p = _ensure_hub_file(data_repo, f"wmt14_fren_v2/stage1_{variant}.pt")
        s2_p = _ensure_hub_file(data_repo, f"wmt14_fren_v2/stage2_v2_{variant}.pt")
        ck1 = torch.load(s1_p, map_location="cpu", weights_only=False)
        ck2 = torch.load(s2_p, map_location="cpu", weights_only=False)
        s1, _ = load_fren_s1(str(s1_p), device)
        codebook_v = ck2.get("codebook_vs", ck2.get("codebook_v", 4096))
        gen = WMT14OptionAGenerator(
            in_vocab_size=int(ck2["in_vocab_size"]),
            vqvae_embed_dim=int(s1.embed_dim),
            levels=list(ck2["levels"]),
            level_kinds=list(ck2["level_kinds"]),
            codebook_v=codebook_v,
            sparsity=int(ck2["sparsity"]),
            head_mode=str(ck2["head_mode"]),
            prefix_len=int(ck2["prefix_len"]),
            n_embd=int(ck2["n_embd"]),
            n_layer=int(ck2["n_layer"]),
            n_head=int(ck2["n_head"]),
            dropout=0.0,
        ).to(device).eval()
        gen.load_state_dict(ck2["state_dict"], strict=True)
        tok, eos_id, pad_id = get_qwen_tokenizer()
        dicts_norm = get_normalized_dicts(s1.vq)
        coh = float(ck2.get("coherence_thresh", ck1.get("coherence_thresh", 0.60)))
        meta = {
            "task": task, "variant": variant, "s1_ckpt_template": ck1,
            "out_dir": ROOT / "artifacts/wmt14_fren_v2",
            "hub_prefix": "wmt14_fren_v2",
            "gen_kind": "wmt14",
            "default_te": 0.85 if variant == "k8_s2_v2k" else 1.0,
            "default_to": 0.70 if variant == "k8_s2_v2k" else 0.50,
            "pad_id": pad_id,
            "eos_id": eos_id,
        }
        return (
            s1, gen, dicts_norm, coh, None, tok,
            data["train_src"], data["train_tgt"], data["val_src"], data["val_tgt"],
            pad_id, int(data["train_tgt"].shape[1]), meta,
        )

    raise ValueError(f"Unsupported task: {task}")


def forward_frozen_stage2(
    gen,
    gen_kind: str,
    src_b: torch.Tensor,
    ncm_in: torch.Tensor,
    gt_targets: list,
    dicts_norm,
    coh: float,
    gpt2,
    pad_id: int,
    device: torch.device,
):
    """Run one parallel teacher-forced forward pass of frozen Stage 2."""
    B = src_b.shape[0]
    if gen_kind == "wmt14":
        x_target = torch.cat([gen.l0_query.expand(B, -1, -1), ncm_in], dim=1)
        pad_mask = src_b == pad_id
        return gen(src_b, x_target, gt_targets, dicts_norm, prefix_pad_mask=pad_mask, coherence_thresh=coh)

    prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, src_b, device)
    x_target = torch.cat([gen.l0_query.expand(B, -1, -1), ncm_in], dim=1)
    if gen_kind == "v2":
        return gen(prefix_ctx, x_target, gt_targets, dicts_norm, prefix_pad_mask=pad_mask, drop_mask=None, coherence_thresh=coh)
    return gen(prefix_ctx, x_target, prefix_pad_mask=pad_mask)


@torch.no_grad()
def evaluate_val_ce_and_quality(
    s1, gen, dicts_norm, coh, gpt2, tok, val_src, val_tgt, pad_id, seq_len, meta, device, n_eval: int = 256, batch_size: int = 32
) -> dict:
    """Strictly VAL-only evaluation: soft-latent CE + free-running VAL primary metric."""
    s1.eval()
    gen.eval()
    kinds = vq_level_kinds(s1.vq)
    use_amp = device.type in ("cuda", "mps")
    n = min(n_eval, val_src.shape[0])
    tot_ce_soft, tot_ce_oracle, nb = 0.0, 0.0, 0
    for start in range(0, n, batch_size):
        sb = val_src[start : start + batch_size].long().to(device)
        tb = val_tgt[start : start + batch_size].long().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z_gt = s1.encode_z(tb)
            gt_targets = vq_encode_targets(s1.vq, z_gt.float())
            ncm_in = vq_targets_to_ncm_input(s1.vq, gt_targets)
            outputs = forward_frozen_stage2(gen, meta["gen_kind"], sb, ncm_in, gt_targets, dicts_norm, coh, gpt2, pad_id, device)
        use_hard_l0 = bool(meta["task"] == "wmt14_fren" and meta["variant"] == "k11_ema")
        z_soft = synthesize_soft_latents(
            s1, gen, outputs, gt_targets, dicts_norm, kinds, seq_len,
            te=meta["default_te"], to=meta["default_to"], mode="soft_all", device=device, hard_l0=use_hard_l0,
        )
        z_orc = synthesize_soft_latents(
            s1, gen, outputs, gt_targets, dicts_norm, kinds, seq_len,
            te=meta["default_te"], to=meta["default_to"], mode="oracle", device=device, hard_l0=use_hard_l0,
        )
        lg_soft = s1.decoder(z_soft).float()
        lg_orc = s1.decoder(z_orc).float()
        tot_ce_soft += float(F.cross_entropy(lg_soft.reshape(-1, lg_soft.size(-1)), tb.reshape(-1), ignore_index=pad_id).item())
        tot_ce_oracle += float(F.cross_entropy(lg_orc.reshape(-1, lg_orc.size(-1)), tb.reshape(-1), ignore_index=pad_id).item())
        nb += 1

    res = {
        "val_ce_soft": round(tot_ce_soft / max(nb, 1), 4),
        "val_ce_oracle": round(tot_ce_oracle / max(nb, 1), 4),
    }
    if meta["task"] in ("cnndm", "xsum") and meta["gen_kind"] == "v2":
        refs = [decode_summary_ids(tok, row) for row in val_tgt[:n]]
        _, ctc_p, _ = generate_cnndm_v2(
            gen, s1, gpt2, tok, val_src[:n], device, dicts_norm, coherence_thresh=coh,
            soft_ema=True, soft_ema_temp=meta["default_te"],
            soft_omp=(getattr(gen, "sparsity", 1) > 1), soft_omp_temp=meta["default_to"],
            cfg_scale=0.0, batch_size=batch_size,
        ) if meta["task"] == "cnndm" else _gen_xsum_v2_val(gen, s1, gpt2, tok, val_src[:n], device, dicts_norm, coh, meta, batch_size)
        m, _ = score_predictions(ctc_p, refs, None, None, device)
        res["val_rouge1"] = m["rouge1"]
        res["val_rouge2"] = m["rouge2"]
        res["val_rougeL"] = m["rougeL"]
        res["val_avg_words"] = m["avg_words"]
    elif meta["task"] == "xsum" and meta["gen_kind"] == "ema_k9":
        from evaluation.xsum import generate_ema_k9
        refs = [decode_summary_ids(tok, row) for row in val_tgt[:n]]
        _, ctc_p, _ = generate_ema_k9(gen, s1, gpt2, tok, val_src[:n], device, soft_ema=True, soft_ema_temp=0.70, batch_size=batch_size)
        m, _ = score_predictions(ctc_p, refs, None, None, device)
        res["val_rouge1"] = m["rouge1"]
        res["val_rouge2"] = m["rouge2"]
        res["val_rougeL"] = m["rougeL"]
        res["val_avg_words"] = m["avg_words"]
    elif meta["task"] == "wmt14_fren":
        import sacrebleu
        from sncm.generators.translation import decode_qwen_ids, generate_v2_batch
        eos_id = meta["eos_id"]
        is_k8 = meta["variant"] == "k8_s2_v2k"
        preds = []
        for s_i in range(0, n, batch_size):
            pred_ids = generate_v2_batch(
                gen, s1, val_src[s_i : s_i + batch_size], pad_id, device, dicts_norm,
                soft_ema=True, soft_ema_temp=meta["default_te"],
                soft_omp=(getattr(gen, "sparsity", 1) > 1), soft_omp_temp=meta["default_to"],
                coherence_thresh=coh, hard_l0=(not is_k8), cfg_scale=0.0,
            )
            for row in pred_ids:
                out_ids, prev = [], None
                for tid in row.tolist():
                    if tid == eos_id:
                        break
                    if tid == pad_id or tid == prev:
                        continue
                    out_ids.append(tid)
                    prev = tid
                preds.append(tok.decode(out_ids, skip_special_tokens=True).strip())
        refs = [decode_qwen_ids(tok, row, eos_id=eos_id, pad_id=pad_id) for row in val_tgt[:n]]
        res["val_bleu_ctc"] = round(float(sacrebleu.corpus_bleu(preds, [refs]).score), 2)
        res["val_chrf_ctc"] = round(float(sacrebleu.corpus_chrf(preds, [refs], word_order=2).score), 2)
    return res


def _gen_xsum_v2_val(gen, s1, gpt2, tok, docs, device, dicts_norm, coh, meta, batch_size):
    from evaluation.xsum import generate_v2
    return generate_v2(
        gen, s1, gpt2, tok, docs, device, dicts_norm, coherence_thresh=coh,
        soft_ema=True, soft_ema_temp=meta["default_te"],
        soft_omp=True, soft_omp_temp=meta["default_to"],
        cfg_scale=0.0, batch_size=batch_size,
    )


def main():
    p = argparse.ArgumentParser(description="Path A: Zero-overhead Soft-Latent Decoder Polish")
    p.add_argument("--task", choices=("cnndm", "xsum", "wmt14_fren"), required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-n", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-repo", default="skal65535/ncm-omp-xsum")
    p.add_argument("--push-repo", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    use_amp = device.type in ("cuda", "mps")

    s1, gen, dicts_norm, coh, gpt2, tok, tr_src, tr_tgt, val_src, val_tgt, pad_id, seq_len, meta = load_task_bundle(
        args.task, args.variant, args.data_repo, device
    )

    # Freeze EVERYTHING except s1.decoder
    for mod in (s1, gen, gpt2):
        if mod is not None:
            for param in mod.parameters():
                param.requires_grad_(False)
            mod.eval()
    for param in s1.decoder.parameters():
        param.requires_grad_(True)

    n_trainable = sum(p.numel() for p in s1.decoder.parameters() if p.requires_grad)
    print(
        f"[polish:{args.task}:{args.variant}] device={device} trainable_decoder={n_trainable/1e6:.2f}M "
        f"steps={args.steps} bs={args.batch_size} lr={args.lr:.1e} n_train={tr_src.shape[0]}",
        flush=True,
    )

    kinds = vq_level_kinds(s1.vq)
    opt = torch.optim.AdamW(s1.decoder.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(150, max(20, args.steps // 15))

    metric_key = polish_primary_metric(args.task)
    use_hard_l0 = bool(args.task == "wmt14_fren" and args.variant == "k11_ema")
    te_hi = 1.05 if meta["default_te"] >= 0.95 else 0.90

    base_val = evaluate_val_ce_and_quality(
        s1, gen, dicts_norm, coh, gpt2, tok, val_src, val_tgt, pad_id, seq_len, meta, device, n_eval=args.eval_n
    )
    print(f"  >>> BASELINE (step 0) VAL: {base_val}", flush=True)
    best_metric = float(base_val.get(metric_key, float("-inf")))
    best_ce = float(base_val["val_ce_soft"])
    best_state = copy.deepcopy({k: v.cpu() for k, v in s1.state_dict().items()})
    best_step = 0
    history = [{"step": 0, **base_val}]

    n_train = tr_src.shape[0]
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * step / warmup if step <= warmup else (
            args.lr * 0.05 + 0.475 * args.lr * (1.0 + math.cos(math.pi * (step - warmup) / max(args.steps - warmup, 1)))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, n_train, (args.batch_size,))
        sb = tr_src[idx].long().to(device, non_blocking=True)
        tb = tr_tgt[idx].long().to(device, non_blocking=True)

        u = random.random()
        if u < 0.50:
            mode = "soft_all"
        elif u < 0.80:
            mode = "soft_fine"
        else:
            mode = "oracle"
        te = random.uniform(0.55, te_hi)
        to = random.uniform(0.40, 0.70)

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                z_gt = s1.encode_z(tb)
                gt_targets = vq_encode_targets(s1.vq, z_gt.float())
                ncm_in = vq_targets_to_ncm_input(s1.vq, gt_targets)
                outputs = forward_frozen_stage2(gen, meta["gen_kind"], sb, ncm_in, gt_targets, dicts_norm, coh, gpt2, pad_id, device)
            z_in = synthesize_soft_latents(
                s1, gen, outputs, gt_targets, dicts_norm, kinds, seq_len,
                te=te, to=to, mode=mode, device=device, hard_l0=use_hard_l0,
            )

        s1.decoder.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = s1.decoder(z_in)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tb.reshape(-1), ignore_index=pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s1.decoder.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"[polish:{args.task}:{args.variant}] step {step:4d}/{args.steps} "
                f"loss={loss.item():.4f} mode={mode:9s} lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_val_ce_and_quality(
                s1, gen, dicts_norm, coh, gpt2, tok, val_src, val_tgt, pad_id, seq_len, meta, device, n_eval=args.eval_n
            )
            history.append({"step": step, **ev})
            improved = is_better_polish_eval(ev, best_metric, best_ce, metric_key)
            if improved:
                best_metric = float(ev.get(metric_key, best_metric))
                best_ce = float(ev["val_ce_soft"])
                best_step = step
                best_state = copy.deepcopy({k: v.cpu() for k, v in s1.state_dict().items()})
            print(f"  >>> VAL step {step:4d}: {ev} {'★ BEST' if improved else ''}", flush=True)

    out_dir: Path = meta["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = out_dir / f"stage1_{args.variant}_polished.pt"
    out_json = out_dir / f"stage1_{args.variant}_polished_results.json"

    ck_save = dict(meta["s1_ckpt_template"])
    ck_save["state_dict"] = best_state
    ck_save["polished_decoder"] = True
    ck_save["polished_best_step"] = best_step
    ck_save["polished_primary_metric"] = metric_key
    ck_save["polished_best_metric"] = best_metric
    ck_save["polished_base_val"] = base_val
    ck_save["polished_history"] = history
    torch.save(ck_save, out_ckpt)
    with open(out_json, "w") as f:
        json.dump(
            {
                "task": args.task,
                "variant": args.variant,
                "steps": args.steps,
                "best_step": best_step,
                "primary_metric": metric_key,
                "best_metric": best_metric,
                "best_val_ce_soft": best_ce,
                "base_val": base_val,
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"[polish] Saved best (step {best_step}, {metric_key}={best_metric}, val_ce_soft={best_ce:.4f}) -> {out_ckpt}", flush=True)

    maybe_push(
        [
            (str(out_ckpt), f"{meta['hub_prefix']}/stage1_{args.variant}_polished.pt"),
            (str(out_json), f"{meta['hub_prefix']}/stage1_{args.variant}_polished_results.json"),
        ],
        args.push_repo,
        f"feat: upload soft-latent polished decoder {args.task}/{args.variant} (best step {best_step})",
    )


if __name__ == "__main__":
    main()
