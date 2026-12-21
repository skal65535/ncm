"""SNCM components extracted from train_cnndm_v2_12l.py."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from models.vqvae import VQVAE
from sncm.generators.multi_atom import (
    vq_encode_targets,
    vq_step_z_hat,
)
from sncm.generators.xsum import (
    IN_VOCAB_SIZE,
    decode_summary_ids,
    encode_prefix_with_gpt2,
    vq_level_kinds,
)
from sncm.generators.xsum_v2 import (
    S1_DEC_LAYERS,
    S1_EMBED_DIM,
    S1_FINE_DROP_MIN_KEEP,
    S1_N_HEADS,
    S1_PRE_QUANT_DROPOUT,
    XSumV2Generator,
    _collapse_ctc_xsum,
    _sample_omp_v2,
    _vq_step_from_emb,
    sync_device,
)

ROOT = Path(__file__).resolve().parents[2]
CNNDM_SUMMARY_LEN = 64
VARIANTS = {
    "k6_s2_v1k": {
        "levels": [4, 8, 16, 28, 44, 64],
        "kinds": ["ema", "ema", "ema", "ema", "omp", "omp"],
        "vocab_sizes": [2048, 2048, 2048, 2048, 1024, 1024],
        "sparsity": 2,
        "head_mode": "shared_coupled",
    },
    "k9_ema": {
        "levels": [4, 8, 12, 18, 24, 32, 42, 52, 64],
        "kinds": ["ema"] * 9,
        "vocab_sizes": [2048] * 9,
        "sparsity": 1,
        "head_mode": "ema",
    },
}


def build_stage1_cnndm(
    variant: str,
    coherence_thresh: float = 0.60,
    pca_path: str | None = None,
    fine_drop_prob: float = 0.15,
    pre_quant_dropout: float = S1_PRE_QUANT_DROPOUT,
):
    spec = VARIANTS[variant]
    levels = list(spec["levels"])
    kinds = list(spec["kinds"])
    vocab_sizes = list(spec["vocab_sizes"])
    sparsity = int(spec["sparsity"])

    aux_cfg = {
        "fine_drop": {
            "prob": float(fine_drop_prob),
            "min_keep": S1_FINE_DROP_MIN_KEEP,
        }
    }
    qr_cfg = {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False}
    if all(k == "ema" for k in kinds):
        vq_cfg = {
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.0,
            "quant_resi": qr_cfg,
            "aux": aux_cfg,
            "levels": {"use_manual_levels": True, "manual_levels": levels},
        }
    else:
        vq_cfg = {
            "clss": "hybrid_multiscale_quantizer",
            "kinds": kinds,
            "sparsity": sparsity,
            "signed": True,
            "pursuit": "cholesky_omp",
            "coherence_thresh": float(coherence_thresh),
            "clean_ste": True,
            "decay": 0.99,
            "epsilon": 1e-5,
            "commitment_cost": 0.25,
            "restart_threshold": 0.0,
            "quant_resi": qr_cfg,
            "aux": aux_cfg,
            "levels": {"use_manual_levels": True, "manual_levels": levels},
        }
    common = dict(
        in_vocab_size=IN_VOCAB_SIZE,
        context_length=CNNDM_SUMMARY_LEN,
        compression_factor=1,
        embed_dim=S1_EMBED_DIM,
        n_layers=S1_N_HEADS,
        dec_layers=S1_DEC_LAYERS,
        dropout=0.1,
        pre_quant_groupnorm=8,
        pre_quant_dropout=float(pre_quant_dropout),
        use_qk_norm=True,
    )
    model = VQVAE(
        **common,
        vqvae_vocab_size=vocab_sizes,
        vector_quantizer_config=OmegaConf.create(vq_cfg),
    )
    if pca_path is None:
        p1 = ROOT / "artifacts" / "xsum_exp" / "gpt2_wte_pca256.pt"
        p2 = ROOT / "artifacts" / "cnndm_exp" / "gpt2_wte_pca256.pt"
        pca_path = str(p1) if p1.exists() else (str(p2) if p2.exists() else None)
    if pca_path and os.path.exists(pca_path):
        w_init = torch.load(pca_path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.encoder.wte.weight[: w_init.shape[0]].copy_(w_init.to(model.encoder.wte.weight.dtype))
            model.decoder.output_layer.weight[: w_init.shape[0]].copy_(w_init.to(model.decoder.output_layer.weight.dtype))
    return model, common, vocab_sizes, vq_cfg


@torch.inference_mode()
def generate_cnndm_v2(
    gen: XSumV2Generator,
    frozen_s1,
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
) -> tuple[list[str], list[str], float]:
    gen.eval()
    n = docs.shape[0]
    raw_preds, ctc_preds = [], []
    use_amp = device.type in ("cuda", "mps")
    sync_device(device)
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        d = docs[start : start + batch_size].long().to(device)
        B = d.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            prefix_ctx, pad_mask = encode_prefix_with_gpt2(gpt2, d, device)
            h_pref = gen.encode_prefix(prefix_ctx)
            h_u_pref = gen.null_ctx.expand_as(h_pref) if cfg_scale > 0.0 else None

        z_hat = torch.zeros(B, CNNDM_SUMMARY_LEN, frozen_s1.embed_dim, device=device)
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
                    soft_omp=soft_omp, soft_temp=soft_omp_temp,
                    coherence_thresh=coherence_thresh, cfg_scale=cfg_scale,
                )
                z_hat, next_in = _vq_step_from_emb(frozen_s1.vq, z_hat, li, res) if is_emb else vq_step_z_hat(frozen_s1.vq, z_hat, li, res)
            else:
                logits = gen.level_heads[li](h_out).float()
                if h_u is not None and cfg_scale > 0.0:
                    logits = logits + cfg_scale * (logits - gen.level_heads[li](h_u).float())
                if soft_ema:
                    probs = (logits / soft_ema_temp).softmax(dim=-1)
                    emb_w = (
                        frozen_s1.vq.units[li].embedding.weight.float()
                        if hasattr(frozen_s1.vq, "units")
                        else frozen_s1.vq.embeddings[li].weight.float()
                    )
                    q_BLC = probs @ emb_w
                    L = frozen_s1.vq.levels[-1]
                    quantized = (
                        (frozen_s1.vq._upsample(q_BLC, L) if hasattr(frozen_s1.vq, "units") else frozen_s1.vq._up_to_full(q_BLC, li, L))
                        if li != len(frozen_s1.vq.levels) - 1
                        else q_BLC
                    )
                    quantized = frozen_s1.vq._apply_quant_resi(quantized, li)
                    z_hat = z_hat + quantized
                    next_in = frozen_s1.vq._downsample(z_hat, frozen_s1.vq.levels[li + 1]) if li < len(frozen_s1.vq.levels) - 1 else None
                else:
                    z_hat, next_in = vq_step_z_hat(frozen_s1.vq, z_hat, li, logits.argmax(dim=-1))
            if next_in is not None:
                cur_in = next_in

        ids = frozen_s1.decoder(z_hat).argmax(dim=-1).cpu()
        for row in ids:
            raw_preds.append(decode_summary_ids(tok, row))
            ctc_preds.append(_collapse_ctc_xsum(tok, row))

    sync_device(device)
    return raw_preds, ctc_preds, time.perf_counter() - t0


@torch.no_grad()
def preencode_targets_cnndm(frozen_s1, sums, device, sparsity: int, chunk_size: int = 512):
    n = sums.shape[0]
    levels, kinds = list(frozen_s1.vq.levels), vq_level_kinds(frozen_s1.vq)
    bufs = [
        (torch.empty((n, lv, sparsity), dtype=torch.int16), torch.empty((n, lv, sparsity), dtype=torch.float16))
        if kd == "omp"
        else torch.empty((n, lv), dtype=torch.int16)
        for lv, kd in zip(levels, kinds)
    ]
    use_amp = device.type in ("cuda", "mps")
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = frozen_s1.encode_z(sums[start:end].long().to(device))
        tgts = vq_encode_targets(frozen_s1.vq, z.float())
        for li, kd in enumerate(kinds):
            if kd == "omp":
                bufs[li][0][start:end].copy_(tgts[li][0].cpu().to(torch.int16))
                bufs[li][1][start:end].copy_(tgts[li][1].cpu().to(torch.float16))
            else:
                bufs[li][start:end].copy_(tgts[li].cpu().to(torch.int16))
    return bufs


def ensure_cnndm_data(data_repo: str) -> str:
    local_path = ROOT / "artifacts" / "cnndm_exp" / "cnndm_tokens.pt"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if not local_path.exists():
        print(f"[fetch] {data_repo}/cnndm_exp/cnndm_tokens.pt -> {local_path}", flush=True)
        hf_hub_download(
            repo_id=data_repo,
            filename="cnndm_exp/cnndm_tokens.pt",
            local_dir=str(ROOT / "artifacts"),
        )
    pca_path = ROOT / "artifacts" / "xsum_exp" / "gpt2_wte_pca256.pt"
    if not pca_path.exists() and not (ROOT / "artifacts" / "cnndm_exp" / "gpt2_wte_pca256.pt").exists():
        pca_path.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=data_repo,
            filename="xsum_exp/gpt2_wte_pca256.pt",
            local_dir=str(ROOT / "artifacts"),
        )
    return str(local_path)
