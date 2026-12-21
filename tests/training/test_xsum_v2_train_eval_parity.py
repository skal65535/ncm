"""XSum attention and RoPE parity, PCA initialization, validation splits and CNN/DM builders."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_cnndm_v2_12l import (
    VARIANTS as CNNDM_VARIANTS,
)
from scripts.train_cnndm_v2_12l import (
    build_stage1_cnndm,
)
from scripts.train_xsum_omp_s2 import vq_encode_targets, vq_targets_to_ncm_input
from scripts.train_xsum_v2_12l import (
    VARIANTS as XSUM_VARIANTS,
)
from scripts.train_xsum_v2_12l import (
    XSumV2Generator,
)
from scripts.train_xsum_v2_12l import (
    build_stage1_model as build_xsum_s1,
)


def test_xsum_v2_train_vs_inference_exact_parity():
    """Train forward() and inference forward_single_level_hidden() MUST match to <1e-4 at every level."""
    torch.manual_seed(0)
    spec = XSUM_VARIANTS["k6_s2_v1k"]
    levels = spec["levels"]
    kinds = spec["kinds"]
    vs = spec["vocab_sizes"]
    B, P, D_vq, D_ctx = 2, 16, 32, 24

    gen = XSumV2Generator(
        vqvae_embed_dim=D_vq,
        levels=levels,
        level_kinds=kinds,
        codebook_vs=vs,
        sparsity=2,
        head_mode="shared_coupled",
        prefix_len=P,
        n_embd=64,
        n_layer=2,
        n_head=4,
        dropout=0.0,
        ctx_dim=D_ctx,
    ).eval()

    prefix_ctx = torch.randn(B, P, D_ctx)
    pad_mask = torch.zeros(B, P, dtype=torch.bool)
    pad_mask[0, 10:] = True
    pad_mask[1, 13:] = True

    x_target = torch.randn(B, sum(levels), D_vq)
    dicts_norm = [
        torch.nn.functional.normalize(torch.randn(v_i, D_vq), dim=-1) if kd == "omp" else None
        for kd, v_i in zip(kinds, vs)
    ]
    targets = [
        (torch.randint(0, v_i, (B, lv, 2)), torch.rand(B, lv, 2))
        if kd == "omp"
        else torch.randint(0, v_i, (B, lv))
        for lv, kd, v_i in zip(levels, kinds, vs)
    ]

    with torch.no_grad():
        # Conditional forward
        train_outs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask, drop_mask=None)
        h_pref = gen.encode_prefix(prefix_ctx)

        offset = 0
        for li, (lv, kd) in enumerate(zip(levels, kinds)):
            cur_in = x_target[:, offset : offset + lv, :]
            offset += lv
            h_inf = gen.forward_single_level_hidden(h_pref, cur_in, li, prefix_pad_mask=pad_mask)
            if kd == "omp":
                tgt_sup, _ = targets[li]
                inf_logits, inf_alp = gen.level_heads[li].forward_teacher_forced(h_inf, tgt_sup, dicts_norm[li], coherence_thresh=0.60)
                tr_logits, tr_alp = train_outs[li]
                for k in range(len(tr_logits)):
                    diff = (tr_logits[k] - inf_logits[k]).abs().max().item()
                    assert diff < 1e-4, f"Level {li} OMP slot {k} train/eval mismatch: max_diff={diff:.6f}"
                diff_a = (tr_alp - inf_alp).abs().max().item()
                assert diff_a < 1e-4, f"Level {li} OMP alpha train/eval mismatch: max_diff={diff_a:.6f}"
            else:
                inf_out = gen.level_heads[li](h_inf)
                diff = (train_outs[li] - inf_out).abs().max().item()
                assert diff < 1e-4, f"Level {li} EMA train/eval mismatch: max_diff={diff:.6f}"

        # Unconditional CFG path (drop_mask = all True)
        drop_all = torch.ones(B, dtype=torch.bool)
        train_uncond = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask, drop_mask=drop_all)
        h_u_pref = gen.null_ctx.expand_as(h_pref)
        offset = 0
        for li, (lv, kd) in enumerate(zip(levels, kinds)):
            cur_in = x_target[:, offset : offset + lv, :]
            offset += lv
            h_u_inf = gen.forward_single_level_hidden(h_u_pref, cur_in, li, prefix_pad_mask=None)
            if kd == "ema":
                diff_u = (train_uncond[li] - gen.level_heads[li](h_u_inf)).abs().max().item()
                assert diff_u < 1e-4, f"Level {li} CFG uncond train/eval mismatch: max_diff={diff_u:.6f}"


def test_xsum_v2_stage1_pca_init(tmp_path):
    from sncm.generators.xsum_v2 import IN_VOCAB_SIZE, S1_EMBED_DIM

    pca_path = tmp_path / "pca.pt"
    init_w = torch.randn(IN_VOCAB_SIZE, S1_EMBED_DIM)
    torch.save(init_w, pca_path)
    model, *_ = build_xsum_s1("k6_s2_v1k", coherence_thresh=0.60, pca_path=str(pca_path))
    torch.testing.assert_close(model.encoder.wte.weight, init_w)
    torch.testing.assert_close(model.decoder.output_layer.weight, init_w)


def test_xsum_validation_inputs(tmp_path):
    from sncm.training.splits import SummarySplits

    path = tmp_path / "tokens.pt"
    data = {f"{split}_{kind}": torch.full((3,), i * 2 + j)
            for i, split in enumerate(("train", "val", "test"))
            for j, kind in enumerate(("docs", "sums"))}
    torch.save(data, path)
    stage1 = SummarySplits.load(path)
    stage2 = SummarySplits.load(path, conditional=True, max_train=1)
    assert stage1.train_sums.tolist() == [1, 1, 1]
    assert stage1.val_sums.tolist() == stage2.val_sums.tolist() == [3, 3, 3]
    assert stage2.train_docs.tolist() == [0]
    assert stage2.train_sums.tolist() == [1]
    assert stage2.val_docs.tolist() == [2, 2, 2]


def test_cnndm_v2_both_variants_build_and_step():
    """Tier 3 CNN/DM Stage 1 must build & run forward/targets cleanly with fine_drop_prob=0.15 for BOTH k6_s2_v1k and k9_ema."""
    for var in ("k6_s2_v1k", "k9_ema"):
        model, common, vocab_sizes, vq_cfg = build_stage1_cnndm(var, coherence_thresh=0.60, fine_drop_prob=0.15)
        assert abs(model.vq.fine_drop_prob - 0.15) < 1e-6, f"{var} fine_drop_prob mismatch: {model.vq.fine_drop_prob}"
        model.eval()
        x = torch.randint(0, 1000, (2, 64))
        with torch.no_grad():
            logits, vq_loss, _, _, _ = model(x)
            assert logits.shape == (2, 64, common["in_vocab_size"])
            z = model.encode_z(x)
            tgts = vq_encode_targets(model.vq, z.float())
            ncm_in = vq_targets_to_ncm_input(model.vq, tgts)
            assert ncm_in.shape == (2, sum(CNNDM_VARIANTS[var]["levels"][1:]), model.embed_dim)
