"""Unit & smoke tests for HybridMultiscaleQuantizer L0=1 cascade and WMT14 Fr->En v2."""

from __future__ import annotations

from pathlib import Path
import sys

from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from models.quant import HybridMultiscaleQuantizer
import train_wmt14_fren_v2 as v2


def test_hybrid_quantizer_learned_l1_cascade_and_fine_drop():
    """HybridMultiscaleQuantizer supports L0=1 learned cascade + fine_drop + clean_ste."""
    levels = [1, 4, 8, 16, 64]
    kinds = ["ema", "ema", "ema", "omp", "omp"]
    vq = HybridMultiscaleQuantizer(
        vqvae_vocab_size=[16] * len(levels),
        embed_dim=16,
        levels=OmegaConf.create({"use_manual_levels": True, "manual_levels": levels}),
        kinds=kinds,
        sparsity=2,
        signed=True,
        pursuit="cholesky_omp",
        coherence_thresh=0.60,
        clean_ste=True,
        quant_resi={"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
        aux={"fine_drop": {"prob": 0.5, "min_keep": 1}},
        learned_l1_sampling=True,
        learned_l1_cascade=True,
        learned_l1_cascade_base=4,
        learned_l1_cascade_norm=True,
        learned_l1_cascade_norm_final=True,
    ).train()

    z = torch.randn(2, 64, 16, requires_grad=True)
    z_hat, vq_loss, _, _, _ = vq(z)
    assert z_hat.shape == (2, 64, 16)
    loss = z_hat.pow(2).mean() + vq_loss
    loss.backward()

    # Gradients must flow into both learned_down_l1 and learned_up_l1 and encoder z
    assert z.grad is not None and z.grad.abs().sum().item() > 0
    down_grad = sum(p.grad.abs().sum().item() for p in vq.learned_down_l1.parameters() if p.grad is not None)
    up_grad = sum(p.grad.abs().sum().item() for p in vq.learned_up_l1.parameters() if p.grad is not None)
    assert down_grad > 0
    assert up_grad > 0

    # Round-trip mixed encode / decode / ncm_input matches vq_step_z_hat_v2
    vq.eval()
    with torch.no_grad():
        z_eval = torch.randn(2, 64, 16)
        mixed = vq.z_to_mixed(z_eval)
        z_rec = vq.mixed_to_z_hat(mixed)
        ncm_in = vq.mixed_to_ncm_input(mixed)
        assert ncm_in.shape == (2, sum(levels[1:]), 16)

        z_step = torch.zeros_like(z_eval)
        for li in range(len(levels)):
            z_step, _ = v2.vq_step_z_hat_v2(vq, z_step, li, mixed[li])
        assert torch.allclose(z_rec, z_step, atol=1e-5)


def test_wmt14_option_a_generator_forward_and_soft_eval():
    """Smoke-test WMT14OptionAGenerator + soft_ema + soft_all decoding on CPU."""
    levels = [1, 4, 8, 16]
    kinds = ["ema", "ema", "omp", "omp"]
    in_vocab = 64
    vq_dim = 16
    codebook_v = 16

    vq = HybridMultiscaleQuantizer(
        vqvae_vocab_size=[codebook_v] * len(levels),
        embed_dim=vq_dim,
        levels=OmegaConf.create({"use_manual_levels": True, "manual_levels": levels}),
        kinds=kinds,
        sparsity=2,
        signed=True,
        coherence_thresh=0.60,
        clean_ste=True,
        quant_resi={"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
        learned_l1_sampling=True,
        learned_l1_cascade=True,
        learned_l1_cascade_base=4,
    ).eval()

    class _MiniS1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = vq_dim
            self.vq = vq
            self.emb = torch.nn.Embedding(in_vocab, vq_dim)
            self.dec = torch.nn.Linear(vq_dim, in_vocab)

        def encode_z(self, x):
            return self.emb(x)

        def decoder(self, z):
            return self.dec(z)

    s1 = _MiniS1().eval()
    dicts_norm = v2.get_normalized_dicts(s1.vq)
    gen = v2.WMT14OptionAGenerator(
        in_vocab_size=in_vocab,
        vqvae_embed_dim=vq_dim,
        levels=levels,
        level_kinds=kinds,
        codebook_v=codebook_v,
        sparsity=2,
        head_mode="coupled",
        prefix_len=12,
        n_embd=32,
        n_layer=2,
        n_head=4,
        dropout=0.0,
    )

    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    s1 = s1.to(dev)
    gen = gen.to(dev)
    dicts_norm = v2.get_normalized_dicts(s1.vq)

    src = torch.randint(2, in_vocab, (4, 12))
    tgt = torch.randint(2, in_vocab, (4, 16))
    with torch.no_grad():
        z = s1.encode_z(tgt.to(dev))
        targets = v2.vq_encode_targets(s1.vq, z)
        ncm_in = v2.vq_targets_to_ncm_input(s1.vq, targets)

    x_target = torch.cat([gen.l0_query.expand(4, -1, -1), ncm_in], dim=1)
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type in ("cuda", "mps"))):
        outputs = gen(
            src.to(dev), x_target, targets, dicts_norm,
            prefix_pad_mask=(src.to(dev) == 0), coherence_thresh=0.60,
        )
    assert len(outputs) == len(levels)

    class _MiniTok:
        def decode(self, ids, skip_special_tokens=True):
            return "bonjour world test"

    for soft_ema, soft_omp in ((False, False), (True, False), (True, True)):
        ev = v2.evaluate_v2_stage2(
            gen=gen,
            frozen_s1=s1,
            tok=_MiniTok(),
            eval_src=src,
            eval_tgt=tgt,
            eval_refs=["bonjour world test"] * 4,
            eval_srcs_text=["bonjour monde"] * 4,
            eos_id=1,
            pad_id=0,
            device=dev,
            dicts_norm=dicts_norm,
            n_eval=3,
            batch_size=2,
            coherence_thresh=0.60,
            soft_ema=soft_ema,
            soft_omp=soft_omp,
            compute_tf=(not soft_ema and not soft_omp),
        )
        assert ev["n_eval"] == 3
        assert len(ev["samples"]) == 3
        assert "bleu" in ev and "bleu_lc" in ev and "chrf_pp" in ev

    # Verify hard_l0, CFG validation, and per-level trajectory
    import pytest

    with pytest.raises(ValueError, match="eos_id is required"):
        v2.generate_v2_batch(gen, s1, src[:2], 0, dev, dicts_norm, cfg_scale=0.5)
    with pytest.raises(ValueError, match="non-negative"):
        v2.generate_v2_batch(gen, s1, src[:2], 0, dev, dicts_norm, cfg_scale=-0.1, eos_id=1)

    final_hard, traj_hard = v2.generate_v2_batch(
        gen, s1, src[:2], 0, dev, dicts_norm,
        soft_ema=False, soft_omp=False, return_trajectory=True,
    )
    final_hl0, traj_hl0 = v2.generate_v2_batch(
        gen, s1, src[:2], 0, dev, dicts_norm,
        soft_ema=True, soft_omp=True, hard_l0=True, return_trajectory=True,
    )
    assert len(traj_hl0) == len(levels)
    assert torch.equal(final_hl0, traj_hl0[-1])
    # Level 0 must match hard argmax exactly when hard_l0=True
    assert torch.equal(traj_hl0[0], traj_hard[0])

    for soft_omp_flag in (True, False):
        final_cfg, traj_cfg = v2.generate_v2_batch(
            gen, s1, src[:2], 0, dev, dicts_norm,
            soft_ema=True, soft_omp=soft_omp_flag, hard_l0=True,
            cfg_scale=0.5, eos_id=1, return_trajectory=True,
        )
        assert len(traj_cfg) == len(levels)
        assert final_cfg.shape == (2, 16)

    ev_cfg = v2.evaluate_v2_stage2(
        gen=gen,
        frozen_s1=s1,
        tok=_MiniTok(),
        eval_src=src,
        eval_tgt=tgt,
        eval_refs=["bonjour world test"] * 4,
        eval_srcs_text=["bonjour monde"] * 4,
        eos_id=1,
        pad_id=0,
        device=dev,
        dicts_norm=dicts_norm,
        n_eval=2,
        batch_size=2,
        coherence_thresh=0.60,
        soft_ema=True,
        soft_omp=True,
        hard_l0=True,
        cfg_scale=0.5,
        compute_tf=False,
    )
    assert ev_cfg["hard_l0"] is True
    assert ev_cfg["cfg_scale"] == pytest.approx(0.5)


def test_k8_s2_v2k_mixed_vocab_and_stage1_build():
    """Verify k8_s2_v2k spec and per-level codebook_vs in WMT14OptionAGenerator."""
    spec = v2.V2_VARIANTS["k8_s2_v2k"]
    assert spec["levels"] == [1, 4, 8, 14, 22, 32, 48, 64]
    assert spec["kinds"] == ["ema"] * 6 + ["omp"] * 2
    assert spec["sparsity"] == 2
    assert spec["vocab_sizes"] == [4096] * 6 + [2048] * 2

    # Mixed vocab_sizes end-to-end forward & generation smoke test
    levels = [1, 4, 8, 16]
    kinds = ["ema", "ema", "omp", "omp"]
    vs = [16, 16, 8, 8]
    vq = HybridMultiscaleQuantizer(
        vqvae_vocab_size=vs,
        embed_dim=16,
        levels=OmegaConf.create({"use_manual_levels": True, "manual_levels": levels}),
        kinds=kinds,
        sparsity=2,
        signed=True,
        coherence_thresh=0.60,
        clean_ste=True,
        quant_resi={"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
        learned_l1_sampling=True,
        learned_l1_cascade=True,
        learned_l1_cascade_base=4,
    ).eval()

    class _MiniS1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 16
            self.vq = vq
            self.emb = torch.nn.Embedding(32, 16)
            self.dec = torch.nn.Linear(16, 32)

        def encode_z(self, x):
            return self.emb(x)

        def decoder(self, z):
            return self.dec(z)

    s1 = _MiniS1().eval()
    dicts_norm = v2.get_normalized_dicts(s1.vq)
    gen = v2.WMT14OptionAGenerator(
        in_vocab_size=32,
        vqvae_embed_dim=16,
        levels=levels,
        level_kinds=kinds,
        codebook_v=vs,
        sparsity=2,
        head_mode="coupled",
        prefix_len=8,
        n_embd=32,
        n_layer=2,
        n_head=4,
        dropout=0.0,
    ).eval()
    assert gen.codebook_vs == vs
    assert gen.level_heads[0].out_features == 16
    assert gen.level_heads[2].vocab_size == 8

    src = torch.randint(2, 32, (2, 8))
    tgt = torch.randint(2, 32, (2, 16))
    with torch.no_grad():
        targets = v2.vq_encode_targets(s1.vq, s1.encode_z(tgt))
        ncm_in = v2.vq_targets_to_ncm_input(s1.vq, targets)
        x_target = torch.cat([gen.l0_query.expand(2, -1, -1), ncm_in], dim=1)
        outs = gen(src, x_target, targets, dicts_norm, prefix_pad_mask=(src == 0), coherence_thresh=0.60)
        assert outs[0].shape[-1] == 16
        assert outs[2][0][0].shape[-1] == 8
        out_ids, traj = v2.generate_v2_batch(
            gen, s1, src, 0, torch.device("cpu"), dicts_norm,
            soft_ema=True, soft_omp=True, hard_l0=True, cfg_scale=0.5, eos_id=1, return_trajectory=True,
        )
        assert out_ids.shape == (2, 16)
        assert len(traj) == 4


@torch.no_grad()
def test_prefix_cache_reuses_projections_with_padding():
    torch.manual_seed(19)
    gen = v2.WMT14OptionAGenerator(
        in_vocab_size=64, vqvae_embed_dim=16, levels=[1, 4, 8],
        level_kinds=["ema"] * 3, codebook_v=16, sparsity=1,
        head_mode="coupled", prefix_len=12, n_embd=32, n_layer=2,
        n_head=4, dropout=0.,
    ).eval()
    lengths = []
    gen.blocks[0].attn.c_attn.register_forward_pre_hook(
        lambda module, args: lengths.append(args[0].size(1)))
    for n in (12, 3, 0):
        ids = torch.randint(1, 64, (2, 12))
        ids[0, n:] = 0
        prefix = gen.encode_prefix_tokens(ids)
        mask = ids == 0
        levels = [torch.randn(2, size, 16) for size in gen.levels]
        reference = [gen.forward_single_level_hidden(prefix, x, i, mask)
                     for i, x in enumerate(levels)]
        lengths.clear()
        cache = gen.prefix_kv(prefix, mask)
        for i, x in enumerate(levels):
            actual = gen.forward_single_level_hidden(prefix, x, i, mask, prefix_kv=cache)
            torch.testing.assert_close(actual, reference[i], atol=1e-5, rtol=1e-5)
        assert lengths == [12, 1, 4, 8]
