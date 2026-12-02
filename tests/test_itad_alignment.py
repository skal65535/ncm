import copy

import torch
from omegaconf import OmegaConf

from models.quant import HouseholderAligner, MultiscaleResidualVectorQuantizer
from utils.fast_generation import enable_resize_matmuls


def _manual_levels(levels):
    return OmegaConf.create({"use_manual_levels": True, "manual_levels": list(levels)})


def _make_vq(levels, vocab_sizes, embed_dim, itad=None, **kwargs):
    aux = {"itad": itad} if itad is not None else None
    return MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=vocab_sizes,
        embed_dim=embed_dim,
        levels=_manual_levels(levels),
        quant_resi={"enabled": False},
        aux=aux,
        **kwargs,
    )


def test_householder_aligner_orthogonal_and_self_inverting_at_init():
    torch.manual_seed(0)
    B, L, C = 2, 5, 8
    aligner = HouseholderAligner(embed_dim=C, num_reflections=2)

    x = torch.randn(B, L, C)
    cond = torch.randn(B, L, C)

    # v0 != 0 at init (checked, not assumed): the net's output head is zero-initialized,
    # but the fixed base direction v0 keeps every reflection vector away from the v=0
    # singularity, so this is already an ordinary, differentiable point, not a dead one.
    assert torch.all(aligner.v0.norm(dim=-1) > 1e-3)

    y = aligner(x, cond)
    assert not torch.allclose(y, x, atol=1e-4)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)

    x_recovered = aligner.inverse(y, cond)
    assert torch.allclose(x_recovered, x, atol=1e-4)


def test_householder_aligner_orthogonal_and_self_inverting_after_training_step():
    torch.manual_seed(0)
    B, L, C = 2, 5, 8
    aligner = HouseholderAligner(embed_dim=C, num_reflections=2)

    x = torch.randn(B, L, C)
    cond = torch.randn(B, L, C)

    # Perturb the (originally zero-initialized) net output head too, as a few
    # optimizer steps would, and recheck the same invariants away from init.
    with torch.no_grad():
        aligner.net[-1].weight.normal_(std=0.3)
        aligner.net[-1].bias.normal_(std=0.3)

    y = aligner(x, cond)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)
    x_recovered = aligner.inverse(y, cond)
    assert torch.allclose(x_recovered, x, atol=1e-4)


def test_itad_disabled_by_default_is_a_pure_passthrough():
    torch.manual_seed(1)
    vq = _make_vq([2, 4], [10, 10], 8)
    assert vq.itad_enabled is False
    assert vq.aligners is None
    cond = vq._align_cond(torch.randn(2, 4, 8), 0, 2)
    assert cond is None
    x = torch.randn(2, 2, 8)
    assert vq._itad_forward(x, cond, 0) is x
    assert vq._itad_inverse(x, cond, 0) is x


def test_itad_kmeans_combination_is_rejected():
    import pytest
    with pytest.raises(AssertionError):
        _make_vq([2, 4], [10, 10], 8, itad={"enabled": True}, kmeans_init=True)


def test_itad_encode_decode_roundtrip_matches_forward():
    torch.manual_seed(2)
    B, embed_dim = 3, 8
    levels = [2, 4, 8]
    vq = _make_vq(levels, [12, 12, 12], embed_dim, itad={"enabled": True, "num_reflections": 2})
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    with torch.no_grad():
        z_hat_fwd, _, _, _, _ = vq(z)
        idx = vq.z_to_idx(z)
        z_hat_decoded = vq.idx_to_z_q(idx)

    assert torch.allclose(z_hat_fwd, z_hat_decoded, atol=1e-4)


def test_itad_get_next_autoregressive_input_matches_idx_to_z_q():
    torch.manual_seed(3)
    B, embed_dim = 2, 8
    levels = [2, 4, 8]
    vq = _make_vq(levels, [12, 12, 12], embed_dim, itad={"enabled": True})
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    with torch.no_grad():
        idx = vq.z_to_idx(z)
        expected = vq.idx_to_z_q(idx)

        # Replay the same discrete indices through the autoregressive decode path,
        # exactly as models/next_concept.py does: look up the raw embedding externally
        # and hand it to get_next_autoregressive_input, with no knowledge of alignment.
        z_hat = torch.zeros(B, levels[-1], embed_dim)
        level_accum = 0
        for level_idx, level in enumerate(levels):
            emb_i = vq.embeddings[level_idx]
            idx_next = idx[:, level_accum: level_accum + level]
            z_q_level = emb_i(idx_next)
            z_hat, _ = vq.get_next_autoregressive_input(level_idx, z_hat, z_q_level)
            level_accum += level

    assert torch.allclose(z_hat, expected, atol=1e-4)


def test_itad_fast_resize_matmuls_path_matches_canonical_path():
    torch.manual_seed(4)
    B, embed_dim = 2, 8
    levels = [2, 4, 8]
    vq = _make_vq(levels, [12, 12, 12], embed_dim, itad={"enabled": True})
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    with torch.no_grad():
        idx = vq.z_to_idx(z)
        expected = vq.idx_to_z_q(idx)

    vq_fast = copy.deepcopy(vq)
    vq_fast.eval()
    enable_resize_matmuls(vq_fast)

    with torch.no_grad():
        z_hat = torch.zeros(B, levels[-1], embed_dim)
        level_accum = 0
        for level_idx, level in enumerate(levels):
            emb_i = vq_fast.embeddings[level_idx]
            idx_next = idx[:, level_accum: level_accum + level]
            z_q_level = emb_i(idx_next)
            z_hat, _ = vq_fast.get_next_autoregressive_input(level_idx, z_hat, z_q_level)
            level_accum += level

    assert torch.allclose(z_hat, expected, atol=1e-4)


def test_itad_aligner_receives_gradient():
    torch.manual_seed(5)
    B, embed_dim = 3, 8
    levels = [2, 4, 8]
    vq = _make_vq(levels, [12, 12, 12], embed_dim, itad={"enabled": True})

    z = torch.randn(B, levels[-1], embed_dim)
    _, vq_loss, _, _, _ = vq(z)
    vq_loss.backward()

    grads_seen = [
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0.0
        for aligner in vq.aligners
        for p in aligner.net.parameters()
    ]
    assert any(grads_seen)


def test_rvq_restart_dead_codes_preserves_scale_and_avoids_thrash():
    torch.manual_seed(6)
    vq = _make_vq([16], [8], 8, restart_threshold=5.0, decay=0.99)
    vq.train()
    emb = vq.embeddings[0]
    ema_cs = vq.ema_cluster_size_0
    ema_w = vq.ema_w_0

    with torch.no_grad():
        z = torch.ones(2, 16, 8) * 0.7
        emb.weight.fill_(100.0)
        emb.weight[0] = z[0, 0]
        ema_cs.fill_(100.0)
        ema_w.copy_(emb.weight * 100.0)
        ema_cs[1] = 0.0
        ema_w[1] = 0.0

        vq(z)
        revived = emb.weight[1].clone()
        assert torch.allclose(revived, z[0, 0], atol=1e-4)
        # Code 0 tie-breaks argmin ahead of code 1, so code 1 is unselected on step 2;
        # its weight must stay at z[0, 0] rather than shrinking by 1/restart_threshold.
        vq(z)
        assert ema_cs[1] > vq.restart_threshold
        assert torch.allclose(emb.weight[1], revived, atol=1e-4)


def test_enable_resize_matmuls_rejects_non_rvq_quantizer():
    import pytest
    from models.quant import MultiscaleCholeskyOMPQuantizer, HybridMultiscaleQuantizer

    omp_vq = MultiscaleCholeskyOMPQuantizer(
        vqvae_vocab_size=[8, 8], embed_dim=4, levels=_manual_levels([2, 4]), sparsity=1
    ).eval()
    hyb_vq = HybridMultiscaleQuantizer(
        vqvae_vocab_size=[8, 8], embed_dim=4, levels=_manual_levels([2, 4]), kinds=["ema", "omp"], sparsity=1
    ).eval()

    with pytest.raises(TypeError):
        enable_resize_matmuls(omp_vq)
    with pytest.raises(TypeError):
        enable_resize_matmuls(hyb_vq)


def test_l0_ar_input_applies_itad_inverse_at_level_zero():
    from models.next_concept import NextConceptTransformer
    from models.vqvae import VQVAE

    torch.manual_seed(7)
    levels = [4, 8]
    vocab = [12, 12]
    embed_dim = 8
    vqvae = VQVAE(
        in_vocab_size=32,
        context_length=32,
        embed_dim=embed_dim,
        vqvae_vocab_size=vocab,
        n_layers=1,
        compression_factor=4,
        vector_quantizer_config=OmegaConf.create({
            "clss": "multiscale_residual_vector_quantizer",
            "levels": {"use_manual_levels": True, "manual_levels": levels},
            "quant_resi": {"enabled": False},
            "aux": {"itad": {"enabled": True, "num_reflections": 1}},
        }),
    ).eval()

    ncm_cfg = OmegaConf.create({
        "n_embd": 16,
        "n_layer": 1,
        "n_head": 2,
        "dropout": 0.0,
        "bias": True,
        "vocab_size": vocab,
        "prefix_len": 4,
        "use_level_encoding": True,
        "query_level0": True,
        "l0_autoregressive": True,
    })
    ncm = NextConceptTransformer(vqvae_local=vqvae, config=ncm_cfg).eval()

    l0_idx = torch.randint(0, vocab[0], (2, levels[0]))
    l0_in = ncm.build_l0_ar_input(l0_idx)

    raw_prev = vqvae.vq.embeddings[0](l0_idx[:, : levels[0] - 1])
    expected_prev = vqvae.vq._itad_inverse(raw_prev, torch.zeros_like(raw_prev), 0)
    assert not torch.allclose(raw_prev, expected_prev, atol=1e-4)
    assert torch.allclose(l0_in[:, 1:, :], expected_prev, atol=1e-5)

    # Also check generate()'s l0_ar loop feeds the same ITAD-inverted level-0 embeddings into wte.
    wte_l0_inputs = []
    handle = ncm.transformer.wte.register_forward_pre_hook(
        lambda _m, args: wte_l0_inputs.append(args[0].detach().clone())
    )
    try:
        prefix = torch.randint(0, 32, (2, 32))
        gen_idx = ncm.generate(None, prefix, temperature=0.0, use_kv_cache=False)
    finally:
        handle.remove()

    # wte_l0_inputs[0] is prefix_emb, [1] is pre-branch _q0, [2..levels[0]+1] are l0_ar steps.
    final_l0_x_in = wte_l0_inputs[levels[0] + 1]
    expected_gen_l0_in = ncm.build_l0_ar_input(gen_idx[:, : levels[0]], dtype=final_l0_x_in.dtype)
    assert torch.allclose(final_l0_x_in, expected_gen_l0_in, atol=1e-5)
