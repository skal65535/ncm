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
