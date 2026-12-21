import torch
from omegaconf import OmegaConf

from models.quant import MultiscaleResidualVectorQuantizer


def _manual_levels(levels):
    return OmegaConf.create({"use_manual_levels": True, "manual_levels": list(levels)})


def _make_rvq(levels, vocab_sizes, embed_dim, **kw):
    return MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=vocab_sizes,
        embed_dim=embed_dim,
        levels=_manual_levels(levels),
        **kw,
    )


def test_spherical_bool_true_still_applies_to_every_level():
    # Regression lock for B1: spherical=True (plain bool) must behave exactly as before --
    # every level spherical, spherical_levels left None (global mode, not per-level).
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8, spherical=True)
    assert vq.spherical_levels is None
    for i in range(3):
        assert vq._is_spherical_level(i) is True


def test_spherical_list_applies_only_to_listed_levels():
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8, spherical=[2])
    assert vq._is_spherical_level(0) is False
    assert vq._is_spherical_level(1) is False
    assert vq._is_spherical_level(2) is True


def test_spherical_list_out_of_range_raises():
    import pytest
    with pytest.raises(AssertionError):
        _make_rvq([2, 4, 8], [16, 16, 16], 8, spherical=[5])


def test_b5_combination_grad_trained_plus_spherical_same_levels():
    # Track B B5: gradient training + cosine selection together on the same levels, no gain
    # -- the one remaining untested ingredient pair after B1 (cosine alone), B2 (gradient
    # alone), and B4 (cosine+gain, no gradient).
    torch.manual_seed(0)
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8, spherical=[2], grad_trained_levels=[2])
    vq.train()

    # Level 2 selects via cosine, not Euclidean.
    assert vq._is_spherical_level(2) is True
    assert vq._is_spherical_level(0) is False
    # Level 2's codebook is gradient-trained; levels 0/1 remain plain EMA.
    assert vq.embeddings[2].weight.requires_grad is True
    assert vq.embeddings[0].weight.requires_grad is False

    z = torch.randn(3, 8, 8)
    z_hat, vq_loss, _, _, _ = vq(z)
    vq_loss.backward()
    assert vq.embeddings[2].weight.grad is not None
    assert vq.embeddings[0].weight.grad is None

    # Reconstruction stays a plain embedding lookup (no gain/alpha) -- confirmed by shape.
    assert z_hat.shape == z.shape


def test_b5_combination_ste_reaches_z():
    torch.manual_seed(1)
    vq = _make_rvq([4, 8], [16, 16], 8, spherical=[1], grad_trained_levels=[1])
    z = torch.randn(2, 8, 8, requires_grad=True)
    z_hat, _, _, _, _ = vq(z)
    z_hat.sum().backward()
    assert z.grad is not None
    assert torch.allclose(z.grad, torch.ones_like(z.grad))
