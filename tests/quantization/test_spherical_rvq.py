import pytest
import torch
import torch.nn.functional as F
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


def test_default_non_spherical_embedding_write_unchanged():
    # Regression lock for the _update_embedding_from_ema extraction (Track B B1, RESULT3.md
    # SSB): with spherical=False, the written embedding must still equal ema_w / smoothed
    # exactly, i.e. the hook's default branch reproduces the old inline line byte for byte.
    torch.manual_seed(0)
    levels = [2, 4]
    vq = _make_rvq(levels, [16, 16], 8)
    vq.train()
    z = torch.randn(3, 4, 8)
    vq(z)

    for i in range(len(levels)):
        ema_w = getattr(vq, f"ema_w_{i}")
        ema_cs = getattr(vq, f"ema_cluster_size_{i}")
        n = ema_cs.sum()
        vs_i = vq.vqvae_vocab_sizes[i]
        smoothed = (ema_cs + vq.epsilon) / (n + vs_i * vq.epsilon) * n
        expected = ema_w / smoothed.unsqueeze(1)
        assert torch.allclose(vq.embeddings[i].weight.data, expected, atol=1e-6)


def test_spherical_all_atoms_in_a_level_share_one_scale():
    torch.manual_seed(1)
    levels = [2, 4, 8]
    vq = _make_rvq(levels, [32, 32, 32], 16, spherical=True)
    vq.train()
    z = torch.randn(4, 8, 16)
    for _ in range(20):
        with torch.no_grad():
            vq(z + 0.1 * torch.randn_like(z))

    for emb in vq.embeddings:
        norms = emb.weight.data.norm(dim=-1)
        assert norms.std().item() < 1e-5, f"expected one shared scale per level, got std={norms.std().item()}"
        assert norms.mean().item() > 0.0


def test_spherical_selection_is_cosine_not_euclidean():
    torch.manual_seed(2)
    embed_dim = 4
    levels = [2]
    vq = _make_rvq(levels, [2], embed_dim, spherical=True)
    vq.eval()

    # Atom 0: close in Euclidean distance but poorly aligned in direction.
    # Atom 1: farther in Euclidean distance but near-perfectly aligned in direction.
    with torch.no_grad():
        vq.embeddings[0].weight[0] = torch.tensor([1.0, 1.0, 0.0, 0.0])
        vq.embeddings[0].weight[1] = torch.tensor([3.0, 0.0, 0.0, 0.0])

    x = torch.tensor([[2.9, 0.0, 0.0, 0.0]])
    euclid_dist = ((x - vq.embeddings[0].weight) ** 2).sum(-1)
    assert euclid_dist.argmin().item() == 1  # Euclidean NN would also pick atom 1 here...

    # ...so sharpen the Euclidean gap the other way: move atom 0 to be Euclidean-closer
    # but direction-misaligned, and atom 1 to be Euclidean-farther but direction-aligned.
    with torch.no_grad():
        vq.embeddings[0].weight[0] = torch.tensor([2.5, 2.0, 0.0, 0.0])  # Euclidean-closer to x, poor cosine
        vq.embeddings[0].weight[1] = torch.tensor([6.0, 0.0, 0.0, 0.0])  # Euclidean-farther, perfect cosine

    euclid_dist = ((x - vq.embeddings[0].weight) ** 2).sum(-1)
    assert euclid_dist.argmin().item() == 0, "fixture invariant broken: atom 0 should be Euclidean-closer"

    with torch.no_grad():
        idx = vq.z_to_idx(x.unsqueeze(1).expand(-1, levels[0], -1))
    assert (idx == 1).all(), "spherical selection should pick the direction-aligned atom, not the Euclidean-NN one"


def test_spherical_straight_through_estimator_reaches_z():
    torch.manual_seed(3)
    levels = [4]
    vq = _make_rvq(levels, [10], 8, spherical=True)
    z = torch.randn(2, 4, 8, requires_grad=True)
    z_hat, _, _, _, _ = vq(z)
    z_hat.sum().backward()
    assert z.grad is not None
    assert torch.allclose(z.grad, torch.ones_like(z.grad))


def test_spherical_idx_to_ncm_input_round_trip():
    torch.manual_seed(4)
    levels = [4, 8, 16]
    vq = _make_rvq(levels, [16, 16, 16], 12, spherical=True)
    vq.eval()
    z = torch.randn(2, 16, 12)
    with torch.no_grad():
        idx, zhats, _ = vq.z_to_idx(z, return_zhats=True, return_zlevels=True)
        z_hat_decoded = vq.idx_to_z_q(idx)
    assert torch.allclose(zhats[-1], z_hat_decoded, atol=1e-5)
