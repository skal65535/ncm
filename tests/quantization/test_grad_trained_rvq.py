import pytest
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


def test_default_no_grad_trained_levels_all_frozen():
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8)
    assert vq.grad_trained_levels == set()
    for emb in vq.embeddings:
        assert emb.weight.requires_grad is False


def test_requires_grad_set_only_on_listed_levels():
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8, grad_trained_levels=[1])
    assert vq.embeddings[0].weight.requires_grad is False
    assert vq.embeddings[1].weight.requires_grad is True
    assert vq.embeddings[2].weight.requires_grad is False


def test_out_of_range_grad_trained_level_raises():
    with pytest.raises(AssertionError):
        _make_rvq([2, 4, 8], [16, 16, 16], 8, grad_trained_levels=[5])


def test_grad_trained_level_receives_gradient_frozen_levels_stay_none():
    torch.manual_seed(0)
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8, grad_trained_levels=[1])
    vq.train()
    z = torch.randn(3, 8, 8)
    _, vq_loss, _, _, _ = vq(z)
    vq_loss.backward()
    assert vq.embeddings[1].weight.grad is not None
    assert vq.embeddings[1].weight.grad.norm().item() > 0.0
    assert vq.embeddings[0].weight.grad is None
    assert vq.embeddings[2].weight.grad is None


def test_grad_trained_level_not_ema_overwritten_frozen_levels_are():
    torch.manual_seed(1)
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8, grad_trained_levels=[1])
    vq.train()
    z = torch.randn(3, 8, 8)

    before = [emb.weight.data.clone() for emb in vq.embeddings]
    with torch.no_grad():
        vq(z + 0.1 * torch.randn_like(z))
    after = [emb.weight.data.clone() for emb in vq.embeddings]

    # Level 1 (grad-trained) must be untouched: no optimizer step happened, and the EMA
    # write that would otherwise overwrite it every forward call is skipped.
    assert torch.equal(before[1], after[1])
    # Levels 0 and 2 (plain EMA) are written on every training forward call.
    assert not torch.equal(before[0], after[0])
    assert not torch.equal(before[2], after[2])


def test_grad_trained_level_optimizable_vq_loss_decreases():
    # Single-level quantizer so vq_loss isn't diluted by other (EMA, also-adapting) levels.
    torch.manual_seed(2)
    vq = _make_rvq([8], [32], 8, grad_trained_levels=[0])
    vq.train()
    data = torch.randn(16, 8, 8)
    opt = torch.optim.Adam(vq.embeddings[0].parameters(), lr=3e-2)

    losses = []
    for _ in range(60):
        opt.zero_grad()
        _, vq_loss, _, _, _ = vq(data)
        vq_loss.backward()
        opt.step()
        losses.append(vq_loss.item())

    # 32 random codewords vs. 128 random 8-D Gaussian points leaves limited headroom (the
    # curse of dimensionality means even a good clustering isn't near zero), so check for a
    # real, non-trivial decrease rather than an aggressive target.
    assert losses[-1] < 0.8 * losses[0], f"expected vq_loss to drop, got {losses}"
    assert losses[-1] < losses[5], "expected continued improvement past the first few steps"


def test_grad_trained_straight_through_estimator_reaches_z():
    torch.manual_seed(3)
    vq = _make_rvq([4], [10], 8, grad_trained_levels=[0])
    z = torch.randn(2, 4, 8, requires_grad=True)
    z_hat, _, _, _, _ = vq(z)
    z_hat.sum().backward()
    assert z.grad is not None
    assert torch.allclose(z.grad, torch.ones_like(z.grad))
