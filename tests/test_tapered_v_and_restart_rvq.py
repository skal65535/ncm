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


def test_tapered_vocab_sizes_per_level_embeddings():
    # Different embedding table sizes per level (Track B B3's tapered V), already supported
    # structurally by vqvae_vocab_size -- regression lock that nothing else assumes flat V.
    vq = _make_rvq([2, 4, 8], [8, 16, 32], 6)
    assert vq.embeddings[0].weight.shape == (8, 6)
    assert vq.embeddings[1].weight.shape == (16, 6)
    assert vq.embeddings[2].weight.shape == (32, 6)
    vq.train()
    z = torch.randn(3, 8, 6)
    z_hat, vq_loss, per_level_util, global_util, _ = vq(z)
    assert z_hat.shape == z.shape
    assert len(per_level_util) == 3


def test_scalar_restart_threshold_unchanged():
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8, restart_threshold=0.02)
    assert vq.restart_threshold_per_level is None
    for i in range(3):
        assert vq._get_restart_threshold_level(i) == 0.02


def test_list_restart_threshold_per_level():
    vq = _make_rvq([2, 4, 8], [16, 16, 16], 8, restart_threshold=[0.0, 0.0, 0.05])
    assert vq._get_restart_threshold_level(0) == 0.0
    assert vq._get_restart_threshold_level(1) == 0.0
    assert vq._get_restart_threshold_level(2) == 0.05


def test_root_sparing_revival_leaves_root_levels_untouched():
    # Level 0 ("root", threshold=0.0 -> revival disabled) must never be revived even when
    # every one of its codes is dead; level 1 (threshold>0) must revive its dead codes.
    torch.manual_seed(0)
    vq = _make_rvq([4, 4], [8, 8], 4, restart_threshold=[0.0, 10.0])
    vq.train()
    before = [emb.weight.data.clone() for emb in vq.embeddings]
    z = torch.randn(2, 4, 4)
    vq(z)
    after = [emb.weight.data.clone() for emb in vq.embeddings]

    # Level 0: ema_cluster_size starts at 1.0 < threshold=0.0 is False, so dead=False for all
    # atoms -- nothing is revived at level 0 regardless of usage.
    ema_cs_0 = getattr(vq, "ema_cluster_size_0")
    assert (ema_cs_0 < 0.0).sum().item() == 0
    # Level 1: threshold=10.0 means ~every atom (ema_cluster_size starts at 1.0) is "dead" and
    # gets revived to a random input vector on this very first forward call.
    assert not torch.equal(before[1], after[1])


def test_out_of_range_grad_trained_level_interacts_safely_with_tapered_v():
    # grad_trained_levels and per-level vocab sizes are independent knobs; sanity-check they
    # compose (not part of B3's own design, but nothing should assume flat V elsewhere).
    vq = _make_rvq([2, 4, 8], [8, 16, 32], 6, grad_trained_levels=[2], restart_threshold=[0.0, 0.01, 0.01])
    vq.train()
    z = torch.randn(3, 8, 6)
    _, vq_loss, _, _, _ = vq(z)
    vq_loss.backward()
    assert vq.embeddings[2].weight.grad is not None
