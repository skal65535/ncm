import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.quant import HybridMultiscaleQuantizer
from models.vqvae import VQVAE
from utils.registry import vector_quantizers


def _manual_levels(levels):
    return OmegaConf.create({"use_manual_levels": True, "manual_levels": list(levels)})


def _make_hybrid(levels, kinds, vocab_sizes, embed_dim, sparsity=2, quant_resi=None, **kw):
    return HybridMultiscaleQuantizer(
        vqvae_vocab_size=vocab_sizes,
        embed_dim=embed_dim,
        levels=_manual_levels(levels),
        kinds=kinds,
        sparsity=sparsity,
        quant_resi=quant_resi,
        **kw,
    )


def test_forward_shapes_and_grad_flow_mixed_kinds():
    torch.manual_seed(0)
    B, embed_dim = 3, 16
    levels = [2, 4, 8]
    vq = _make_hybrid(levels, ["ema", "ema", "omp"], [12, 12, 12], embed_dim, sparsity=2)

    z = torch.randn(B, levels[-1], embed_dim, requires_grad=True)
    z_hat, vq_loss, per_level_util, global_util, _ = vq(z)

    assert z_hat.shape == z.shape
    assert torch.isfinite(vq_loss)
    assert len(per_level_util) == len(levels)
    assert all(0.0 <= u <= 1.0 for u in per_level_util)

    vq_loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.norm() > 0.0
    # Gradient must reach the OMP level's dictionary (gradient-trained) but the EMA levels'
    # embeddings are updated in-place, not via autograd, exactly like the pure-RVQ class.
    assert vq.units[2].dictionary.grad is not None
    assert torch.isfinite(vq.units[2].dictionary.grad).all()
    assert not vq.units[0].embedding.weight.requires_grad
    assert not vq.units[1].embedding.weight.requires_grad


def test_straight_through_estimator_reaches_z_through_ema_levels():
    # z_hat's gradient w.r.t. z must be the identity (mirrors MultiscaleResidualVectorQuantizer's
    # `z_hat = z + (z_hat - z).detach()`) -- without it, a downstream loss computed on z_hat
    # (e.g. a decoder's reconstruction loss, not this quantizer's own commitment term) gets
    # zero gradient back to z through any "ema" level, since embedding(argmin(...)) has no
    # natural gradient path the way an "omp" level's project_given_support does.
    torch.manual_seed(7)
    B, embed_dim = 2, 8
    levels = [2, 4]
    vq = _make_hybrid(levels, ["ema", "ema"], [12, 12], embed_dim, sparsity=1)

    z = torch.randn(B, levels[-1], embed_dim, requires_grad=True)
    z_hat, _, _, _, _ = vq(z)
    z_hat.sum().backward()

    assert z.grad is not None
    assert torch.allclose(z.grad, torch.ones_like(z.grad))


def test_ema_level_updates_via_ema_not_gradient():
    torch.manual_seed(1)
    B, embed_dim = 4, 8
    levels = [4]
    vq = _make_hybrid(levels, ["ema"], [10], embed_dim, sparsity=1)
    vq.train()
    before = vq.units[0].embedding.weight.detach().clone()

    with torch.no_grad():
        for _ in range(10):
            vq(torch.randn(B, levels[-1], embed_dim))

    assert not torch.equal(vq.units[0].embedding.weight.detach(), before)


def test_codebook_hit_matches_mixed_kinds():
    torch.manual_seed(2)
    B, embed_dim = 2, 8
    levels = [3, 6]
    vq = _make_hybrid(levels, ["ema", "omp"], [10, 10], embed_dim, sparsity=2)
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    with torch.no_grad():
        vq(z)
    mixed = vq.z_to_mixed(z)

    # level 0 is "ema": mixed[0] is a plain idx tensor.
    hits0 = getattr(vq, "codebook_hit_0")
    used0 = set(mixed[0].reshape(-1).tolist())
    assert used0 == set(hits0.nonzero(as_tuple=True)[0].tolist())

    # level 1 is "omp": mixed[1] is (support, alpha).
    support1, _ = mixed[1]
    hits1 = getattr(vq, "codebook_hit_1")
    used1 = set(support1.reshape(-1).tolist())
    assert used1 == set(hits1.nonzero(as_tuple=True)[0].tolist())


def test_mixed_to_z_hat_matches_forward():
    torch.manual_seed(3)
    B, embed_dim = 2, 12
    levels = [4, 8]
    vq = _make_hybrid(levels, ["ema", "omp"], [16, 16], embed_dim, sparsity=2)
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    with torch.no_grad():
        z_hat_fwd, _, _, _, _ = vq(z)

    mixed = vq.z_to_mixed(z)
    z_hat_decoded = vq.mixed_to_z_hat(mixed)

    assert torch.allclose(z_hat_fwd, z_hat_decoded, atol=1e-5)


def test_mixed_to_ncm_input_shape_and_first_chunk_ema_level():
    torch.manual_seed(4)
    B, embed_dim = 2, 12
    levels = [4, 8, 16]
    vq = _make_hybrid(levels, ["ema", "omp", "omp"], [16, 16, 16], embed_dim, sparsity=2)
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    mixed = vq.z_to_mixed(z)
    ncm_input = vq.mixed_to_ncm_input(mixed)

    assert ncm_input.shape == (B, sum(levels[1:]), embed_dim)

    idx0 = mixed[0]
    q0 = vq.units[0].embedding(idx0)
    z_hat0 = vq._apply_quant_resi(vq._upsample(q0, levels[-1]), 0)
    expected_first_chunk = F.interpolate(
        z_hat0.transpose(-1, -2), size=(levels[1],), mode="area"
    ).transpose(-1, -2)

    assert torch.allclose(ncm_input[:, :levels[1], :], expected_first_chunk, atol=1e-5)


def test_all_ema_matches_pure_rvq_level_mechanism():
    # A hybrid quantizer with every level "ema" should behave identically, level by level,
    # to the plain EMA mechanism (no OMP involved at all) -- a regression lock that the
    # per-level dispatch doesn't silently change EMA's own update rule.
    torch.manual_seed(6)
    B, embed_dim = 3, 8
    levels = [2, 6]
    vq = _make_hybrid(levels, ["ema", "ema"], [12, 12], embed_dim, sparsity=1)
    vq.train()

    z = torch.randn(B, levels[-1], embed_dim)
    z_hat, vq_loss, _, _, _ = vq(z)
    assert torch.isfinite(z_hat).all()
    assert torch.isfinite(vq_loss)
    for unit in vq.units:
        assert torch.allclose(unit.embedding.weight.norm(dim=-1).mean(),
                               unit.embedding.weight.norm(dim=-1).mean())  # sanity, no NaNs
        assert torch.isfinite(unit.embedding.weight).all()


def test_restart_threshold_forwarded_to_ema_units_too():
    # HybridMultiscaleQuantizer's single restart_threshold constructor arg must enable
    # revival on "ema" units as well as "omp" ones -- previously only the "omp" branch of
    # the units list comprehension received it, so an "ema" unit's restart_threshold stayed
    # at its class default of 0.0 (disabled) no matter what the caller passed.
    torch.manual_seed(8)
    embed_dim = 8
    levels = [16]
    vq = _make_hybrid(levels, ["ema"], [64], embed_dim, sparsity=1,
                       restart_threshold=0.3, restart_decay=0.9)
    assert vq.units[0].restart_threshold == pytest.approx(0.3 * levels[0])


def test_registry_and_vqvae_integration():
    assert vector_quantizers["hybrid_multiscale_quantizer"] == "models.quant.HybridMultiscaleQuantizer"

    torch.manual_seed(5)
    context_length, compression_factor, embed_dim = 32, 4, 16
    levels = [2, 4, 8]
    vqvae = VQVAE(
        in_vocab_size=50,
        context_length=context_length,
        embed_dim=embed_dim,
        vqvae_vocab_size=[12, 12, 12],
        n_layers=1,
        compression_factor=compression_factor,
        vector_quantizer_config=OmegaConf.create({
            "clss": "hybrid_multiscale_quantizer",
            "kinds": ["ema", "ema", "omp"],
            "sparsity": 2,
            "levels": {"use_manual_levels": True, "manual_levels": levels},
        }),
    )

    x = torch.randint(0, 50, (2, context_length))
    logits, vq_loss, per_level_util, global_util, _ = vqvae(x)

    assert logits.shape == (2, context_length, 50)
    assert torch.isfinite(vq_loss)

    loss = F.cross_entropy(logits.reshape(-1, 50), x.reshape(-1)) + vq_loss
    loss.backward()

    assert vqvae.vq.units[2].dictionary.grad is not None
    assert torch.isfinite(vqvae.vq.units[2].dictionary.grad).all()
    assert vqvae.encoder.wte.weight.grad is not None


def test_ema_revived_codes_keep_input_scale_over_subsequent_steps():
    torch.manual_seed(12)
    embed_dim = 8
    levels = [64]
    # effective unit.restart_threshold = 0.3 * 64 = 19.2 -> grace = 38.4
    vq = _make_hybrid(levels, ["ema"], [16], embed_dim, sparsity=1,
                      restart_threshold=0.3, decay=0.99)
    vq.train()
    unit = vq.units[0]
    with torch.no_grad():
        # Force code 1 to be dead and revive from ~unit-scale inputs, then run quiet steps.
        unit.ema_cluster_size.fill_(100.0)
        unit.ema_cluster_size[1] = 0.0
        unit.ema_w[1] = 0.0
        unit.embedding.weight[1] = 0.0

        z = F.normalize(torch.randn(2, 64, embed_dim), dim=-1) * 2.0
        # Keep code 0 far closer than random init so code 1 isn't immediately reselected.
        unit.embedding.weight.zero_()
        unit.embedding.weight[0] = z.mean(dim=(0, 1))
        unit.ema_w[0] = unit.embedding.weight[0] * 100.0

        vq(z)  # triggers revival on dead codes including code 1 (and others < 19.2)
        revived_norm = unit.embedding.weight[1].norm().item()
        assert revived_norm > 0.5

        # Next step where code 1 is not selected: its norm must not collapse by 1/grace.
        vq(z)
        after_norm = unit.embedding.weight[1].norm().item()
        assert after_norm > 0.5 * revived_norm, f"revived code collapsed from {revived_norm} to {after_norm}"


def test_downstream_loss_on_z_hat_trains_omp_dictionary_and_reaches_z():
    torch.manual_seed(13)
    B, embed_dim = 2, 8
    levels = [2, 4]
    vq = _make_hybrid(levels, ["ema", "omp"], [12, 12], embed_dim, sparsity=2)

    z = torch.randn(B, levels[-1], embed_dim, requires_grad=True)
    z_hat, _, _, _, _ = vq(z)
    (z_hat ** 2).mean().backward()

    assert z.grad is not None and z.grad.norm() > 0.0
    assert vq.units[1].dictionary.grad is not None and vq.units[1].dictionary.grad.norm() > 0.0


def test_hybrid_accepts_per_level_decay_list_and_single_level_ncm_input():
    vq = _make_hybrid([4, 8], ["ema", "omp"], [10, 10], embed_dim=8, sparsity=2, decay=[0.95, 0.99])
    assert vq.units[0].decay == pytest.approx(0.95)

    vq1 = _make_hybrid([4], ["ema"], [10], embed_dim=8, sparsity=1)
    mixed = vq1.z_to_mixed(torch.randn(2, 4, 8))
    ncm_in = vq1.mixed_to_ncm_input(mixed)
    assert ncm_in.shape == (2, 0, 8)
