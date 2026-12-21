import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.quant import MultiscaleCholeskyOMPQuantizer
from models.vqvae import VQVAE
from utils.registry import vector_quantizers


def _manual_levels(levels):
    return OmegaConf.create({"use_manual_levels": True, "manual_levels": list(levels)})


def _make_quantizer(levels, vocab_sizes, embed_dim, sparsity=2, quant_resi=None):
    return MultiscaleCholeskyOMPQuantizer(
        vqvae_vocab_size=vocab_sizes,
        embed_dim=embed_dim,
        levels=_manual_levels(levels),
        sparsity=sparsity,
        quant_resi=quant_resi,
    )


def test_forward_shapes_and_grad_flow():
    torch.manual_seed(0)
    B, embed_dim = 3, 16
    levels = [2, 4, 8]
    vq = _make_quantizer(levels, [12, 12, 12], embed_dim, sparsity=2)

    z = torch.randn(B, levels[-1], embed_dim, requires_grad=True)
    z_hat, vq_loss, per_level_util, global_util, _ = vq(z)

    assert z_hat.shape == z.shape
    assert z_hat.dtype == torch.float32
    assert torch.isfinite(vq_loss)
    assert len(per_level_util) == len(levels)
    assert all(0.0 <= u <= 1.0 for u in per_level_util)
    assert 0.0 <= global_util <= 1.0

    vq_loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert z.grad.norm() > 0.0
    for omp in vq.quantizers:
        assert omp.dictionary.grad is not None
        assert torch.isfinite(omp.dictionary.grad).all()


def test_subspace_gradient_reaches_encoder_without_commitment_loss():
    # With commitment_cost=0, the only surviving loss term is mse(z_hat, z.detach()),
    # which detaches z on its own side: any gradient reaching z must come through
    # z_hat's dependency on z via the OMP projection itself (the "subspace gradient"
    # Track B relies on), not through a straight-through shortcut.
    torch.manual_seed(5)
    B, embed_dim = 3, 16
    levels = [2, 4, 8]
    vq = _make_quantizer(levels, [12, 12, 12], embed_dim, sparsity=2)
    vq.commitment_cost = 0.0

    z = torch.randn(B, levels[-1], embed_dim, requires_grad=True)
    _, vq_loss, _, _, _ = vq(z)
    vq_loss.backward()

    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert z.grad.norm() > 0.0


def test_codebook_hit_matches_independent_encode():
    torch.manual_seed(1)
    B, embed_dim = 2, 8
    levels = [3, 6]
    vq = _make_quantizer(levels, [10, 10], embed_dim, sparsity=2)
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    with torch.no_grad():
        vq(z)
    support, _ = vq.z_to_support_alpha(z)

    pos = 0
    for i, level in enumerate(levels):
        used = set(support[:, pos:pos + level, :].reshape(-1).tolist())
        hits = getattr(vq, f"codebook_hit_{i}")
        hit_idx = set(hits.nonzero(as_tuple=True)[0].tolist())
        assert used == hit_idx
        pos += level


def test_single_level_forward_matches_raw_omp():
    torch.manual_seed(2)
    B, embed_dim, L = 4, 10, 6
    vq = _make_quantizer([L], [20], embed_dim, sparsity=3, quant_resi={"enabled": False})

    z = torch.randn(B, L, embed_dim)
    z_hat, _, _, _, _ = vq(z)

    raw_u_hat, _, _ = vq.quantizers[0](z)
    assert torch.allclose(z_hat, raw_u_hat, atol=1e-5)


def test_support_alpha_roundtrip_matches_forward():
    torch.manual_seed(3)
    B, embed_dim = 2, 12
    levels = [4, 8]
    vq = _make_quantizer(levels, [16, 16], embed_dim, sparsity=2)
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    with torch.no_grad():
        z_hat_fwd, _, _, _, _ = vq(z)

    support, alpha = vq.z_to_support_alpha(z)
    z_hat_decoded = vq.support_alpha_to_z_hat(support, alpha)

    assert torch.allclose(z_hat_fwd, z_hat_decoded, atol=1e-5)


def test_support_alpha_to_ncm_input_matches_manual_first_level():
    torch.manual_seed(6)
    B, embed_dim = 2, 12
    levels = [4, 8, 16]
    vq = _make_quantizer(levels, [16, 16, 16], embed_dim, sparsity=2)
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    support, alpha = vq.z_to_support_alpha(z)
    ncm_input = vq.support_alpha_to_ncm_input(support, alpha)

    assert ncm_input.shape == (B, sum(levels[1:]), embed_dim)

    # First chunk (length levels[1]) is level 0's own reconstruction, downsampled to
    # level 1's resolution -- nothing else has been accumulated into z_hat yet.
    s0, a0 = support[:, :levels[0], :], alpha[:, :levels[0], :]
    D0 = F.normalize(vq.quantizers[0].dictionary, p=2, dim=-1)
    u_hat0 = (a0.unsqueeze(-1) * D0[s0]).sum(dim=2)
    z_hat0 = vq._apply_quant_resi(vq._upsample(u_hat0, levels[-1]), 0)
    expected_first_chunk = F.interpolate(
        z_hat0.transpose(-1, -2), size=(levels[1],), mode="area"
    ).transpose(-1, -2)

    assert torch.allclose(ncm_input[:, :levels[1], :], expected_first_chunk, atol=1e-5)


def test_registry_and_vqvae_integration():
    torch.manual_seed(4)
    assert vector_quantizers["multiscale_cholesky_omp_quantizer"] == "models.quant.MultiscaleCholeskyOMPQuantizer"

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
            "clss": "multiscale_cholesky_omp_quantizer",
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

    for omp in vqvae.vq.quantizers:
        assert omp.dictionary.grad is not None
        assert torch.isfinite(omp.dictionary.grad).all()
    assert vqvae.encoder.wte.weight.grad is not None


def test_restart_threshold_disabled_by_default_leaves_dictionary_unrevived():
    # restart_threshold=0.0 is the default (matches every variant trained so far on this
    # branch) -- forward() must not touch the dictionary beyond gradient descent even
    # when a small vocab/large levels combination would starve most atoms of selections.
    torch.manual_seed(7)
    B, embed_dim = 4, 8
    levels = [2, 16]
    vq = _make_quantizer(levels, [64, 64], embed_dim, sparsity=1)
    vq.train()

    with torch.no_grad():
        for _ in range(20):
            z = torch.randn(B, levels[-1], embed_dim)
            vq(z)

    for omp in vq.quantizers:
        assert torch.equal(omp.ema_usage, torch.zeros_like(omp.ema_usage))


def test_restart_threshold_revives_cold_atoms_only_in_training_mode():
    torch.manual_seed(8)
    B, embed_dim = 4, 8
    levels = [16]
    vq = MultiscaleCholeskyOMPQuantizer(
        vqvae_vocab_size=[64], embed_dim=embed_dim, levels=_manual_levels(levels),
        sparsity=1, restart_threshold=0.3, restart_decay=0.9,
    )

    omp = vq.quantizers[0]
    dict_before = omp.dictionary.detach().clone()

    vq.eval()
    with torch.no_grad():
        for _ in range(20):
            vq(torch.randn(B, levels[-1], embed_dim))
    # eval() mode: VQVAE.forward() calls the quantizer with the module in eval mode, so
    # self.training is False and revival must not fire at all, regardless of threshold.
    assert torch.equal(omp.ema_usage, torch.zeros_like(omp.ema_usage))
    assert torch.equal(omp.dictionary.detach(), dict_before)

    vq.train()
    with torch.no_grad():
        for _ in range(20):
            vq(torch.randn(B, levels[-1], embed_dim))
    # With 64 atoms and only 16 positions x 4 batch = 64 draws/step, most atoms are
    # under-selected -- some must have been revived away from their original init.
    assert not torch.equal(omp.dictionary.detach(), dict_before)
    norms = omp.dictionary.detach().norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_single_level_ncm_input_returns_empty_sequence():
    vq = _make_quantizer([4], [12], embed_dim=8, sparsity=2)
    z = torch.randn(2, 4, 8)
    support, alpha = vq.z_to_support_alpha(z)
    ncm_in = vq.support_alpha_to_ncm_input(support, alpha)
    assert ncm_in.shape == (2, 0, 8)


def test_signed_flag_passes_through_to_every_level():
    # RESULT2.md SS10-15: signed selection (dropping BatchedCholeskyOMP's abs()) at s=1
    # closes most of the free-running generation gap to EMA. Default False preserves every
    # existing config/checkpoint's behavior; signed=True must reach every level's quantizer.
    vq = MultiscaleCholeskyOMPQuantizer(
        vqvae_vocab_size=[12, 12, 12], embed_dim=16,
        levels=_manual_levels([2, 4, 8]), sparsity=1, signed=True,
    )
    assert all(omp.signed for omp in vq.quantizers)

    vq_default = _make_quantizer([2, 4, 8], [12, 12, 12], embed_dim=16, sparsity=1)
    assert all(not omp.signed for omp in vq_default.quantizers)


def test_signed_true_forward_shapes_and_grad_flow():
    # Mirrors test_forward_shapes_and_grad_flow's sanity check under signed=True -- the
    # quantizer must still be a usable, differentiable module end-to-end with this flag set.
    torch.manual_seed(0)
    B, embed_dim = 3, 16
    levels = [2, 4, 8]
    vq = MultiscaleCholeskyOMPQuantizer(
        vqvae_vocab_size=[12, 12, 12], embed_dim=embed_dim,
        levels=_manual_levels(levels), sparsity=1, signed=True,
    )

    z = torch.randn(B, levels[-1], embed_dim, requires_grad=True)
    z_hat, vq_loss, per_level_util, global_util, _ = vq(z)

    assert z_hat.shape == z.shape
    assert torch.isfinite(vq_loss)
    vq_loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    for omp in vq.quantizers:
        assert omp.dictionary.grad is not None
        assert torch.isfinite(omp.dictionary.grad).all()


def test_nn_mp_pursuit_nonneg_energy_contraction_and_grad():
    from tokenization.cholesky_omp import BatchedCholeskyOMP
    from models.quant import HybridMultiscaleQuantizer

    torch.manual_seed(7)
    omp = BatchedCholeskyOMP(
        num_atoms=24, dim=16, sparsity=2, coherence_thresh=0.6, pursuit="nn_mp"
    )
    assert omp.signed is True
    assert omp.pursuit == "nn_mp"

    u = torch.randn(32, 16, requires_grad=True)
    u_hat, support, alpha = omp(u)
    assert u_hat.shape == u.shape
    assert support.shape == (32, 2)
    assert alpha.shape == (32, 2)
    # Strictly non-negative weights and distinct atoms
    assert (alpha >= 0.0).all()
    assert (support[:, 0] != support[:, 1]).all()
    # Residual energy never exceeds input energy
    res_norm = (u - u_hat).pow(2).sum(dim=-1)
    u_norm = u.pow(2).sum(dim=-1)
    assert (res_norm <= u_norm + 1e-5).all()
    # Exact reconstruction from support & alpha
    D = F.normalize(omp.dictionary, p=2, dim=-1)
    recon = (alpha.unsqueeze(-1) * D[support]).sum(dim=1)
    assert torch.allclose(u_hat, recon, atol=1e-5)

    # Full gradient flow to both dictionary and u
    loss = (u - u_hat).pow(2).mean()
    loss.backward()
    assert omp.dictionary.grad is not None and torch.isfinite(omp.dictionary.grad).all()
    assert omp.dictionary.grad.norm() > 0.0
    assert u.grad is not None and torch.isfinite(u.grad).all()

    # Pass-through via HybridMultiscaleQuantizer with clean_ste=True
    hq = HybridMultiscaleQuantizer(
        vqvae_vocab_size=[16, 16],
        embed_dim=16,
        levels=_manual_levels([4, 8]),
        kinds=["ema", "omp"],
        sparsity=2,
        coherence_thresh=0.6,
        signed=True,
        clean_ste=True,
        pursuit="nn_mp",
    )
    assert hq.units[1].pursuit == "nn_mp"
    z = torch.randn(2, 8, 16, requires_grad=True)
    z_hat, vq_loss, _, _, _ = hq(z)
    assert torch.isfinite(vq_loss)
    (z_hat.pow(2).mean() + vq_loss).backward()
    assert hq.units[1].dictionary.grad is not None
    assert hq.units[1].dictionary.grad.norm() > 0.0
    with torch.no_grad():
        mixed = hq.z_to_mixed(z.detach())
        assert mixed[1][0].shape == (2, 8, 2)
        assert (mixed[1][1] >= 0.0).all()
        z_hat2 = hq.mixed_to_z_hat(mixed)
        assert torch.allclose(z_hat.detach(), z_hat2, atol=1e-4)

    with pytest.raises(ValueError):
        BatchedCholeskyOMP(num_atoms=8, dim=8, sparsity=2, pursuit="invalid")
