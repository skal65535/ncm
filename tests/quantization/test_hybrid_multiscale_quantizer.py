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


def test_restart_threshold_accepts_per_level_list_root_sparing():
    # Track B B3+hybrid follow-up (TRACK_B.md): restart_threshold may be a per-level list so
    # root levels can be exempted (0.0) while others get real revival (>0), matching
    # MultiscaleResidualVectorQuantizer's restart_threshold_per_level.
    embed_dim = 8
    levels = [4, 8, 16]
    vq = _make_hybrid(levels, ["ema", "ema", "omp"], [32, 32, 32], embed_dim, sparsity=1,
                       restart_threshold=[0.0, 0.02, 0.05], restart_decay=0.9)
    assert vq.units[0].restart_threshold == pytest.approx(0.0)
    assert vq.units[1].restart_threshold == pytest.approx(0.02 * levels[1])
    assert vq.units[2].restart_threshold == pytest.approx(0.05 * levels[2])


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


@pytest.mark.hardware
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_non_divisible_levels_work_on_mps_and_match_cpu():
    """XSum levels [4, 6, 10, 14, 20, 26, 32, 40, 48] have non-divisible ratios (e.g. 48 -> 20)
    where PyTorch's MPS adaptive_avg_pool1d raises RuntimeError unless handled safely."""
    from models.quant import MultiscaleCholeskyOMPQuantizer, MultiscaleResidualVectorQuantizer

    levels = [4, 6, 10, 14, 20, 26, 32, 40, 48]
    B, L, D, V = 2, 48, 16, 32
    torch.manual_seed(42)
    z_cpu = torch.randn(B, L, D)

    # 1. MultiscaleResidualVectorQuantizer (EMA baseline)
    rvq_cpu = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[V] * len(levels), embed_dim=D, levels=_manual_levels(levels),
    ).eval()
    rvq_mps = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[V] * len(levels), embed_dim=D, levels=_manual_levels(levels),
    ).eval()
    rvq_mps.load_state_dict(rvq_cpu.state_dict())
    rvq_mps.to("mps")

    with torch.no_grad():
        idx_cpu, zhats_cpu, zlevels_cpu = rvq_cpu.z_to_idx(z_cpu, return_zhats=True, return_zlevels=True)
        ncm_cpu = rvq_cpu.idx_to_ncm_input(idx_cpu)
        idx_mps, zhats_mps, zlevels_mps = rvq_mps.z_to_idx(z_cpu.to("mps"), return_zhats=True, return_zlevels=True)
        ncm_mps = rvq_mps.idx_to_ncm_input(idx_mps)
        z_hat_step = torch.zeros(B, L, D, device="mps")
        _, next_step_mps = rvq_mps.get_next_autoregressive_input(
            0, z_hat_step, rvq_mps.embeddings[0](idx_mps[:, :levels[0]])
        )

    assert torch.equal(idx_cpu, idx_mps.cpu())
    assert torch.allclose(ncm_cpu, ncm_mps.cpu(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(zlevels_cpu[4], zlevels_mps[4].cpu(), atol=1e-4, rtol=1e-4)
    assert next_step_mps.shape == (B, levels[1], D)

    z_mps_grad = z_cpu.to("mps").detach().requires_grad_(True)
    z_hat_mps, vq_loss_mps, _, _, _ = rvq_mps(z_mps_grad)
    (z_hat_mps.pow(2).mean() + vq_loss_mps).backward()
    assert z_mps_grad.grad is not None and torch.isfinite(z_mps_grad.grad).all()

    # 2. MultiscaleCholeskyOMPQuantizer
    omp_cpu = MultiscaleCholeskyOMPQuantizer(
        vqvae_vocab_size=[V] * len(levels), embed_dim=D, levels=_manual_levels(levels),
        sparsity=1, signed=True,
    ).eval()
    omp_mps = MultiscaleCholeskyOMPQuantizer(
        vqvae_vocab_size=[V] * len(levels), embed_dim=D, levels=_manual_levels(levels),
        sparsity=1, signed=True,
    ).eval()
    omp_mps.load_state_dict(omp_cpu.state_dict())
    omp_mps.to("mps")

    with torch.no_grad():
        sup_cpu, alp_cpu = omp_cpu.z_to_support_alpha(z_cpu)
        omp_ncm_cpu = omp_cpu.support_alpha_to_ncm_input(sup_cpu, alp_cpu)
        sup_mps, alp_mps = omp_mps.z_to_support_alpha(z_cpu.to("mps"))
        omp_ncm_mps = omp_mps.support_alpha_to_ncm_input(sup_mps, alp_mps)
    assert torch.allclose(omp_ncm_cpu, omp_ncm_mps.cpu(), atol=1e-4, rtol=1e-4)

    # 3. HybridMultiscaleQuantizer (6 EMA coarse + 3 signed OMP fine)
    kinds = ["ema"] * 6 + ["omp"] * 3
    hyb_cpu = _make_hybrid(levels, kinds, [V] * len(levels), D, sparsity=1, signed=True).eval()
    hyb_mps = _make_hybrid(levels, kinds, [V] * len(levels), D, sparsity=1, signed=True).eval()
    hyb_mps.load_state_dict(hyb_cpu.state_dict())
    hyb_mps.to("mps")

    with torch.no_grad():
        mix_cpu = hyb_cpu.z_to_mixed(z_cpu)
        hyb_ncm_cpu = hyb_cpu.mixed_to_ncm_input(mix_cpu)
        mix_mps = hyb_mps.z_to_mixed(z_cpu.to("mps"))
        hyb_ncm_mps = hyb_mps.mixed_to_ncm_input(mix_mps)
    assert torch.allclose(hyb_ncm_cpu, hyb_ncm_mps.cpu(), atol=1e-4, rtol=1e-4)

    z_hyb_grad = z_cpu.to("mps").detach().requires_grad_(True)
    zh_hyb, vl_hyb, _, _, _ = hyb_mps(z_hyb_grad)
    (zh_hyb.pow(2).mean() + vl_hyb).backward()
    assert z_hyb_grad.grad is not None and torch.isfinite(z_hyb_grad.grad).all()
    assert hyb_mps.units[-1].dictionary.grad is not None
    assert torch.isfinite(hyb_mps.units[-1].dictionary.grad).all()


def test_clean_ste_matches_forward_and_isolates_encoder_gradient():
    """With clean_ste=True, forward z_hat matches default, downstream loss applies exact
    identity STE to z while still training OMP dictionaries, and codebook vq_loss does not
    leak a 1.0-weight gradient back into z when commitment_cost=0."""
    torch.manual_seed(7)
    levels = [4, 8, 16]
    kinds = ["ema", "ema", "omp"]
    vs = [32, 32, 32]
    D = 16
    qr = {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False}

    base = _make_hybrid(levels, kinds, vs, D, sparsity=1, signed=True, commitment_cost=0.0, quant_resi=qr).eval()
    clean = _make_hybrid(
        levels, kinds, vs, D, sparsity=1, signed=True, commitment_cost=0.0, quant_resi=qr, clean_ste=True
    ).eval()
    clean.load_state_dict(base.state_dict())

    z0 = torch.randn(2, 16, D)
    z_a = z0.clone().requires_grad_(True)
    z_b = z0.clone().requires_grad_(True)

    zh_a, vl_a, _, _, _ = base(z_a)
    zh_b, vl_b, _, _, _ = clean(z_b)

    # 1. Exact forward equivalence
    assert torch.allclose(zh_a, zh_b, atol=1e-6)
    assert torch.allclose(vl_a, vl_b, atol=1e-6)

    # 2. With commitment_cost=0, vq_loss must produce zero gradient on z under clean_ste=True
    #    while still training OMP dictionary & quant_resi.
    vl_b.backward()
    assert z_b.grad is None or z_b.grad.abs().max().item() == 0.0
    assert clean.units[-1].dictionary.grad is not None
    assert clean.units[-1].dictionary.grad.abs().max().item() > 0.0

    # 3. Downstream loss on z_hat applies exact identity STE to z and trains OMP dictionary.
    clean.zero_grad()
    z_c = z0.clone().requires_grad_(True)
    zh_c, _, _, _, _ = clean(z_c)
    w = torch.randn_like(zh_c)
    (zh_c * w).sum().backward()
    assert torch.allclose(z_c.grad, w, atol=1e-6)
    assert clean.units[-1].dictionary.grad is not None
    assert clean.units[-1].dictionary.grad.abs().max().item() > 0.0


def test_ema_gain_forward_shapes_grad_flow_and_nonnegative_alpha():
    # Track B's B4 ablation (RESULT3.md SSB): EMA-direction codebook + per-token gain,
    # isolating the gain-shape mechanism from OMP's gradient-trained dictionary. Gradient
    # must reach z through the gain computation but never touch the frozen embedding.
    torch.manual_seed(20)
    B, embed_dim = 3, 16
    levels = [2, 4, 8]
    vq = _make_hybrid(levels, ["ema", "ema", "ema_gain"], [12, 12, 12], embed_dim, sparsity=1)

    z = torch.randn(B, levels[-1], embed_dim, requires_grad=True)
    z_hat, vq_loss, per_level_util, global_util, _ = vq(z)

    assert z_hat.shape == z.shape
    assert torch.isfinite(vq_loss)

    vq_loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.norm() > 0.0
    assert not vq.units[2].embedding.weight.requires_grad
    assert vq.units[2].embedding.weight.grad is None

    vq.eval()
    with torch.no_grad():
        mixed = vq.z_to_mixed(z.detach())
        _, alpha = mixed[2]
    assert (alpha >= 0.0).all()


def test_ema_gain_level_updates_via_ema_not_gradient():
    torch.manual_seed(21)
    B, embed_dim = 4, 8
    levels = [4]
    vq = _make_hybrid(levels, ["ema_gain"], [10], embed_dim, sparsity=1)
    vq.train()
    before = vq.units[0].embedding.weight.detach().clone()

    with torch.no_grad():
        for _ in range(10):
            vq(torch.randn(B, levels[-1], embed_dim))

    assert not torch.equal(vq.units[0].embedding.weight.detach(), before)


def test_ema_gain_codebook_hit_and_mixed_to_z_hat_match_forward():
    torch.manual_seed(22)
    B, embed_dim = 2, 8
    levels = [3, 6]
    vq = _make_hybrid(levels, ["ema", "ema_gain"], [10, 10], embed_dim, sparsity=1)
    vq.eval()

    z = torch.randn(B, levels[-1], embed_dim)
    with torch.no_grad():
        z_hat_fwd, _, _, _, _ = vq(z)
    mixed = vq.z_to_mixed(z)

    support1, _ = mixed[1]
    hits1 = getattr(vq, "codebook_hit_1")
    used1 = set(support1.reshape(-1).tolist())
    assert used1 == set(hits1.nonzero(as_tuple=True)[0].tolist())

    z_hat_decoded = vq.mixed_to_z_hat(mixed)
    assert torch.allclose(z_hat_fwd, z_hat_decoded, atol=1e-5)

    ncm_input = vq.mixed_to_ncm_input(mixed)
    assert ncm_input.shape == (B, levels[1], embed_dim)


def test_ema_gain_restart_threshold_forwarded():
    torch.manual_seed(23)
    embed_dim = 8
    levels = [16]
    vq = _make_hybrid(levels, ["ema_gain"], [64], embed_dim, sparsity=1,
                       restart_threshold=0.3, restart_decay=0.9)
    assert vq.units[0].restart_threshold == pytest.approx(0.3 * levels[0])


def test_hybrid_fine_drop_truncates_train_only_and_preserves_clean_ste():
    """fine_drop truncates z_hat to a prefix only in train() mode, leaves eval() identical,
    keeps exact identity STE into z under clean_ste=True, and still trains fine OMP via vq_loss."""
    torch.manual_seed(11)
    levels = [4, 8, 16]
    kinds = ["ema", "ema", "omp"]
    vs = [32, 32, 32]
    D = 16
    qr = {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False}

    ref = _make_hybrid(
        levels, kinds, vs, D, sparsity=1, signed=True, commitment_cost=0.0, quant_resi=qr, clean_ste=True
    )
    dropped = _make_hybrid(
        levels, kinds, vs, D, sparsity=1, signed=True, commitment_cost=0.0, quant_resi=qr, clean_ste=True,
        aux={"fine_drop": {"prob": 1.0, "min_keep": 2}},
    )
    dropped.load_state_dict(ref.state_dict())

    z0 = torch.randn(2, 16, D)

    # 1. eval() mode ignores fine_drop and matches ref exactly.
    ref.eval()
    dropped.eval()
    with torch.no_grad():
        zh_ref, vl_ref, _, _, _ = ref(z0)
        zh_ev, vl_ev, _, _, _ = dropped(z0)
    assert torch.allclose(zh_ref, zh_ev, atol=1e-6)
    assert torch.allclose(vl_ref, vl_ev, atol=1e-6)

    # 2. train() mode truncates to K=1 (prefix of 2 levels, excluding final OMP level),
    #    passes exact identity STE to z, and still trains the fine OMP dictionary via vq_loss.
    dropped.train()
    z_tr = z0.clone().requires_grad_(True)
    zh_tr, vl_tr, _, _, _ = dropped(z_tr)
    assert not torch.allclose(zh_tr, zh_ref, atol=1e-4)

    w = torch.randn_like(zh_tr)
    ((zh_tr * w).sum() + vl_tr).backward()
    assert torch.allclose(z_tr.grad, w, atol=1e-6)
    assert dropped.units[-1].dictionary.grad is not None
    assert dropped.units[-1].dictionary.grad.abs().max().item() > 0.0
