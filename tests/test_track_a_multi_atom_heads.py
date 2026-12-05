import torch
import torch.nn.functional as F

from scripts.train_xsum_omp_s2 import (
    SCHEDULES,
    CoupledMultiAtomHead,
    IndependentMultiAtomHead,
    MultiAtomXSumGenerator,
    SharedCoupledMultiAtomHead,
)


def test_coupled_and_independent_multi_atom_heads_forward_backward_sample():
    torch.manual_seed(0)
    B, L, n_embd, vq_dim, V, s = 2, 10, 32, 16, 24, 2
    D_norm = F.normalize(torch.randn(V, vq_dim), p=2, dim=-1)
    h = torch.randn(B, L, n_embd, requires_grad=True)
    # Distinct support pairs
    sup0 = torch.randint(0, V, (B, L))
    sup1 = (sup0 + 1) % V
    tgt_sup = torch.stack([sup0, sup1], dim=-1)
    tgt_alp = torch.rand(B, L, s)

    for head in [
        CoupledMultiAtomHead(n_embd, vq_dim, V, s),
        IndependentMultiAtomHead(n_embd, V, s),
    ]:
        h_in = h.detach().clone().requires_grad_(True)
        logits_list, alpha_pred = head.forward_teacher_forced(h_in, tgt_sup, D_norm)
        assert len(logits_list) == s
        assert all(lk.shape == (B, L, V) for lk in logits_list)
        assert alpha_pred.shape == (B, L, s)

        if isinstance(head, CoupledMultiAtomHead):
            # Slot 1 must mask out slot 0's chosen index
            masked_vals = logits_list[1].gather(-1, sup0.unsqueeze(-1)).squeeze(-1)
            assert (masked_vals <= -1e8).all()

        loss = sum(
            F.cross_entropy(lk.reshape(-1, V), tgt_sup[..., k].reshape(-1))
            for k, lk in enumerate(logits_list)
        ) + F.mse_loss(alpha_pred, tgt_alp)
        loss.backward()
        assert h_in.grad is not None and torch.isfinite(h_in.grad).all()

        # Sampling guarantees distinct atoms and non-negative alpha when clamp_nonneg=True
        sup_g, alp_g = head.sample_level(
            h_in.detach(), D_norm, temperature=0.0, coherence_thresh=0.6, clamp_nonneg=True
        )
        assert sup_g.shape == (B, L, s)
        assert alp_g.shape == (B, L, s)
        assert (sup_g[..., 0] != sup_g[..., 1]).all()
        assert (alp_g >= 0.0).all()

        g = torch.Generator().manual_seed(42)
        sup_s, alp_s = head.sample_level(
            h_in.detach(), D_norm, temperature=0.7, top_p=0.9, generator=g,
            coherence_thresh=0.6, clamp_nonneg=True,
        )
        assert (sup_s[..., 0] != sup_s[..., 1]).all()
        assert (alp_s >= 0.0).all()


def test_multi_atom_generator_k6_and_k9_schedules():
    torch.manual_seed(1)
    B, P, ctx_dim, vq_dim, V = 2, 8, 24, 16, 20
    levels = [2, 4, 6]
    kinds = ["ema", "omp", "omp"]
    s = 2
    gen = MultiAtomXSumGenerator(
        vqvae_embed_dim=vq_dim,
        levels=levels,
        level_kinds=kinds,
        codebook_v=V,
        sparsity=s,
        head_mode="coupled",
        prefix_len=P,
        n_embd=32,
        n_layer=2,
        n_head=4,
        dropout=0.0,
        ctx_dim=ctx_dim,
    )
    prefix_ctx = torch.randn(B, P, ctx_dim)
    x_target = torch.randn(B, sum(levels), vq_dim)
    dicts = [None, F.normalize(torch.randn(V, vq_dim), dim=-1), F.normalize(torch.randn(V, vq_dim), dim=-1)]
    targets = [
        torch.randint(0, V, (B, levels[0])),
        (torch.stack([torch.zeros(B, levels[1], dtype=torch.long), torch.ones(B, levels[1], dtype=torch.long)], -1), torch.rand(B, levels[1], s)),
        (torch.stack([torch.zeros(B, levels[2], dtype=torch.long), torch.ones(B, levels[2], dtype=torch.long)], -1), torch.rand(B, levels[2], s)),
    ]
    outs = gen(prefix_ctx, x_target, targets, dicts)
    assert outs[0].shape == (B, levels[0], V)
    assert len(outs[1][0]) == s and outs[1][1].shape == (B, levels[1], s)
    assert len(outs[2][0]) == s and outs[2][1].shape == (B, levels[2], s)

    # Single-level hidden path matches shape
    h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
    h_lv = gen.forward_single_level_hidden(h_prefix, torch.randn(B, levels[1], vq_dim), 1)
    assert h_lv.shape == (B, levels[1], 32)


def test_s4_shared_and_coupled_heads_and_shallow_schedules():
    torch.manual_seed(7)
    B, L, n_embd, vq_dim, V, s = 2, 8, 32, 16, 32, 4
    D_norm = F.normalize(torch.randn(V, vq_dim), p=2, dim=-1)
    h = torch.randn(B, L, n_embd)
    # 4 distinct indices per position
    base = torch.randint(0, V, (B, L))
    tgt_sup = torch.stack([(base + k) % V for k in range(s)], dim=-1)
    tgt_alp = torch.rand(B, L, s)

    coupled = CoupledMultiAtomHead(n_embd, vq_dim, V, s)
    shared = SharedCoupledMultiAtomHead(n_embd, vq_dim, V, s)
    # Shared head must be strictly leaner than separate-classifier coupled head at realistic dims
    assert sum(p.numel() for p in SharedCoupledMultiAtomHead(384, 256, 2048, 4).parameters()) < (
        sum(p.numel() for p in CoupledMultiAtomHead(384, 256, 2048, 4).parameters())
    )

    for head in (coupled, shared):
        h_in = h.clone().requires_grad_(True)
        logits_list, alpha_pred = head.forward_teacher_forced(h_in, tgt_sup, D_norm)
        assert len(logits_list) == s
        assert alpha_pred.shape == (B, L, s)
        # Every slot k > 0 must mask out all previous slots 0..k-1
        for k in range(1, s):
            prev_vals = logits_list[k].gather(-1, tgt_sup[..., :k])
            assert (prev_vals <= -1e8).all()
        loss = sum(
            F.cross_entropy(lk.reshape(-1, V), tgt_sup[..., k].reshape(-1))
            for k, lk in enumerate(logits_list)
        ) + F.mse_loss(alpha_pred, tgt_alp)
        loss.backward()
        assert h_in.grad is not None and torch.isfinite(h_in.grad).all()

        # Sampling guarantees all 4 atoms are distinct
        for temp in (0.0, 0.7):
            g = torch.Generator().manual_seed(11)
            sup_out, alp_out = head.sample_level(
                h.detach(), D_norm, temperature=temp, top_p=0.9, generator=g,
                coherence_thresh=0.35, clamp_nonneg=False,
            )
            assert sup_out.shape == (B, L, s)
            assert alp_out.shape == (B, L, s)
            for a in range(s):
                for b in range(a + 1, s):
                    assert (sup_out[..., a] != sup_out[..., b]).all()

    # Check k4 and k5 schedules exist and end at 48
    for name, expected_k in (("k5", 5), ("k4", 4)):
        assert len(SCHEDULES[name]["levels"]) == expected_k
        assert SCHEDULES[name]["levels"][-1] == 48
        assert len(SCHEDULES[name]["kinds"]) == expected_k

    # Check MultiAtomXSumGenerator accepts head_mode="shared_coupled" with s=4
    gen = MultiAtomXSumGenerator(
        vqvae_embed_dim=vq_dim,
        levels=[2, 4, 6],
        level_kinds=["ema", "omp", "omp"],
        codebook_v=V,
        sparsity=s,
        head_mode="shared_coupled",
        prefix_len=6,
        n_embd=n_embd,
        n_layer=2,
        n_head=4,
        dropout=0.0,
        ctx_dim=24,
    )
    prefix_ctx = torch.randn(B, 6, 24)
    x_target = torch.randn(B, 12, vq_dim)
    dicts = [None, D_norm, D_norm]
    targets = [
        torch.randint(0, V, (B, 2)),
        (torch.stack([(torch.arange(4) + k) % V for k in range(s)], -1).unsqueeze(0).expand(B, -1, -1), torch.rand(B, 4, s)),
        (torch.stack([(torch.arange(6) + k) % V for k in range(s)], -1).unsqueeze(0).expand(B, -1, -1), torch.rand(B, 6, s)),
    ]
    outs = gen(prefix_ctx, x_target, targets, dicts)
    assert len(outs[1][0]) == s and outs[1][1].shape == (B, 4, s)
    assert len(outs[2][0]) == s and outs[2][1].shape == (B, 6, s)


def test_asymmetric_tail_temperature_greedy_refinement():
    torch.manual_seed(19)
    B, L, n_embd, vq_dim, V, s = 2, 12, 32, 16, 32, 4
    D_norm = F.normalize(torch.randn(V, vq_dim), p=2, dim=-1)
    h = torch.randn(B, L, n_embd)

    for head in (
        CoupledMultiAtomHead(n_embd, vq_dim, V, s),
        SharedCoupledMultiAtomHead(n_embd, vq_dim, V, s),
        IndependentMultiAtomHead(n_embd, V, s),
    ):
        # Greedy baseline (slot 0 + tail all T=0.0)
        sup_greedy, _ = head.sample_level(
            h, D_norm, temperature=0.0, coherence_thresh=0.6, clamp_nonneg=False,
        )
        # Asymmetric: slot 0 sampled at T=0.7, tail slots forced greedy (T=0.0)
        # Two different RNG seeds should produce different slot-0 draws while
        # matching greedy whenever slot 0 happens to agree (and for IndependentHead,
        # tail slots must match greedy identically regardless of slot 0).
        g1 = torch.Generator().manual_seed(101)
        g2 = torch.Generator().manual_seed(202)
        sup_a, _ = head.sample_level(
            h, D_norm, temperature=0.7, top_p=0.95, generator=g1,
            coherence_thresh=0.6, clamp_nonneg=False, tail_temperature=0.0,
        )
        sup_b, _ = head.sample_level(
            h, D_norm, temperature=0.7, top_p=0.95, generator=g2,
            coherence_thresh=0.6, clamp_nonneg=False, tail_temperature=0.0,
        )
        # Slot 0 is stochastic across seeds
        assert not torch.equal(sup_a[..., 0], sup_b[..., 0])
        # Same seed with tail_temperature=0.0 is deterministic and distinct across all 4 slots
        g1_rep = torch.Generator().manual_seed(101)
        sup_a2, _ = head.sample_level(
            h, D_norm, temperature=0.7, top_p=0.95, generator=g1_rep,
            coherence_thresh=0.6, clamp_nonneg=False, tail_temperature=0.0,
        )
        assert torch.equal(sup_a, sup_a2)
        for a in range(s):
            for b in range(a + 1, s):
                assert (sup_a[..., a] != sup_a[..., b]).all()
        # Where slot 0 matched greedy, all tail slots must match greedy identically
        same0 = sup_a[..., 0] == sup_greedy[..., 0]
        if same0.any():
            assert torch.equal(sup_a[same0], sup_greedy[same0])
