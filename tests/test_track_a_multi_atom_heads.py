import torch
import torch.nn.functional as F

from scripts.train_xsum_omp_s2 import (
    CoupledMultiAtomHead,
    IndependentMultiAtomHead,
    MultiAtomXSumGenerator,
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
