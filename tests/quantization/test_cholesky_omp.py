import torch
from tokenization.cholesky_omp import BatchedCholeskyOMP, revive_dead_codes_
import tokenization.cholesky_omp as cholesky_omp_module


def test_omp_orthogonality_and_exact_recovery():
    torch.manual_seed(42)
    V, d, s = 64, 32, 3
    omp = BatchedCholeskyOMP(num_atoms=V, dim=d, sparsity=s, eps=1e-6)

    with torch.no_grad():
        D = torch.nn.functional.normalize(omp.dictionary, dim=-1)
        true_idx = torch.stack([torch.randperm(V)[:s] for _ in range(16)])
        true_weights = torch.randn(16, s)
        x = torch.bmm(true_weights.unsqueeze(1), D[true_idx]).squeeze(1)

    x_hat, support, alpha = omp(x)
    residual = x - x_hat

    rel_err = residual.norm(dim=-1) / x.norm(dim=-1)
    assert torch.all(rel_err < 1e-4), f"Max relative error too high: {rel_err.max()}"

    D_S = D[support]
    inner_prods = torch.bmm(D_S, residual.unsqueeze(-1)).abs().max()
    assert inner_prods < 1e-4, f"Residual not orthogonal: {inner_prods}"


def test_omp_gradient_flow_bf16():
    torch.manual_seed(0)
    B, L, d = 4, 16, 64
    omp = BatchedCholeskyOMP(num_atoms=128, dim=d, sparsity=4)

    u = torch.randn(B, L, d, dtype=torch.bfloat16, requires_grad=True)
    u_hat, support, alpha = omp(u)

    assert u_hat.shape == (B, L, d) and u_hat.dtype == torch.bfloat16
    assert support.shape == (B, L, 4)

    loss = ((u - u_hat) ** 2).mean()
    loss.backward()

    assert u.grad is not None and not torch.isnan(u.grad).any()
    assert omp.dictionary.grad is not None and not torch.isnan(omp.dictionary.grad).any()
    assert omp.dictionary.grad.norm() > 0.0


def test_project_given_support_matches_forward():
    # forward() is project_given_support() called on its own greedily-selected support;
    # regression-locks the refactor that factored the projection math out of forward().
    torch.manual_seed(1)
    B, L, d = 3, 5, 16
    omp = BatchedCholeskyOMP(num_atoms=32, dim=d, sparsity=2)

    u = torch.randn(B, L, d)
    u_hat, support, alpha = omp(u)

    u_hat_direct, alpha_direct = omp.project_given_support(u, support)

    assert torch.allclose(u_hat, u_hat_direct)
    assert torch.allclose(alpha, alpha_direct)


def test_project_given_support_with_externally_chosen_support():
    # A predictor's own support choice (not this module's greedy selection) must still
    # yield the optimal ridge-regularized projection onto exactly those atoms.
    torch.manual_seed(2)
    V, d, s = 20, 8, 3
    omp = BatchedCholeskyOMP(num_atoms=V, dim=d, sparsity=s, eps=1e-6)

    with torch.no_grad():
        D = torch.nn.functional.normalize(omp.dictionary, dim=-1)
        true_idx = torch.stack([torch.randperm(V)[:s] for _ in range(10)])
        true_weights = torch.randn(10, s)
        x = torch.bmm(true_weights.unsqueeze(1), D[true_idx]).squeeze(1)

    u_hat, alpha = omp.project_given_support(x, true_idx)
    residual = x - u_hat

    rel_err = residual.norm(dim=-1) / x.norm(dim=-1)
    assert torch.all(rel_err < 1e-4), f"Max relative error too high: {rel_err.max()}"
    assert u_hat.shape == x.shape
    assert alpha.shape == (10, s)


def test_ema_usage_not_in_state_dict():
    # ema_usage must be persistent=False: checkpoints saved before this buffer existed
    # (every OMP checkpoint trained earlier in this branch) load it via strict state_dict
    # loading, which fails on any unexpected *or* missing key -- a persistent buffer added
    # to an existing class breaks every old checkpoint's reload.
    omp = BatchedCholeskyOMP(num_atoms=8, dim=4, sparsity=1)
    assert "ema_usage" not in omp.state_dict()

    old_style_state = {"dictionary": omp.dictionary.detach().clone()}
    omp.load_state_dict(old_style_state)  # must not raise


def test_revive_dead_atoms_disabled_by_default_is_noop():
    torch.manual_seed(3)
    omp = BatchedCholeskyOMP(num_atoms=8, dim=4, sparsity=1)
    dict_before = omp.dictionary.detach().clone()

    flat_input = torch.randn(32, 4)
    support = torch.zeros(32, 1, dtype=torch.long)  # every residual "selects" atom 0
    omp.revive_dead_atoms(flat_input, support)

    assert torch.equal(omp.dictionary.detach(), dict_before)
    assert torch.equal(omp.ema_usage, torch.zeros(8))


def test_revive_dead_atoms_revives_never_selected_atom():
    torch.manual_seed(4)
    V, d = 8, 4
    omp = BatchedCholeskyOMP(num_atoms=V, dim=d, sparsity=1, restart_threshold=0.5, restart_decay=0.99)
    dict_before = omp.dictionary.detach().clone()

    # Every step only ever selects atom 0; atoms 1..7 never get a single vote, so their
    # EMA usage never leaves 0 and they must eventually be reseeded from real residuals.
    support = torch.zeros(32, 1, dtype=torch.long)
    for _ in range(50):
        flat_input = torch.randn(32, d)
        omp.revive_dead_atoms(flat_input, support)

    for k in range(1, V):
        assert not torch.equal(omp.dictionary.detach()[k], dict_before[k]), f"atom {k} not revived"
        assert torch.allclose(omp.dictionary.detach()[k].norm(), torch.tensor(1.0), atol=1e-5)
    assert omp.ema_usage[0] > omp.restart_threshold  # heavily-selected atom settles above threshold


def test_revive_dead_atoms_grace_scales_with_large_threshold():
    # MultiscaleCholeskyOMPQuantizer/HybridMultiscaleQuantizer scale restart_threshold by
    # level size, so the effective threshold for a deep/large level can exceed 1.0 -- a
    # fixed grace value of 1.0 would decay straight back below a threshold like 2.0 on the
    # very next quiet step (0.99*1.0 = 0.99 < 2.0), thrashing exactly like the bug this
    # mechanism exists to avoid, just in a different threshold regime than the other test.
    torch.manual_seed(9)
    V, d = 4, 4
    omp = BatchedCholeskyOMP(num_atoms=V, dim=d, sparsity=1, restart_threshold=2.0, restart_decay=0.99)

    support = torch.zeros(32, 1, dtype=torch.long)  # atom 0 always selected, 1..3 never
    omp.revive_dead_atoms(torch.randn(32, d), support)
    revived = omp.dictionary.detach()[1:].clone()

    omp.revive_dead_atoms(torch.randn(32, d), support)

    assert torch.equal(omp.dictionary.detach()[1:], revived), \
        "revived atoms were re-randomized again on the very next quiet step"


def test_revive_dead_atoms_does_not_immediately_thrash():
    # Regression guard for the exact bug RESULT.md SS3.2 found in RVQ's analogous mechanism:
    # resetting a revived atom's usage to exactly `restart_threshold` means a single decay
    # step with no reselection drops it straight back below threshold, so it gets
    # re-randomized again every step instead of settling. Revival must grant enough grace
    # that one quiet step afterward does not immediately re-trigger it.
    torch.manual_seed(5)
    V, d = 4, 4
    omp = BatchedCholeskyOMP(num_atoms=V, dim=d, sparsity=1, restart_threshold=0.5, restart_decay=0.99)

    support = torch.zeros(32, 1, dtype=torch.long)  # atom 0 always selected, 1..3 never
    omp.revive_dead_atoms(torch.randn(32, d), support)
    revived = omp.dictionary.detach()[1:].clone()

    # One more step where the revived atoms are (still) not reselected at all.
    omp.revive_dead_atoms(torch.randn(32, d), support)

    assert torch.equal(omp.dictionary.detach()[1:], revived), \
        "revived atoms were re-randomized again on the very next quiet step"


def test_omp_autocast_bfloat16_preserves_fp32_precision():
    torch.manual_seed(10)
    omp = BatchedCholeskyOMP(num_atoms=8, dim=64, sparsity=4, eps=1e-4, coherence_thresh=0.98)
    with torch.no_grad():
        base = torch.nn.functional.normalize(torch.randn(64), dim=-1)
        for k in range(8):
            noise = torch.nn.functional.normalize(torch.randn(64), dim=-1)
            omp.dictionary[k] = torch.nn.functional.normalize(base + 0.22 * noise, dim=-1)

    u = torch.randn(16, 64)
    u_hat_fp32, sup_fp32, alpha_fp32 = omp(u)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        u_hat_amp, sup_amp, alpha_amp = omp(u)

    assert torch.equal(sup_fp32, sup_amp)
    assert torch.allclose(alpha_fp32, alpha_amp, atol=1e-4, rtol=1e-4)
    assert torch.allclose(u_hat_fp32, u_hat_amp, atol=1e-4, rtol=1e-4)


def test_omp_coherence_exhaustion_keeps_distinct_support():
    torch.manual_seed(11)
    V, d, s = 6, 16, 3
    omp = BatchedCholeskyOMP(num_atoms=V, dim=d, sparsity=s, coherence_thresh=0.98)
    with torch.no_grad():
        base = torch.nn.functional.normalize(torch.randn(d), dim=-1)
        # All atoms are within >= 0.98 cosine similarity of `base`, so k=0 masks every atom.
        for k in range(V):
            noise = torch.nn.functional.normalize(torch.randn(d), dim=-1)
            omp.dictionary[k] = torch.nn.functional.normalize(base + 0.01 * noise, dim=-1)

    u = torch.randn(4, d)
    _, support, _ = omp(u)
    for row in support:
        assert len(set(row.tolist())) == s, f"duplicate atom in support: {row.tolist()}"


def test_signed_false_default_matches_abs_selection():
    # signed=False (the default) must pick the atom with the largest-MAGNITUDE correlation
    # regardless of its sign -- here d0 is anti-aligned with u but has the largest |corr|.
    torch.manual_seed(20)
    omp = BatchedCholeskyOMP(num_atoms=3, dim=2, sparsity=1, coherence_thresh=1.0)
    with torch.no_grad():
        omp.dictionary[0] = torch.tensor([1.0, 0.0])
        omp.dictionary[1] = torch.tensor([-0.8, 0.6])
        omp.dictionary[2] = torch.tensor([0.6, 0.8])

    u = torch.tensor([[-1.0, 0.0]])
    _, support, _ = omp(u)
    assert support[0, 0].item() == 0  # |corr|=1.0, even though the sign is negative


def test_signed_true_picks_largest_signed_correlation_not_magnitude():
    # Same dictionary/input as above, but signed=True: must pick d1 (the only positively-
    # correlated atom, corr=0.8), never d0 (corr=-1.0, which signed=False picks instead).
    torch.manual_seed(20)
    omp = BatchedCholeskyOMP(num_atoms=3, dim=2, sparsity=1, coherence_thresh=1.0, signed=True)
    with torch.no_grad():
        omp.dictionary[0] = torch.tensor([1.0, 0.0])
        omp.dictionary[1] = torch.tensor([-0.8, 0.6])
        omp.dictionary[2] = torch.tensor([0.6, 0.8])

    u = torch.tensor([[-1.0, 0.0]])
    _, support, _ = omp(u)
    assert support[0, 0].item() == 1


def test_signed_true_masking_sentinel_does_not_allow_duplicate_selection():
    # Regression guard for the signed-mode masking bug: -1.0 is only a safe "always loses"
    # sentinel when corr is abs()-bounded to [0, 1]. Signed corr is unbounded below (the
    # residual is not unit-norm), so with a large enough input a legitimately very-negative
    # correlation on an unmasked atom could fall below -1.0 and lose to an already-chosen
    # atom's masked-out sentinel value -- which would select it twice. Scaling u up makes
    # this regime reachable; the fix (float("-inf") sentinel under signed=True) must still
    # produce a duplicate-free support.
    torch.manual_seed(21)
    V, d, s = 6, 8, 6  # sparsity == num_atoms: every atom must get selected exactly once
    omp = BatchedCholeskyOMP(num_atoms=V, dim=d, sparsity=s, coherence_thresh=1.0, signed=True)
    u = torch.randn(32, d) * 50.0  # large norm pushes signed correlations well past +/-1

    _, support, _ = omp(u)
    for row in support:
        assert len(set(row.tolist())) == s, f"duplicate atom in support under signed=True: {row.tolist()}"


def test_project_given_support_rejects_mismatched_leading_shape():
    import pytest

    omp = BatchedCholeskyOMP(num_atoms=8, dim=4, sparsity=2)
    u = torch.randn(2, 3, 4)
    support = torch.zeros(2, 4, 2, dtype=torch.long)
    with pytest.raises((AssertionError, ValueError)):
        omp.project_given_support(u, support)


def test_revive_dead_codes_distributed_empty_rank0_batch_does_not_fake_revival(monkeypatch):
    # Regression lock: broadcast always pulls from rank 0, so if rank 0's local batch is
    # empty this step, no atom is actually reseeded anywhere -- usage_buffer must NOT be
    # bumped to `grace`, or a still-dead atom would look freshly revived and dodge revival
    # on the next call without ever having been reseeded. `dist.broadcast` is mocked as a
    # no-op, simulating this process already holding rank 0's (unchanged) values.
    monkeypatch.setattr(cholesky_omp_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(cholesky_omp_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cholesky_omp_module.dist, "broadcast", lambda tensor, src=0: None)

    weight = torch.randn(4, 3)
    usage = torch.tensor([0.0, 5.0, 0.0, 5.0])
    dead = usage < 1.0
    empty_input = torch.empty(0, 3)

    revive_dead_codes_(dead, empty_input, weight, usage, grace=2.0)

    assert torch.equal(usage, torch.tensor([0.0, 5.0, 0.0, 5.0]))


def test_revive_dead_codes_distributed_nonempty_rank0_batch_does_revive(monkeypatch):
    # Sanity counterpart: when rank 0's batch IS non-empty, revival must still go through
    # under the distributed path (broadcast mocked as a no-op, as if already synchronized).
    monkeypatch.setattr(cholesky_omp_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(cholesky_omp_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cholesky_omp_module.dist, "broadcast", lambda tensor, src=0: None)

    torch.manual_seed(3)
    weight = torch.randn(4, 3)
    usage = torch.tensor([0.0, 5.0, 0.0, 5.0])
    dead = usage < 1.0
    real_input = torch.randn(8, 3)

    revive_dead_codes_(dead, real_input, weight, usage, grace=2.0)

    assert torch.equal(usage, torch.tensor([2.0, 5.0, 2.0, 5.0]))
