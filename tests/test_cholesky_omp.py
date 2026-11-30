import torch
from tokenization.cholesky_omp import BatchedCholeskyOMP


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
