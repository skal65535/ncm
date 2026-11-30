import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedCholeskyOMP(nn.Module):
    """
    Differentiable Batched Orthogonal Matching Pursuit (OMP) with Cholesky updates.

    Forward:
      - Greedily selects `sparsity` (s) atoms per residual vector.
      - Updates lower-triangular Cholesky factor L of (D_S^T D_S + eps * I) incrementally.
      - Computes exact orthogonal projection weights alpha_S = (L L^T)^{-1} D_S^T x.

    Backward:
      - Holds discrete support S fixed and backpropagates smoothly through the
        closed-form ridge-stabilized projection to both inputs `u` and dictionary `D`.
    """

    def __init__(
        self,
        num_atoms: int,
        dim: int,
        sparsity: int = 2,
        eps: float = 1e-4,
        coherence_thresh: float = 0.98,
    ):
        super().__init__()
        assert 1 <= sparsity <= num_atoms, "sparsity must be in [1, num_atoms]"
        self.num_atoms = num_atoms
        self.dim = dim
        self.sparsity = sparsity
        self.eps = eps
        self.coherence_thresh = coherence_thresh

        weight = torch.randn(num_atoms, dim)
        self.dictionary = nn.Parameter(F.normalize(weight, p=2, dim=-1))

    @torch.no_grad()
    def _omp_support_selection(
        self, x: torch.Tensor, D_norm: torch.Tensor
    ) -> torch.Tensor:
        N, d = x.shape
        V = D_norm.shape[0]
        s = self.sparsity
        device = x.device
        dtype = torch.float32  # Keep Cholesky updates in FP32 for stability

        x_fp32 = x.to(dtype)
        D_fp32 = D_norm.to(dtype)

        residual = x_fp32.clone()
        support = torch.empty((N, s), dtype=torch.long, device=device)
        selected_mask = torch.zeros((N, V), dtype=torch.bool, device=device)

        L = torch.zeros((N, s, s), dtype=dtype, device=device)
        D_S = torch.zeros((N, s, d), dtype=dtype, device=device)
        p0 = torch.matmul(x_fp32, D_fp32.t())  # (N, V)

        for k in range(s):
            corr = torch.matmul(residual, D_fp32.t()).abs()
            corr.masked_fill_(selected_mask, -1.0)

            idx = corr.argmax(dim=-1)  # (N,)
            support[:, k] = idx
            selected_mask.scatter_(1, idx.unsqueeze(1), True)

            new_atom = D_fp32[idx]  # (N, d)
            D_S[:, k, :] = new_atom

            if k == 0:
                diag0 = (new_atom * new_atom).sum(dim=-1) + self.eps
                L[:, 0, 0] = torch.sqrt(diag0)
            else:
                g = torch.bmm(D_S[:, :k, :], new_atom.unsqueeze(-1)).squeeze(-1)
                w = torch.linalg.solve_triangular(
                    L[:, :k, :k], g.unsqueeze(-1), upper=False
                ).squeeze(-1)

                diag_sq = (
                    (new_atom * new_atom).sum(dim=-1)
                    + self.eps
                    - (w * w).sum(dim=-1)
                ).clamp(min=1e-6)

                L[:, k, :k] = w
                L[:, k, k] = torch.sqrt(diag_sq)

            p0_S = p0.gather(1, support[:, : k + 1]).unsqueeze(-1)
            alpha = torch.cholesky_solve(p0_S, L[:, : k + 1, : k + 1], upper=False)

            approx = torch.bmm(alpha.transpose(1, 2), D_S[:, : k + 1, :]).squeeze(1)
            residual = x_fp32 - approx

            if self.coherence_thresh < 1.0 and k + 1 < s:
                atom_sim = torch.matmul(new_atom, D_fp32.t()).abs()
                selected_mask |= atom_sim >= self.coherence_thresh

        return support

    def project_given_support(self, u: torch.Tensor, support: torch.Tensor):
        """Differentiable closed-form projection onto an already-chosen support (e.g. from
        a trained predictor rather than this module's own greedy selection): Gram matrix,
        Cholesky factor, ridge-stabilized solve, reconstruction. `u` is (..., dim), `support`
        is (..., s) atom indices; both leading shapes must match. Returns (u_hat, alpha)."""
        orig_shape = u.shape
        orig_dtype = u.dtype
        d = orig_shape[-1]
        s = support.shape[-1]
        x = u.reshape(-1, d).to(torch.float32)
        support_flat = support.reshape(-1, s)

        D_norm = F.normalize(self.dictionary.to(torch.float32), p=2, dim=-1)
        D_S = D_norm[support_flat]  # (N, s, d)
        G = torch.bmm(D_S, D_S.transpose(1, 2))
        eye = torch.eye(s, device=x.device, dtype=torch.float32).unsqueeze(0)
        L = torch.linalg.cholesky(G + self.eps * eye)

        b = torch.bmm(D_S, x.unsqueeze(-1))
        alpha = torch.cholesky_solve(b, L, upper=False).squeeze(-1)  # (N, s)
        u_hat = torch.bmm(alpha.unsqueeze(1), D_S).squeeze(1)  # (N, d)

        return (
            u_hat.to(orig_dtype).reshape(*orig_shape),
            alpha.to(orig_dtype).reshape(*orig_shape[:-1], s),
        )

    def forward(self, u: torch.Tensor):
        orig_shape = u.shape
        d = orig_shape[-1]
        x = u.reshape(-1, d).to(torch.float32)

        D_norm = F.normalize(self.dictionary.to(torch.float32), p=2, dim=-1)
        support = self._omp_support_selection(x, D_norm)  # (N, s)
        support = support.reshape(*orig_shape[:-1], self.sparsity)

        u_hat, alpha = self.project_given_support(u, support)

        return (u_hat, support, alpha)
