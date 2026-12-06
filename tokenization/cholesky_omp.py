import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def revive_dead_codes_(dead, flat_input, weight_data, usage_buffer, grace, scale_buffer=None, normalize=False):
    """In-place dead-code/dead-atom revival shared by every EMA- and OMP-style codebook in
    this project: reseeds `weight_data[dead]` (and, if given, `scale_buffer[dead]`) from
    random real vectors drawn from `flat_input`, keeps every DDP rank in sync by
    broadcasting from rank 0, and only then marks `usage_buffer[dead] = grace`. That marking
    is gated on whether revival actually happened: broadcast always pulls from rank 0, so if
    rank 0's local batch is empty this step, no atom is reseeded anywhere even on a rank
    whose own batch is non-empty (its locally-computed `new_vecs` gets clobbered by the
    broadcast). Marking `dead` atoms as freshly revived in that case would let them dodge
    revival again on the next call without ever having been reseeded.
    """
    n_dead = int(dead.sum().item())
    if n_dead == 0:
        return
    has_input = flat_input.shape[0] > 0
    if has_input:
        if n_dead <= flat_input.shape[0]:
            src = torch.randperm(flat_input.shape[0], device=flat_input.device)[:n_dead]
        else:
            src = torch.randint(0, flat_input.shape[0], (n_dead,), device=flat_input.device)
        new_vecs = flat_input[src]
        if normalize:
            new_vecs = F.normalize(new_vecs, p=2, dim=-1)
        new_vecs = new_vecs.to(weight_data.dtype)
        weight_data[dead] = new_vecs
        if scale_buffer is not None:
            scale_buffer[dead] = new_vecs * grace
    distributed = dist.is_available() and dist.is_initialized()
    if distributed:
        revived_flag = torch.tensor([1.0 if has_input else 0.0], device=flat_input.device)
        dist.broadcast(revived_flag, src=0)
        dist.broadcast(weight_data, src=0)
        if scale_buffer is not None:
            dist.broadcast(scale_buffer, src=0)
        revived = bool(revived_flag.item())
    else:
        revived = has_input
    if revived:
        usage_buffer[dead] = grace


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
        restart_threshold: float = 0.0,
        restart_decay: float = 0.99,
        signed: bool = False,
        pursuit: str = "cholesky_omp",
    ):
        super().__init__()
        assert 1 <= sparsity <= num_atoms, "sparsity must be in [1, num_atoms]"
        if pursuit not in ("cholesky_omp", "nn_mp"):
            raise ValueError(f"pursuit must be 'cholesky_omp' or 'nn_mp', got {pursuit!r}")
        self.num_atoms = num_atoms
        self.dim = dim
        self.sparsity = sparsity
        self.eps = eps
        self.coherence_thresh = coherence_thresh
        self.restart_threshold = float(restart_threshold)
        self.restart_decay = float(restart_decay)
        self.pursuit = pursuit
        # Selection uses signed <u, d_j> instead of |<u, d_j>| when True. The default abs()
        # rule lets two near-opposite atoms collide at the same selection score, which can
        # cancel their gradient during training (near-random dictionary geometry, confirmed
        # empirically in a scratchpad ablation -- RESULT2.md SS10) and makes selection
        # fragile under small input perturbations (SS9); dropping it closes most of that gap
        # without needing any other change (SS12's control_b0a, SS14/SS15 narrowed this down
        # to just this one flag, no margin loss or other change required). Default False
        # preserves every existing checkpoint's and caller's behavior exactly.
        self.signed = bool(signed) or (pursuit == "nn_mp")

        weight = torch.randn(num_atoms, dim)
        self.dictionary = nn.Parameter(F.normalize(weight, p=2, dim=-1))
        # persistent=False: purely a runtime bookkeeping signal for revive_dead_atoms, not
        # trained state (unlike RVQ's analogous ema_cluster_size/ema_w, which the embedding
        # weight is directly derived from) -- must not be required in old checkpoints'
        # state_dict, which predate this buffer and would otherwise fail strict loading.
        self.register_buffer("ema_usage", torch.zeros(num_atoms), persistent=False)

    @torch.no_grad()
    def _omp_support_selection(
        self, x: torch.Tensor, D_norm: torch.Tensor
    ) -> torch.Tensor:
        N, d = x.shape
        V = D_norm.shape[0]
        s = self.sparsity
        device = x.device
        dtype = torch.float32  # Keep Cholesky updates in FP32 for stability

        with torch.autocast(device_type=device.type, enabled=False):
            x_fp32 = x.to(dtype)
            D_fp32 = D_norm.to(dtype)

            residual = x_fp32.clone()
            support = torch.empty((N, s), dtype=torch.long, device=device)
            chosen_mask = torch.zeros((N, V), dtype=torch.bool, device=device)
            selected_mask = torch.zeros((N, V), dtype=torch.bool, device=device)

            L = torch.zeros((N, s, s), dtype=dtype, device=device)
            D_S = torch.zeros((N, s, d), dtype=dtype, device=device)
            p0 = torch.matmul(x_fp32, D_fp32.t())  # (N, V)

            for k in range(s):
                corr = torch.matmul(residual, D_fp32.t())
                if not self.signed:
                    corr = corr.abs()
                # If coherence masking exhausts every atom for a row, fall back to
                # unchosen atoms so support never silently duplicates atom 0.
                exhausted = selected_mask.all(dim=-1, keepdim=True)
                effective_mask = torch.where(exhausted, chosen_mask, selected_mask)
                # -1.0 is a safe sentinel only because abs() bounds corr >= 0; signed corr
                # is unbounded below (residual isn't unit-norm), so a masked-out atom could
                # otherwise beat a legitimately very-negative unmasked one under argmax.
                corr.masked_fill_(effective_mask, float("-inf") if self.signed else -1.0)

                idx = corr.argmax(dim=-1)  # (N,)
                support[:, k] = idx
                chosen_mask.scatter_(1, idx.unsqueeze(1), True)
                selected_mask.scatter_(1, idx.unsqueeze(1), True)

                if k + 1 < s:
                    new_atom = D_fp32[idx]  # (N, d)
                    if self.pursuit == "nn_mp":
                        a_k = corr.gather(1, idx.unsqueeze(1)).clamp(min=0.0)
                        residual = residual - a_k * new_atom
                    else:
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
                            ).clamp(min=1e-12)

                            L[:, k, :k] = w
                            L[:, k, k] = torch.sqrt(diag_sq)

                        p0_S = p0.gather(1, support[:, : k + 1]).unsqueeze(-1)
                        alpha = torch.cholesky_solve(p0_S, L[:, : k + 1, : k + 1], upper=False)

                        approx = torch.bmm(alpha.transpose(1, 2), D_S[:, : k + 1, :]).squeeze(1)
                        residual = x_fp32 - approx

                    if self.coherence_thresh < 1.0:
                        atom_sim = torch.matmul(new_atom, D_fp32.t()).abs()
                        selected_mask |= atom_sim >= self.coherence_thresh

        return support

    def project_given_support(
        self, u: torch.Tensor, support: torch.Tensor, _D_norm: torch.Tensor | None = None
    ):
        """Differentiable closed-form projection onto an already-chosen support (e.g. from
        a trained predictor rather than this module's own greedy selection): Gram matrix,
        Cholesky factor, ridge-stabilized solve, reconstruction. `u` is (..., dim), `support`
        is (..., s) atom indices; both leading shapes must match. Returns (u_hat, alpha)."""
        assert u.shape[:-1] == support.shape[:-1], (
            f"Leading shapes must match: u.shape[:-1]={u.shape[:-1]} vs support.shape[:-1]={support.shape[:-1]}"
        )
        orig_shape = u.shape
        orig_dtype = u.dtype
        d = orig_shape[-1]
        s = support.shape[-1]

        with torch.autocast(device_type=u.device.type, enabled=False):
            x = u.reshape(-1, d).to(torch.float32)
            support_flat = support.reshape(-1, s)

            D_norm = (
                _D_norm
                if _D_norm is not None
                else F.normalize(self.dictionary.to(torch.float32), p=2, dim=-1)
            )
            D_S = D_norm[support_flat]  # (N, s, d)
            if self.pursuit == "nn_mp":
                res = x
                alphas = []
                u_hat = torch.zeros_like(x)
                for k in range(s):
                    d_k = D_S[:, k, :]  # (N, d)
                    a_k = (res * d_k).sum(dim=-1).clamp(min=0.0)
                    alphas.append(a_k)
                    step = a_k.unsqueeze(-1) * d_k
                    u_hat = u_hat + step
                    res = res - step
                alpha = torch.stack(alphas, dim=-1)  # (N, s)
            else:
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

    @torch.no_grad()
    def revive_dead_atoms(self, flat_input: torch.Tensor, support: torch.Tensor):
        """OMP's winner-take-all argmax selection means gradient only ever reaches the
        atoms picked this step, so an atom that rarely wins never leaves its random
        initialization (confirmed empirically: a gradient-trained dictionary's atoms are
        statistically indistinguishable from a fresh random one of the same shape). This
        tracks an EMA of per-atom selection count and reseeds atoms that fall below
        `restart_threshold` from real residuals in the current batch -- mirroring
        `MultiscaleResidualVectorQuantizer._restart_dead_codes`, but setting the revived
        atom's usage to a fixed grace value (not `restart_threshold` itself) so it survives
        several decay steps even if not immediately reselected; RVQ's version resets to
        exactly the threshold, which decays straight back below it next step and thrashes
        (`RESULT.md` SS3.2) instead of converging. `flat_input` is this level's (N, dim)
        residual batch (same input `forward` was just called on); `support` is this call's
        (N, s) selected atom indices."""
        if self.restart_threshold <= 0:
            return
        counts = torch.bincount(support.reshape(-1), minlength=self.num_atoms).to(self.ema_usage.dtype)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        self.ema_usage.mul_(self.restart_decay).add_(counts, alpha=1 - self.restart_decay)

        dead = self.ema_usage < self.restart_threshold
        # Grace value must scale with restart_threshold itself, not a fixed constant: a
        # caller that scales restart_threshold by level size (MultiscaleCholeskyOMPQuantizer,
        # HybridMultiscaleQuantizer) can push the effective threshold for deep/large levels
        # well above a hardcoded 1.0, in which case the old fixed grace decayed straight back
        # below threshold on the very next quiet step -- reintroducing the exact thrash bug
        # this mechanism exists to avoid, just at a different threshold regime. Factor of 2
        # keeps the revived atom above threshold for ~70 steps at the default decay=0.99
        # (solve threshold = 2*threshold*decay**k for k); `max(..., 1.0)` keeps the original
        # "count as one fresh real selection" floor when restart_threshold is itself tiny.
        grace = max(1.0, 2.0 * self.restart_threshold)
        revive_dead_codes_(dead, flat_input.detach(), self.dictionary.data, self.ema_usage, grace, normalize=True)

    def forward(self, u: torch.Tensor):
        orig_shape = u.shape
        d = orig_shape[-1]
        with torch.autocast(device_type=u.device.type, enabled=False):
            x = u.reshape(-1, d).to(torch.float32)
            D_norm = F.normalize(self.dictionary.to(torch.float32), p=2, dim=-1)
        support = self._omp_support_selection(x, D_norm)  # (N, s)
        support = support.reshape(*orig_shape[:-1], self.sparsity)

        u_hat, alpha = self.project_given_support(u, support, _D_norm=D_norm)

        return (u_hat, support, alpha)
