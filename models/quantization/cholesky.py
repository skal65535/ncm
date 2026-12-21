import torch
import torch.nn as nn
from torch.nn import functional as F

from models.quantization.base import (
    VectorQuantizerBaseClass,
    _build_quant_resi,
)
from tokenization.cholesky_omp import BatchedCholeskyOMP


class MultiscaleCholeskyOMPQuantizer(VectorQuantizerBaseClass):
    """
    Stage-1 multiscale residual quantizer using s-sparse Cholesky-OMP (plan.md Track B)
    in place of 1-nearest-neighbor VQ. Per-level dictionaries are nn.Parameters trained
    by gradient descent through the closed-form projection (no EMA). encode/decode return
    (support, alpha) pairs rather than one token id per position, so this is not yet wired
    to Stage 2 (plan.md Track C); idx_to_ncm_input / get_next_autoregressive_input are not
    implemented here.

    `signed=True` passes through to BatchedCholeskyOMP's signed-correlation selection
    (default abs()-correlation otherwise) -- a scratchpad ablation found abs()-correlation's
    sign collision, not gradient training or the unit-sphere dictionary itself, is the main
    cause of this quantizer's free-running generation fragility at s=1 (RESULT2.md SS10-15).
    """

    def __init__(
        self,
        vqvae_vocab_size,
        embed_dim,
        levels,
        sparsity=2,
        commitment_cost=0.25,
        omp_eps=1e-4,
        coherence_thresh=0.98,
        quant_resi=None,
        restart_threshold=0.0,
        restart_decay=0.99,
        signed=False,
        pursuit="cholesky_omp",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.commitment_cost = commitment_cost
        self.sparsity = int(sparsity)
        self.restart_threshold = float(restart_threshold)

        self.levels = self._resolve_levels(levels)

        assert len(vqvae_vocab_size) == len(self.levels), \
            f"vqvae_vocab_size length {len(vqvae_vocab_size)} must match number of levels {len(self.levels)}"
        self.vqvae_vocab_sizes = list(vqvae_vocab_size)

        # restart_threshold is a per-position rate: a level with more positions selects
        # proportionally more atoms per step, so its raw per-step EMA usage count
        # (BatchedCholeskyOMP.ema_usage, unnormalized like RVQ's own ema_cluster_size) sits
        # on a different scale too -- scale the threshold by level size so "dead" means the
        # same thing (relative to that level's own fair-share selection rate) everywhere.
        self.quantizers = nn.ModuleList([
            BatchedCholeskyOMP(num_atoms=vs, dim=embed_dim, sparsity=self.sparsity,
                               eps=omp_eps, coherence_thresh=coherence_thresh,
                               restart_threshold=restart_threshold * level, restart_decay=restart_decay,
                               signed=signed, pursuit=pursuit)
            for vs, level in zip(self.vqvae_vocab_sizes, self.levels)
        ])
        for i, vs in enumerate(self.vqvae_vocab_sizes):
            self.register_buffer(f'codebook_hit_{i}', torch.zeros(vs, dtype=torch.long))

        self.quant_resi = _build_quant_resi(embed_dim, len(self.levels), quant_resi)
        self.quant_resi_enabled = self.quant_resi is not None
        self._qr_num_levels = len(self.levels)

    def forward(self, z):
        z = z.float()
        B, L, C = z.shape
        num_levels = len(self.levels)

        z_rest = z
        z_hat = torch.zeros_like(z)
        vq_loss = 0

        for i, level in enumerate(self.levels):
            omp_i = self.quantizers[i]
            if i != num_levels - 1:
                flat_input_BLC = self._downsample(z_rest, level)
            else:
                flat_input_BLC = z_rest

            u_hat_BLC, support, _ = omp_i(flat_input_BLC)

            with torch.no_grad():
                getattr(self, f'codebook_hit_{i}')[support.reshape(-1)] = 1
                if self.training and self.restart_threshold > 0:
                    omp_i.revive_dead_atoms(flat_input_BLC.reshape(-1, self.embed_dim), support)

            if i != num_levels - 1:
                quantized = self._upsample(u_hat_BLC, L)
            else:
                quantized = u_hat_BLC
            quantized = self._apply_quant_resi(quantized, i)

            z_hat = z_hat + quantized
            z_rest = z_rest - quantized

            vq_loss = vq_loss + self.commitment_cost * F.mse_loss(z_hat.detach(), z)
            vq_loss = vq_loss + F.mse_loss(z_hat, z.detach())

        vq_loss = vq_loss / num_levels

        per_level_codebook_utilization, global_codebook_utilization = self._codebook_utilization()

        return (
            z_hat,
            vq_loss,
            per_level_codebook_utilization,
            global_codebook_utilization,
            0.1
        )

    @torch.no_grad()
    def z_to_support_alpha(self, z):
        z = z.float()
        B, L, C = z.shape
        num_levels = len(self.levels)

        z_rest = z.clone()
        supports, alphas = [], []

        for i, level in enumerate(self.levels):
            omp_i = self.quantizers[i]
            flat_input_BLC = self._downsample(z_rest, level) if i != num_levels - 1 else z_rest
            u_hat_BLC, support, alpha = omp_i(flat_input_BLC)
            quantized = self._upsample(u_hat_BLC, L) if i != num_levels - 1 else u_hat_BLC
            quantized = self._apply_quant_resi(quantized, i)
            z_rest = z_rest - quantized
            supports.append(support)
            alphas.append(alpha)

        return torch.cat(supports, dim=1), torch.cat(alphas, dim=1)

    @torch.no_grad()
    def support_alpha_to_z_hat(self, support, alpha):
        B = support.shape[0]
        L = self.levels[-1]
        num_levels = len(self.levels)
        z_hat = torch.zeros(B, L, self.embed_dim, device=support.device)

        pos = 0
        for i, level in enumerate(self.levels):
            s_i = support[:, pos:pos + level]
            a_i = alpha[:, pos:pos + level]
            D = F.normalize(self.quantizers[i].dictionary, p=2, dim=-1)
            D_S = D[s_i]
            u_hat = (a_i.unsqueeze(-1) * D_S).sum(dim=2)
            quantized = self._upsample(u_hat, L) if i != num_levels - 1 else u_hat
            quantized = self._apply_quant_resi(quantized, i)
            z_hat = z_hat + quantized
            pos += level

        return z_hat

    @torch.no_grad()
    def support_alpha_to_ncm_input(self, support, alpha):
        """Teacher-forced Stage 2 generator input (plan.md Track C): mirrors
        MultiscaleResidualVectorQuantizer.idx_to_ncm_input, but each level's
        reconstruction comes from the dictionary projection on (support, alpha)
        instead of a single embedding lookup."""
        B = support.shape[0]
        L = self.levels[-1]
        num_levels = len(self.levels)
        next_concepts = []
        z_hat = torch.zeros(B, L, self.embed_dim, device=support.device)

        pos = 0
        for level_idx in range(num_levels - 1):
            level = self.levels[level_idx]
            s_i = support[:, pos:pos + level]
            a_i = alpha[:, pos:pos + level]
            D = F.normalize(self.quantizers[level_idx].dictionary, p=2, dim=-1)
            D_S = D[s_i]
            u_hat = (a_i.unsqueeze(-1) * D_S).sum(dim=2)
            quantized = self._upsample(u_hat, L)
            quantized = self._apply_quant_resi(quantized, level_idx)
            z_hat = z_hat + quantized
            next_concepts.append(self._downsample(z_hat, self.levels[level_idx + 1]))
            pos += level

        if not next_concepts:
            return z_hat.new_empty((B, 0, self.embed_dim))
        return torch.cat(next_concepts, dim=1)
