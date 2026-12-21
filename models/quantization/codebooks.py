import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F

from tokenization.cholesky_omp import revive_dead_codes_


class _EmaCodebookLevel(nn.Module):
    """One level's EMA-updated nearest-neighbor codebook: the minimal subset of
    MultiscaleResidualVectorQuantizer's per-level mechanism (no ITAD / fine-drop / learned
    sampling / kmeans-init), factored out so HybridMultiscaleQuantizer can mix EMA levels
    with gradient-trained OMP levels (BatchedCholeskyOMP) in one multiscale schedule."""

    def __init__(self, num_atoms, dim, decay=0.99, epsilon=1e-5, restart_threshold=0.0):
        super().__init__()
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        self.restart_threshold = float(restart_threshold)
        self.embedding = nn.Embedding(num_atoms, dim)
        self.embedding.weight.data.normal_()
        self.embedding.weight.requires_grad_(False)
        self.register_buffer("ema_cluster_size", torch.ones(num_atoms))
        self.register_buffer("ema_w", self.embedding.weight.data.clone())

    def _distances(self, flat_input):
        emb_w = self.embedding.weight
        return (
            torch.sum(flat_input**2, dim=1, keepdim=True)
            + torch.sum(emb_w**2, dim=1)
            - 2 * torch.matmul(flat_input, emb_w.t())
        )

    @torch.no_grad()
    def _restart_dead_codes(self, flat_input):
        dead = self.ema_cluster_size < self.restart_threshold
        # Scale ema_w by the exact same grace factor as ema_cluster_size so
        # ema_w / ema_cluster_size preserves new_vecs' scale on subsequent steps.
        grace = max(1.0, 2.0 * self.restart_threshold)
        revive_dead_codes_(dead, flat_input, self.embedding.weight.data, self.ema_cluster_size,
                            grace, scale_buffer=self.ema_w)

    def forward(self, flat_input_BLC, training):
        B, level, C = flat_input_BLC.shape
        flat_input = flat_input_BLC.reshape(-1, C)
        indices = torch.argmin(self._distances(flat_input), dim=1).view(B, level)

        if training:
            vs = self.embedding.weight.shape[0]
            encodings = torch.zeros(B * level, vs, device=flat_input.device)
            encodings.scatter_(1, indices.view(-1, 1), 1)
            encodings_sum = encodings.sum(0)
            dw = torch.matmul(encodings.t(), flat_input.detach())
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(encodings_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(dw, op=dist.ReduceOp.SUM)
            self.ema_cluster_size.data.mul_(self.decay).add_(encodings_sum, alpha=1 - self.decay)
            n = self.ema_cluster_size.data.sum()
            smoothed = (self.ema_cluster_size.data + self.epsilon) / (n + vs * self.epsilon) * n
            self.ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)
            self.embedding.weight.data.copy_(self.ema_w.data / smoothed.unsqueeze(1))
            if self.restart_threshold > 0:
                self._restart_dead_codes(flat_input.detach())

        return self.embedding(indices), indices


class _EmaGainCodebookLevel(nn.Module):
    """EMA-updated unit-direction codebook + per-token scalar gain alpha = max(0, <u, d_j>)
    (Track B B4, RESULT3.md SSB). Uses the exact same signed-correlation atom selection and
    closed-form gain reconstruction as BatchedCholeskyOMP at sparsity=1, but the direction
    dictionary is an EMA running centroid (never gradient-trained, like _EmaCodebookLevel)
    rather than a learned unit-sphere atom -- isolates whether hybrid_signed's win comes from
    decoupling magnitude from direction (this mechanism) or from gradient-training the
    dictionary itself (BatchedCholeskyOMP).

    `forward` takes a single positional arg and reads `self.training` (the standard nn.Module
    attribute set by .train()/.eval()) rather than an explicit flag, and exposes a `dictionary`
    property aliasing the embedding weight -- both match BatchedCholeskyOMP's interface exactly
    so HybridMultiscaleQuantizer's generic non-"ema" code paths (_quantize_level's else branch,
    z_to_mixed/mixed_to_z_hat/mixed_to_ncm_input) dispatch to this unit unmodified."""

    def __init__(self, num_atoms, dim, decay=0.99, epsilon=1e-5, restart_threshold=0.0):
        super().__init__()
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        self.restart_threshold = float(restart_threshold)
        self.embedding = nn.Embedding(num_atoms, dim)
        self.embedding.weight.data.normal_()
        self.embedding.weight.requires_grad_(False)
        self.register_buffer("ema_cluster_size", torch.ones(num_atoms))
        self.register_buffer("ema_w", self.embedding.weight.data.clone())

    @property
    def dictionary(self):
        return self.embedding.weight

    @torch.no_grad()
    def _restart_dead_codes(self, flat_input):
        dead = self.ema_cluster_size < self.restart_threshold
        grace = max(1.0, 2.0 * self.restart_threshold)
        revive_dead_codes_(dead, flat_input, self.embedding.weight.data, self.ema_cluster_size,
                            grace, scale_buffer=self.ema_w)

    def forward(self, flat_input_BLC):
        B, level, C = flat_input_BLC.shape
        flat_input = flat_input_BLC.reshape(-1, C)
        d = F.normalize(self.embedding.weight, p=2, dim=-1)
        indices = torch.matmul(flat_input, d.t()).argmax(dim=1).view(B, level)

        if self.training:
            vs = self.embedding.weight.shape[0]
            encodings = torch.zeros(B * level, vs, device=flat_input.device)
            encodings.scatter_(1, indices.view(-1, 1), 1)
            encodings_sum = encodings.sum(0)
            dw = torch.matmul(encodings.t(), flat_input.detach())
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(encodings_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(dw, op=dist.ReduceOp.SUM)
            self.ema_cluster_size.data.mul_(self.decay).add_(encodings_sum, alpha=1 - self.decay)
            n = self.ema_cluster_size.data.sum()
            smoothed = (self.ema_cluster_size.data + self.epsilon) / (n + vs * self.epsilon) * n
            self.ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)
            self.embedding.weight.data.copy_(self.ema_w.data / smoothed.unsqueeze(1))
            if self.restart_threshold > 0:
                self._restart_dead_codes(flat_input.detach())
            d = F.normalize(self.embedding.weight, p=2, dim=-1)

        d_sel = d[indices]
        alpha = (flat_input_BLC * d_sel).sum(-1, keepdim=True).clamp_min(0.0)
        q_BLC = alpha * d_sel
        support = indices.unsqueeze(-1)
        return q_BLC, support, alpha
