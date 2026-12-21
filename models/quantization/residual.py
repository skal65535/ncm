import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F

from models.quantization.alignment import (
    HouseholderAligner,
)
from models.quantization.base import (
    VectorQuantizerBaseClass,
    _build_quant_resi,
    _cfg_get,
    _make_cascaded_down_l1,
    _make_cascaded_up_l1,
    _make_learned_down_l1,
    _make_learned_up_l1,
    _make_zeroinit_residual_conv,
)
from models.quantization.resampling import (
    _area_downsample_bcl,
)
from tokenization.cholesky_omp import revive_dead_codes_


class MultiscaleResidualVectorQuantizer(VectorQuantizerBaseClass):
    def __init__(
        self,
        vqvae_vocab_size,
        embed_dim,
        levels,
        commitment_cost=0.25,
        decay=0.99,
        epsilon=1e-5,
        quant_resi=None,
        learned_l1_sampling=False,
        learned_all_sampling=False,
        learned_l1_cascade=False,
        learned_l1_cascade_base=4,
        learned_l1_cascade_norm=False,
        learned_l1_cascade_norm_final=False,
        restart_threshold=0.0,
        ema_scale_by_world_size=False,
        kmeans_init=False,
        kmeans_iters=10,
        pre_quant_norm_type='group',
        spherical=False,
        grad_trained_levels=None,
        aux=None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.commitment_cost = commitment_cost
        self.epsilon = epsilon
        self.ema_scale_by_world_size = bool(ema_scale_by_world_size)
        # Track B B1 (RESULT3.md SSB): unit-sphere cosine atom selection + a single
        # usage-weighted level-wide magnitude, instead of Euclidean 1-NN + per-atom EMA
        # magnitude -- isolates ingredient #2 (cosine geometry) alone, with no per-token
        # gain and no gradient training, so it stays cleanly separated from B2 and B4.
        # `spherical` may be a plain bool (B1: every level, unchanged behavior) or a list of
        # level indices (B5: combine with `grad_trained_levels` on the same subset of levels).
        if isinstance(spherical, bool):
            self.spherical = spherical
            self.spherical_levels = None
        else:
            self.spherical = False
            self.spherical_levels = {int(i) for i in spherical}
        # Track B B2 (RESULT3.md SSB): per-level opt-in to a gradient-trained (not
        # EMA-updated) codebook, keeping Euclidean 1-NN selection and no per-token gain --
        # isolates ingredient #1 (gradient training) alone. The commitment/codebook loss
        # terms forward() already computes for every level (originally inert for EMA
        # levels, since their weights have requires_grad=False) become the real training
        # signal for whichever levels are listed here.
        self.grad_trained_levels = {int(i) for i in (grad_trained_levels or [])}
        if isinstance(decay, (list, tuple)):
            self.base_decay = float(decay[0])
            self.base_decay_per_level = [float(x) for x in decay]
        else:
            self.base_decay = float(decay)
            self.base_decay_per_level = None
        # Fine-level dropout: hand the decoder a z_hat truncated at a random level >= min_keep. Train-only.
        _fd = _cfg_get(aux, 'fine_drop', None)
        self.fine_drop_prob = float(_cfg_get(_fd, 'prob', 0.0))
        self.fine_drop_min_keep = int(_cfg_get(_fd, 'min_keep', 2))
        _ps = _cfg_get(_fd, 'prob_start', None)
        self.fine_drop_prob_start = float(_ps) if _ps is not None else None
        self.fine_drop_anneal_steps = int(_cfg_get(_fd, 'anneal_steps', 0) or 0)
        self.register_buffer('_fd_step', torch.zeros((), dtype=torch.long), persistent=False)
        self.learned_all_sampling = bool(learned_all_sampling)
        self.learned_l1_sampling = bool(learned_l1_sampling) or self.learned_all_sampling
        self.learned_l1_cascade = bool(learned_l1_cascade)
        self.learned_l1_cascade_base = int(learned_l1_cascade_base)
        self.learned_l1_cascade_norm = bool(learned_l1_cascade_norm)
        self.learned_l1_cascade_norm_final = bool(learned_l1_cascade_norm_final)
        # Track B B3 (RESULT3.md SSB): restart_threshold may be a per-level list (root-sparing
        # revival, e.g. 0.0 on L0-L1 + >0 on L2-L8) instead of one global scalar. Checked by
        # duck-typed length (matching _build_quant_resi's raw_ratio handling above) since an
        # OmegaConf-sourced list arrives as a ListConfig, not a plain list/tuple.
        _is_seq = hasattr(restart_threshold, '__len__') and not isinstance(restart_threshold, str)
        if _is_seq:
            self.restart_threshold = float(restart_threshold[0])
            self.restart_threshold_per_level = [float(x) for x in restart_threshold]
        else:
            self.restart_threshold = float(restart_threshold)
            self.restart_threshold_per_level = None
        self.kmeans_init = bool(kmeans_init)
        self.kmeans_iters = int(kmeans_iters)
        # ITAD-style conditioning-dependent orthogonal residual alignment (plan.md Track A).
        _itad = _cfg_get(aux, 'itad', None)
        self.itad_enabled = bool(_cfg_get(_itad, 'enabled', False))
        self._itad_num_reflections = int(_cfg_get(_itad, 'num_reflections', 1))
        self._itad_hidden_mult = int(_cfg_get(_itad, 'hidden_mult', 2))
        assert not (self.kmeans_init and self.itad_enabled), \
            "kmeans_init + itad_enabled together is not supported: kmeans samples are collected " \
            "in unrotated space and would seed codebooks in the wrong frame"
        self._km_buf = [[] for _ in range(len(vqvae_vocab_size))] if self.kmeans_init else None
        if self.kmeans_init:
            self.register_buffer('_km_done',
                                 torch.zeros(len(vqvae_vocab_size), dtype=torch.bool),
                                 persistent=False)

        self.levels = self._resolve_levels(levels)

        assert len(vqvae_vocab_size) == len(self.levels), \
            f"vqvae_vocab_size length {len(vqvae_vocab_size)} must match number of levels {len(self.levels)}"
        self.vqvae_vocab_sizes = list(vqvae_vocab_size)
        assert all(0 <= i < len(self.levels) for i in self.grad_trained_levels), \
            f"grad_trained_levels {sorted(self.grad_trained_levels)} out of range for {len(self.levels)} levels"
        if self.spherical_levels is not None:
            assert all(0 <= i < len(self.levels) for i in self.spherical_levels), \
                f"spherical level list {sorted(self.spherical_levels)} out of range for {len(self.levels)} levels"

        self.embeddings = nn.ModuleList([
            nn.Embedding(vs, embed_dim) for vs in self.vqvae_vocab_sizes
        ])
        # Codebooks are updated by EMA, not gradients -- except levels listed in
        # grad_trained_levels (Track B B2), which keep requires_grad=True and are left for
        # the optimizer to update from the vq_loss codebook term instead.
        for i, emb in enumerate(self.embeddings):
            emb.weight.data.normal_()
            emb.weight.requires_grad_(i in self.grad_trained_levels)
        for i, vs in enumerate(self.vqvae_vocab_sizes):
            # Counts start at 1.0 to match ema_w = codebook (as kmeans_init_level does); zeros make the first
            # EMA update divide unused codes by ~epsilon and blow them up.
            self.register_buffer(f'ema_cluster_size_{i}', torch.ones(vs))
            self.register_buffer(f'ema_w_{i}', self.embeddings[i].weight.data.clone())
            self.register_buffer(f'codebook_hit_{i}', torch.zeros(vs, dtype=torch.long))

        if self.itad_enabled:
            self.aligners = nn.ModuleList([
                HouseholderAligner(embed_dim, num_reflections=self._itad_num_reflections,
                                    hidden_mult=self._itad_hidden_mult)
                for _ in range(len(self.levels))
            ])
        else:
            self.aligners = None

        self.quant_resi = _build_quant_resi(embed_dim, len(self.levels), quant_resi)
        self.quant_resi_enabled = self.quant_resi is not None
        self._qr_num_levels = len(self.levels)

        # Learned down/upsampler at level 0 only, replacing F.interpolate; init matches area-pool / nearest-repeat.
        if self.learned_l1_sampling:
            L = self.levels[-1]
            ell_1 = self.levels[0]
            stride = L // ell_1
            assert L % ell_1 == 0 and stride * ell_1 == L, \
                f"learned_l1_sampling requires L={L} divisible by ell_1={ell_1}"
            if self.learned_l1_cascade:
                b = self.learned_l1_cascade_base
                nrm = self.learned_l1_cascade_norm
                self.learned_down_l1 = _make_cascaded_down_l1(embed_dim, stride, base=b, inter_norm=nrm,
                                                              final_norm=self.learned_l1_cascade_norm_final)
                self.learned_up_l1 = _make_cascaded_up_l1(embed_dim, stride, base=b, inter_norm=nrm)
            else:
                self.learned_down_l1 = _make_learned_down_l1(embed_dim, stride=stride)
                self.learned_up_l1 = _make_learned_up_l1(embed_dim, stride=stride)
        else:
            self.learned_down_l1 = None
            self.learned_up_l1 = None

        if self.learned_all_sampling:
            num_levels = len(self.levels)
            self.learned_down_refine = nn.ModuleList([
                _make_zeroinit_residual_conv(embed_dim, kernel_size=3) if 1 <= i <= num_levels - 2 else nn.Identity()
                for i in range(num_levels - 1)
            ])
            self.learned_up_refine = nn.ModuleList([
                _make_zeroinit_residual_conv(embed_dim, kernel_size=3) if 1 <= i <= num_levels - 2 else nn.Identity()
                for i in range(num_levels - 1)
            ])
        else:
            self.learned_down_refine = None
            self.learned_up_refine = None

    @torch.no_grad()
    def kmeans_init_level(self, level_idx, samples, n_iters=20):
        D = samples.shape[1]
        V = self.vqvae_vocab_sizes[level_idx]
        device = samples.device
        if samples.shape[0] >= V:
            perm = torch.randperm(samples.shape[0], device=device)[:V]
            centers = samples[perm].clone().contiguous().float()
        else:
            idx = torch.randint(0, samples.shape[0], (V,), device=device)
            centers = samples[idx].clone().contiguous().float()
        N = samples.shape[0]
        chunk = max(1, min(N, 8192))
        for it in range(n_iters):
            assigns = torch.empty(N, dtype=torch.long, device=device)
            for i in range(0, N, chunk):
                xs = samples[i:i+chunk].float()
                d2 = (xs**2).sum(1, keepdim=True) + (centers**2).sum(1) - 2 * (xs @ centers.T)
                assigns[i:i+chunk] = d2.argmin(dim=1)
            new_centers = torch.zeros_like(centers)
            counts = torch.zeros(V, device=device)
            new_centers.index_add_(0, assigns, samples.float())
            counts.index_add_(0, assigns, torch.ones_like(assigns, dtype=torch.float32))
            mask = counts > 0
            new_centers[mask] /= counts[mask].unsqueeze(1)
            empty = (~mask).nonzero(as_tuple=False).flatten()
            if empty.numel() > 0:
                rand_idx = torch.randint(0, N, (empty.numel(),), device=device)
                new_centers[empty] = samples[rand_idx].float()
            centers = new_centers
        self.embeddings[level_idx].weight.data.copy_(centers.to(self.embeddings[level_idx].weight.dtype))
        ema_cs = getattr(self, f'ema_cluster_size_{level_idx}')
        ema_w  = getattr(self, f'ema_w_{level_idx}')
        ema_cs.fill_(1.0)
        ema_w.copy_(centers)

    def _align_cond(self, z_hat, level_idx, level):
        if not self.itad_enabled:
            return None
        if level == self.levels[-1]:
            return z_hat
        return self._downsample(z_hat, level)

    def _itad_forward(self, x_BLC, cond_BLC, level_idx):
        if not self.itad_enabled:
            return x_BLC
        return self.aligners[level_idx](x_BLC, cond_BLC)

    def _itad_inverse(self, x_BLC, cond_BLC, level_idx):
        if not self.itad_enabled:
            return x_BLC
        return self.aligners[level_idx].inverse(x_BLC, cond_BLC)

    def _is_spherical_level(self, i):
        if i is not None and self.spherical_levels is not None:
            return i in self.spherical_levels
        return self.spherical

    def _distances(self, flat_input, emb_w, level_idx=None):
        if self._is_spherical_level(level_idx):
            # Signed correlation against the unit-norm direction (matches BatchedCholeskyOMP's
            # signed=True selection rule) negated so argmin (every call site) still wins.
            corr = torch.matmul(flat_input, F.normalize(emb_w, p=2, dim=-1).t())
            return -corr
        return (
            torch.sum(flat_input**2, dim=1, keepdim=True)
            + torch.sum(emb_w**2, dim=1)
            - 2 * torch.matmul(flat_input, emb_w.t())
        )

    def _update_embedding_from_ema(self, i, emb_i, ema_w, smoothed):
        """Writes this step's EMA-updated centroid into the live embedding weight that
        selection/reconstruction read. Pure extraction point for B1's spherical variant
        (overridden below) -- unchanged default behavior for every other caller."""
        if self._is_spherical_level(i):
            raw = ema_w.data / smoothed.unsqueeze(1)  # per-atom EMA centroid, same as default
            weights = smoothed / smoothed.sum().clamp_min(1e-8)
            level_scale = (raw.norm(dim=-1) * weights).sum()  # single usage-weighted scalar
            direction = F.normalize(raw, p=2, dim=-1)
            emb_i.weight.data.copy_(direction * level_scale)
        else:
            emb_i.weight.data.copy_(ema_w.data / smoothed.unsqueeze(1))

    def _down_for_quant(self, z_BLC, level_idx, target_len):
        z_BCL = z_BLC.transpose(-1, -2)
        if level_idx == 0 and self.learned_l1_sampling:
            return self.learned_down_l1(z_BCL).transpose(-1, -2).contiguous()
        zd_BCL = _area_downsample_bcl(z_BCL, target_len)
        if self.learned_all_sampling and 1 <= level_idx <= len(self.levels) - 2:
            zd_BCL = zd_BCL + self.learned_down_refine[level_idx](zd_BCL)
        return zd_BCL.transpose(-1, -2).contiguous()

    def _up_to_full(self, q_BLC, level_idx, target_len):
        q_BCL = q_BLC.transpose(-1, -2)
        if level_idx == 0 and self.learned_l1_sampling:
            return self.learned_up_l1(q_BCL).transpose(-1, -2).contiguous()
        qu_BCL = F.interpolate(q_BCL, size=(target_len,), mode="linear")
        if self.learned_all_sampling and 1 <= level_idx <= len(self.levels) - 2:
            qu_BCL = qu_BCL + self.learned_up_refine[level_idx](qu_BCL)
        return qu_BCL.transpose(-1, -2).contiguous()

    def _get_ema_decay(self):
        return self._scale_decay(self.base_decay)

    def _scale_decay(self, d):
        if not getattr(self, "ema_scale_by_world_size", False):
            return d
        world_size = (
            dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        )
        return 1.0 - (1.0 - d) / world_size

    def _get_ema_decay_level(self, i):
        if getattr(self, "base_decay_per_level", None) is None:
            return self._get_ema_decay()
        return self._scale_decay(self.base_decay_per_level[min(i, len(self.base_decay_per_level) - 1)])

    def _get_restart_threshold_level(self, i):
        if self.restart_threshold_per_level is None:
            return self.restart_threshold
        return self.restart_threshold_per_level[min(i, len(self.restart_threshold_per_level) - 1)]

    def _current_fine_drop_prob(self):
        if self.fine_drop_prob_start is None or self.fine_drop_anneal_steps <= 0:
            return self.fine_drop_prob
        t = float(self._fd_step.item()) / float(self.fine_drop_anneal_steps)
        t = min(max(t, 0.0), 1.0)
        return self.fine_drop_prob_start + t * (self.fine_drop_prob - self.fine_drop_prob_start)

    @torch.no_grad()
    def _restart_dead_codes(self, flat_input, ema_cs, ema_w, emb_i, threshold=None, level_idx=None):
        if threshold is None:
            if self.restart_threshold_per_level is not None:
                if level_idx is None:
                    raise ValueError(
                        "_restart_dead_codes requires explicit threshold or level_idx when "
                        "restart_threshold_per_level is configured"
                    )
                threshold = self._get_restart_threshold_level(level_idx)
            else:
                threshold = self.restart_threshold
        dead = ema_cs < threshold
        grace = max(1.0, 2.0 * threshold)
        revive_dead_codes_(dead, flat_input, emb_i.weight.data, ema_cs, grace, scale_buffer=ema_w)

    def forward(self, z):
        z = z.float()
        B, L, C = z.shape
        z_no_grad = z.detach()

        z_rest = z_no_grad.clone()
        z_hat = torch.zeros_like(z_rest)

        z_hat_keep = []
        _fd_p = self._current_fine_drop_prob()
        if self.training:
            self._fd_step += 1
        do_fine_drop = (self.training and _fd_p > 0.0
                        and float(torch.rand(())) < _fd_p)
        track_cum = do_fine_drop

        vq_loss = 0
        num_levels = len(self.levels)
        decay = self._get_ema_decay()

        for i, level in enumerate(self.levels):
            emb_i = self.embeddings[i]
            vs_i = self.vqvae_vocab_sizes[i]

            if i != num_levels - 1:
                flat_input_BLC = self._down_for_quant(z_rest, i, level)
            else:
                flat_input_BLC = z_rest
            cond_BLC = self._align_cond(z_hat, i, level)
            flat_input_BLC = self._itad_forward(flat_input_BLC, cond_BLC, i)
            flat_input = flat_input_BLC.reshape(-1, C)

            distances = self._distances(flat_input, emb_i.weight, i)

            indices = torch.argmin(distances, dim=1).view(B, level)

            encodings = torch.zeros(B * level, vs_i, device=z.device)
            encodings.scatter_(1, indices.view(-1, 1), 1)

            if self.training:
                decay = self._get_ema_decay_level(i)
                ema_cs = getattr(self, f'ema_cluster_size_{i}')
                ema_w = getattr(self, f'ema_w_{i}')
                encodings_sum = encodings.sum(0)
                dw = torch.matmul(encodings.t(), flat_input.detach())
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(encodings_sum, op=dist.ReduceOp.SUM)
                    dist.all_reduce(dw, op=dist.ReduceOp.SUM)
                ema_cs.data.mul_(decay).add_(encodings_sum, alpha=1 - decay)
                n = ema_cs.data.sum()
                smoothed = (ema_cs.data + self.epsilon) / (n + vs_i * self.epsilon) * n
                ema_w.data.mul_(decay).add_(dw, alpha=1 - decay)
                if i not in self.grad_trained_levels:
                    self._update_embedding_from_ema(i, emb_i, ema_w, smoothed)
                rt_i = self._get_restart_threshold_level(i)
                if rt_i > 0:
                    self._restart_dead_codes(flat_input.detach(), ema_cs.data, ema_w.data, emb_i, threshold=rt_i)

            q_BLC = emb_i(indices)
            # Straight-through estimator at level 0 only; at higher levels it diverges within ~100 steps.
            if i == 0 and self.learned_l1_sampling:
                q_BLC = flat_input_BLC + (q_BLC - flat_input_BLC).detach()
            q_BLC = self._itad_inverse(q_BLC, cond_BLC, i)

            if i != num_levels - 1:
                quantized = self._up_to_full(q_BLC, i, L)
            else:
                quantized = q_BLC

            quantized = self._apply_quant_resi(quantized, i)

            z_hat = z_hat + quantized
            if track_cum:
                z_hat_keep.append(z_hat)
            z_rest = z_rest - quantized

            vq_loss = vq_loss + self.commitment_cost * F.mse_loss(z_hat.detach(), z)
            vq_loss = vq_loss + F.mse_loss(z_hat, z_no_grad)

            getattr(self, f'codebook_hit_{i}')[indices.view(B * level)] = 1

        vq_loss = vq_loss / num_levels
        if do_fine_drop and len(z_hat_keep) >= 2:
            kmin = max(self.fine_drop_min_keep - 1, 0)
            kmax = len(z_hat_keep) - 2
            if kmax >= kmin:
                K = int(torch.randint(kmin, kmax + 1, ()))
                z_hat = z_hat_keep[K]
        z_hat = z + (z_hat - z).detach()

        per_level_codebook_utilization, global_codebook_utilization = self._codebook_utilization()

        return (
            z_hat,
            vq_loss,
            per_level_codebook_utilization,
            global_codebook_utilization,
            0.1
        )

    @torch.no_grad()
    def set_stochastic_encode(self, enabled, temperature=0.5, top_k=10, top_p=0.95):
        self._stoch_encode = bool(enabled)
        self._stoch_temp = float(temperature)
        self._stoch_top_k = int(top_k)
        self._stoch_top_p = float(top_p)

    def _sample_codes(self, distances):
        logits = -distances / self._stoch_temp
        k = self._stoch_top_k
        if k and k > 0:
            kth = torch.topk(logits, min(k, logits.shape[-1]), dim=-1).values[:, -1, None]
            logits = torch.where(logits < kth, torch.full_like(logits, float('-inf')), logits)
        p = self._stoch_top_p
        if p and p < 1.0:
            sl, si = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sl, dim=-1)
            remove = (probs.cumsum(-1) - probs) > p
            sl = sl.masked_fill(remove, float('-inf'))
            logits = torch.full_like(logits, float('-inf')).scatter(-1, si, sl)
        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).squeeze(-1)

    def z_to_idx(self, z, return_zhats=False, return_zlevels=False):
        z = z.float()
        B, L, C = z.shape
        z_no_grad = z.detach()

        z_rest = z_no_grad.clone()
        z_hat = torch.zeros_like(z_rest)

        z_hats = []
        z_levels = []
        idx = []

        num_levels = len(self.levels)

        for i, level in enumerate(self.levels):
            emb_i = self.embeddings[i]

            if i != num_levels - 1:
                flat_input_BLC = self._down_for_quant(z_rest, i, level)
            else:
                flat_input_BLC = z_rest
            cond_BLC = self._align_cond(z_hat, i, level)
            flat_input_BLC = self._itad_forward(flat_input_BLC, cond_BLC, i)
            flat_input = flat_input_BLC.reshape(-1, C)

            distances = self._distances(flat_input, emb_i.weight, i)

            if getattr(self, '_stoch_encode', False):
                indices = self._sample_codes(distances).view(B, level)
            else:
                indices = torch.argmin(distances, dim=1).view(B, level)
            idx.append(indices)

            q_BLC = self._itad_inverse(emb_i(indices), cond_BLC, i)
            if i != num_levels - 1:
                quantized = self._up_to_full(q_BLC, i, L)
            else:
                quantized = q_BLC
            quantized = self._apply_quant_resi(quantized, i)

            z_hat = z_hat + quantized
            z_rest -= quantized
            z_hats.append(z_hat)
            z_levels.append(
                self._downsample(z_hat, level)
                if i != num_levels - 1
                else z_hat
            )

        idx = torch.cat(idx, dim=-1)

        response = (idx,)

        if return_zhats:
            response = response + (z_hats,)
        if return_zlevels:
            response = response + (z_levels,)

        if not (return_zhats or return_zlevels):
            return idx
        else:
            return response

    @torch.no_grad()
    def idx_to_zhats(self, idx, return_zlevels=True):
        z_hats = []
        z_levels = []
        z_hat = torch.zeros(
            idx.shape[0], self.levels[-1], self.embed_dim, device=idx.device
        )

        level_accum = 0
        for level_idx in range(len(self.levels)):
            emb_i = self.embeddings[level_idx]
            level = self.levels[level_idx]
            emb_at_level = emb_i(idx[:, level_accum : level_accum + level])
            cond_BLC = self._align_cond(z_hat, level_idx, level)
            emb_at_level = self._itad_inverse(emb_at_level, cond_BLC, level_idx)
            if level_idx != len(self.levels) - 1:
                z_q_level = self._up_to_full(emb_at_level, level_idx, self.levels[-1])
            else:
                z_q_level = emb_at_level
            z_q_level = self._apply_quant_resi(z_q_level, level_idx)
            # Keep each saved prefix independent of later accumulation steps.
            z_hat = z_hat + z_q_level
            z_hats.append(z_hat)
            if return_zlevels:
                z_levels.append(
                    self._downsample(z_hat, self.levels[level_idx])
                    if level_idx != len(self.levels) - 1
                    else z_hat
                )
            level_accum += self.levels[level_idx]

        results = (z_hats,)
        if return_zlevels:
            results = results + (z_levels,)
        return results

    @torch.no_grad()
    def idx_to_ncm_input(self, idx):
        next_concepts = []
        z_hat = torch.zeros(
            idx.shape[0], self.levels[-1], self.embed_dim, device=idx.device
        )
        n_levels = len(self.levels)

        level_accum = 0
        for level_idx in range(n_levels - 1):
            emb_i = self.embeddings[level_idx]
            level = self.levels[level_idx]
            emb_at_level = emb_i(idx[:, level_accum : level_accum + level])
            cond_BLC = self._align_cond(z_hat, level_idx, level)
            emb_at_level = self._itad_inverse(emb_at_level, cond_BLC, level_idx)
            z_q_level = self._up_to_full(emb_at_level, level_idx, self.levels[-1])
            z_q_level = self._apply_quant_resi(z_q_level, level_idx)
            z_hat.add_(z_q_level)
            next_concepts.append(self._downsample(z_hat, self.levels[level_idx + 1]))
            level_accum += self.levels[level_idx]

        return torch.cat(next_concepts, dim=1)

    @torch.no_grad()
    def get_next_autoregressive_input(self, level_idx, z_hat, z_q_level):
        n_levels = len(self.levels)
        cond_BLC = self._align_cond(z_hat, level_idx, self.levels[level_idx])
        z_q_level = self._itad_inverse(z_q_level, cond_BLC, level_idx)
        if level_idx != n_levels - 1:
            upsampled = self._up_to_full(z_q_level, level_idx, self.levels[-1])
            upsampled = self._apply_quant_resi(upsampled, level_idx)
            z_hat.add_(upsampled)
            return z_hat, self._downsample(z_hat, self.levels[level_idx + 1])
        else:
            z_q_level = self._apply_quant_resi(z_q_level, level_idx)
            z_hat.add_(z_q_level)
            return z_hat, z_hat

    @torch.no_grad()
    def idx_to_z_q(self, indices):
        z_hat = torch.zeros(indices.shape[0], self.levels[-1], self.embed_dim, device=indices.device)

        level_accum = 0
        for level_idx in range(len(self.levels)):
            emb_i = self.embeddings[level_idx]
            level = self.levels[level_idx]
            emb_at_level = emb_i(indices[:, level_accum : level_accum + level])
            cond_BLC = self._align_cond(z_hat, level_idx, level)
            emb_at_level = self._itad_inverse(emb_at_level, cond_BLC, level_idx)
            if level_idx != len(self.levels) - 1:
                z_q_level = self._up_to_full(emb_at_level, level_idx, self.levels[-1])
            else:
                z_q_level = emb_at_level
            z_q_level = self._apply_quant_resi(z_q_level, level_idx)
            z_hat.add_(z_q_level)
            level_accum += level
        return z_hat
