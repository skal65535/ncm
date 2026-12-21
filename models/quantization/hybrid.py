import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F

from models.quantization.base import (
    VectorQuantizerBaseClass,
    _build_quant_resi,
    _cfg_get,
    _make_cascaded_down_l1,
    _make_cascaded_up_l1,
    _make_learned_down_l1,
    _make_learned_up_l1,
)
from models.quantization.codebooks import (
    _EmaCodebookLevel,
    _EmaGainCodebookLevel,
)
from models.quantization.residual import (
    MultiscaleResidualVectorQuantizer,
)
from tokenization.cholesky_omp import BatchedCholeskyOMP


class HybridMultiscaleQuantizer(VectorQuantizerBaseClass):
    """
    RESULT2.md's per-level breakdown found the gradient-trained OMP dictionary beats EMA at
    the shallowest levels (where it degenerates to near-constant usage -- not a real win) but
    loses by a wide margin at every level with substantial, non-degenerate token counts, even
    after the cold-atom-revival fix (BatchedCholeskyOMP.revive_dead_atoms) -- the opposite of
    the "vague coarse / precise fine" intuition, if "precise" means OMP. This mixes EMA
    (RVQ-style, more context-predictable, per `kinds[i] == "ema"`), gradient-trained OMP
    (better per-level reconstruction once a level has enough positions to populate its
    dictionary, per `kinds[i] == "omp"`), and EMA-direction + per-token gain (RESULT3.md
    Track B's B4 ablation, isolating OMP's gain-shape mechanism from its gradient-trained
    dictionary, per `kinds[i] == "ema_gain"`) sub-quantizers across the level schedule, so
    each level can use whichever mechanism this branch's own measurements say wins there.

    Same scope limitation as MultiscaleCholeskyOMPQuantizer, for "omp"/"ema_gain"-kind levels:
    no z_to_idx / idx_to_z_q / idx_to_ncm_input / idx_to_zhats / get_next_autoregressive_input,
    and no top-level `.embeddings` ModuleList, so VQVAE.encode/decode/get_ncm_inputs,
    NextConceptModel's generation loop, and vqvae_tokenizer.decode_multiscales all raise
    AttributeError against this class. z_to_mixed/mixed_to_z_hat/mixed_to_ncm_input (below)
    are this class's own, Stage-2-scratchpad-only equivalents.
    """

    def __init__(
        self,
        vqvae_vocab_size,
        embed_dim,
        levels,
        kinds,
        sparsity=2,
        commitment_cost=0.25,
        decay=0.99,
        epsilon=1e-5,
        omp_eps=1e-4,
        coherence_thresh=0.98,
        quant_resi=None,
        restart_threshold=0.0,
        restart_decay=0.99,
        ema_scale_by_world_size=False,
        signed=False,
        clean_ste=False,
        pursuit="cholesky_omp",
        aux=None,
        learned_l1_sampling=False,
        learned_l1_cascade=False,
        learned_l1_cascade_base=4,
        learned_l1_cascade_norm=False,
        learned_l1_cascade_norm_final=False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.commitment_cost = commitment_cost
        self.sparsity = int(sparsity)
        self.ema_scale_by_world_size = bool(ema_scale_by_world_size)
        self.clean_ste = bool(clean_ste)
        self.learned_l1_sampling = bool(learned_l1_sampling)
        self.learned_l1_cascade = bool(learned_l1_cascade)
        self.learned_l1_cascade_base = int(learned_l1_cascade_base)
        self.learned_l1_cascade_norm = bool(learned_l1_cascade_norm)
        self.learned_l1_cascade_norm_final = bool(learned_l1_cascade_norm_final)
        # Fine-level dropout (mirrors MultiscaleResidualVectorQuantizer): hand the decoder a
        # z_hat truncated at a random level >= min_keep during training so coarse EMA levels
        # stay active instead of offloading reconstruction onto the final OMP levels.
        _fd = _cfg_get(aux, 'fine_drop', None)
        self.fine_drop_prob = float(_cfg_get(_fd, 'prob', 0.0))
        self.fine_drop_min_keep = int(_cfg_get(_fd, 'min_keep', 2))
        _ps = _cfg_get(_fd, 'prob_start', None)
        self.fine_drop_prob_start = float(_ps) if _ps is not None else None
        self.fine_drop_anneal_steps = int(_cfg_get(_fd, 'anneal_steps', 0) or 0)
        self.register_buffer('_fd_step', torch.zeros((), dtype=torch.long), persistent=False)

        self.levels = self._resolve_levels(levels)

        assert len(vqvae_vocab_size) == len(self.levels), \
            f"vqvae_vocab_size length {len(vqvae_vocab_size)} must match number of levels {len(self.levels)}"
        assert len(kinds) == len(self.levels), \
            f"kinds length {len(kinds)} must match number of levels {len(self.levels)}"
        assert all(k in ("ema", "omp", "ema_gain") for k in kinds), \
            f"kinds must be 'ema', 'omp', or 'ema_gain', got {kinds}"
        self.kinds = list(kinds)
        # Both "omp" and "ema_gain" levels need gradient to flow through their quantized
        # output (unlike "ema", which is always a hard lookup) -- see the two usages below.
        self._has_grad_level = any(k != "ema" for k in self.kinds)
        self.vqvae_vocab_sizes = list(vqvae_vocab_size)

        def _decay_for_level(i):
            d = float(decay[min(i, len(decay) - 1)]) if isinstance(decay, (list, tuple)) else float(decay)
            if self.ema_scale_by_world_size and dist.is_available() and dist.is_initialized():
                d = 1.0 - (1.0 - d) / dist.get_world_size()
            return d

        # Track B B3+hybrid follow-up (TRACK_B.md): restart_threshold may be a per-level list
        # (root-sparing revival, e.g. 0.0 on L0-L1 + >0 elsewhere) instead of one global
        # scalar, matching MultiscaleResidualVectorQuantizer's restart_threshold_per_level.
        # Duck-typed length check since an OmegaConf-sourced list arrives as a ListConfig.
        _rt_is_seq = hasattr(restart_threshold, '__len__') and not isinstance(restart_threshold, str)

        def _restart_threshold_for_level(i):
            if _rt_is_seq:
                return float(restart_threshold[min(i, len(restart_threshold) - 1)])
            return float(restart_threshold)

        def _make_unit(i, kind, vs, level):
            rt = _restart_threshold_for_level(i)
            if kind == "ema":
                return _EmaCodebookLevel(vs, embed_dim, decay=_decay_for_level(i), epsilon=epsilon,
                                          restart_threshold=rt * level)
            if kind == "ema_gain":
                return _EmaGainCodebookLevel(vs, embed_dim, decay=_decay_for_level(i), epsilon=epsilon,
                                              restart_threshold=rt * level)
            return BatchedCholeskyOMP(num_atoms=vs, dim=embed_dim, sparsity=self.sparsity,
                                      eps=omp_eps, coherence_thresh=coherence_thresh,
                                      restart_threshold=rt * level, restart_decay=restart_decay,
                                      signed=signed, pursuit=pursuit)

        self.units = nn.ModuleList([
            _make_unit(i, kind, vs, level)
            for i, (kind, vs, level) in enumerate(zip(self.kinds, self.vqvae_vocab_sizes, self.levels))
        ])
        for i, vs in enumerate(self.vqvae_vocab_sizes):
            self.register_buffer(f'codebook_hit_{i}', torch.zeros(vs, dtype=torch.long))

        self.quant_resi = _build_quant_resi(embed_dim, len(self.levels), quant_resi)
        self.quant_resi_enabled = self.quant_resi is not None
        self._qr_num_levels = len(self.levels)

        if self.learned_l1_sampling:
            L = self.levels[-1]
            ell_1 = self.levels[0]
            stride = L // ell_1
            assert L % ell_1 == 0 and stride * ell_1 == L, \
                f"learned_l1_sampling requires L={L} divisible by ell_1={ell_1}"
            if self.learned_l1_cascade:
                b = self.learned_l1_cascade_base
                nrm = self.learned_l1_cascade_norm
                self.learned_down_l1 = _make_cascaded_down_l1(
                    embed_dim, stride, base=b, inter_norm=nrm,
                    final_norm=self.learned_l1_cascade_norm_final,
                )
                self.learned_up_l1 = _make_cascaded_up_l1(embed_dim, stride, base=b, inter_norm=nrm)
            else:
                self.learned_down_l1 = _make_learned_down_l1(embed_dim, stride=stride)
                self.learned_up_l1 = _make_learned_up_l1(embed_dim, stride=stride)
        else:
            self.learned_down_l1 = None
            self.learned_up_l1 = None

    def _down_for_quant(self, z_BLC, level_idx, target_len):
        if level_idx == 0 and self.learned_l1_sampling:
            return self.learned_down_l1(z_BLC.transpose(-1, -2)).transpose(-1, -2).contiguous()
        return self._downsample(z_BLC, target_len)

    def _up_to_full(self, q_BLC, level_idx, target_len):
        if level_idx == 0 and self.learned_l1_sampling:
            return self.learned_up_l1(q_BLC.transpose(-1, -2)).transpose(-1, -2).contiguous()
        return self._upsample(q_BLC, target_len)

    def _quantize_level(self, i, flat_input_BLC):
        """Dispatches to this level's unit; returns (quantized_BLC, hit_indices, alpha) where
        hit_indices is the flat set of atom ids this level actually selected (one id per
        position for 'ema', `sparsity` ids per position for 'omp') -- used for both the
        codebook_hit bookkeeping and (for 'omp') the cold-atom revival hook."""
        unit = self.units[i]
        if self.kinds[i] == "ema":
            q_BLC, idx = unit(flat_input_BLC, self.training)
            if self._has_grad_level and not self.clean_ste:
                # Per-level STE keeps encoder gradients flowing through EMA levels without
                # detaching downstream OMP/ema_gain units or quant_resi at the end of forward().
                q_BLC = flat_input_BLC + (q_BLC - flat_input_BLC).detach()
            return q_BLC, idx, None
        q_BLC, support, alpha = unit(flat_input_BLC)
        # "ema_gain" units handle their own EMA-driven revival inside forward(); only "omp"
        # units need this external usage-tracked revival hook.
        if self.kinds[i] == "omp" and self.training and unit.restart_threshold > 0:
            with torch.no_grad():
                unit.revive_dead_atoms(flat_input_BLC.reshape(-1, self.embed_dim), support)
        return q_BLC, support, alpha

    def _current_fine_drop_prob(self):
        if self.fine_drop_prob_start is None or self.fine_drop_anneal_steps <= 0:
            return self.fine_drop_prob
        t = float(self._fd_step.item()) / float(self.fine_drop_anneal_steps)
        t = min(max(t, 0.0), 1.0)
        return self.fine_drop_prob_start + t * (self.fine_drop_prob - self.fine_drop_prob_start)

    def forward(self, z):
        z = z.float()
        B, L, C = z.shape
        num_levels = len(self.levels)

        z_no_grad = z.detach()
        z_rest = z_no_grad if self.clean_ste else z
        z_hat = torch.zeros_like(z)
        z_hat_keep = []
        _fd_p = self._current_fine_drop_prob()
        if self.training:
            self._fd_step += 1
        do_fine_drop = (self.training and _fd_p > 0.0 and float(torch.rand(())) < _fd_p)
        vq_loss = 0

        for i, level in enumerate(self.levels):
            flat_input_BLC = self._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            quantized, hit_idx, _ = self._quantize_level(i, flat_input_BLC)
            if i == 0 and self.learned_l1_sampling and self.kinds[0] == "ema":
                quantized = flat_input_BLC + (quantized - flat_input_BLC).detach()

            with torch.no_grad():
                getattr(self, f'codebook_hit_{i}')[hit_idx.reshape(-1)] = 1

            quantized = self._up_to_full(quantized, i, L) if i != num_levels - 1 else quantized
            quantized = self._apply_quant_resi(quantized, i)

            z_hat = z_hat + quantized
            if do_fine_drop:
                z_hat_keep.append(z_hat)
            z_rest = z_rest - quantized

            vq_loss = vq_loss + self.commitment_cost * F.mse_loss(z_hat.detach(), z)
            vq_loss = vq_loss + F.mse_loss(z_hat, z_no_grad)

        vq_loss = vq_loss / num_levels
        if do_fine_drop and len(z_hat_keep) >= 2:
            kmin = max(self.fine_drop_min_keep - 1, 0)
            kmax = len(z_hat_keep) - 2
            if kmax >= kmin:
                K = int(torch.randint(kmin, kmax + 1, ()))
                z_hat = z_hat_keep[K]
        if self.clean_ste:
            # Exact identity STE to encoder z while keeping full gradients into OMP/ema_gain
            # units and quant_resi (Phi) without leaking 1.0-weight codebook MSE back into z.
            z_hat = z + (z_hat - z_no_grad)
        elif not self._has_grad_level:
            z_hat = z + (z_hat - z).detach()

        per_level_codebook_utilization, global_codebook_utilization = self._codebook_utilization()

        return (
            z_hat,
            vq_loss,
            per_level_codebook_utilization,
            global_codebook_utilization,
            0.1,
        )

    @torch.no_grad()
    def z_to_mixed(self, z):
        """Per level, either an idx tensor (kind='ema') or a (support, alpha) pair
        (kind='omp') -- Stage 2 training must branch per level on `self.kinds[i]`."""
        z = z.float()
        num_levels = len(self.levels)
        z_rest = z.clone()
        z_hat = torch.zeros_like(z)
        outputs = []

        for i, level in enumerate(self.levels):
            flat_input_BLC = self._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            unit = self.units[i]
            if self.kinds[i] == "ema":
                q_BLC, idx = unit(flat_input_BLC, training=False)
                outputs.append(idx)
            else:
                q_BLC, support, alpha = unit(flat_input_BLC)
                outputs.append((support, alpha))

            quantized = self._up_to_full(q_BLC, i, z.shape[1]) if i != num_levels - 1 else q_BLC
            quantized = self._apply_quant_resi(quantized, i)
            z_hat = z_hat + quantized
            z_rest = z_rest - quantized

        return outputs

    @torch.no_grad()
    def mixed_to_z_hat(self, mixed):
        """Inverse of z_to_mixed: reconstructs z_hat from the per-level (idx or
        support/alpha) outputs it returned."""
        num_levels = len(self.levels)
        L = self.levels[-1]
        B = (mixed[0] if self.kinds[0] == "ema" else mixed[0][0]).shape[0]
        device = (mixed[0] if self.kinds[0] == "ema" else mixed[0][0]).device
        z_hat = torch.zeros(B, L, self.embed_dim, device=device)

        for i in range(num_levels):
            unit = self.units[i]
            if self.kinds[i] == "ema":
                q_BLC = unit.embedding(mixed[i])
            else:
                support, alpha = mixed[i]
                D = F.normalize(unit.dictionary, p=2, dim=-1)
                q_BLC = (alpha.unsqueeze(-1) * D[support]).sum(dim=2)
            quantized = self._up_to_full(q_BLC, i, L) if i != num_levels - 1 else q_BLC
            quantized = self._apply_quant_resi(quantized, i)
            z_hat = z_hat + quantized

        return z_hat

    @torch.no_grad()
    def mixed_to_ncm_input(self, mixed):
        """Teacher-forced Stage 2 generator input: mirrors
        MultiscaleResidualVectorQuantizer.idx_to_ncm_input /
        MultiscaleCholeskyOMPQuantizer.support_alpha_to_ncm_input, dispatching per level on
        `self.kinds[i]`."""
        num_levels = len(self.levels)
        L = self.levels[-1]
        B = (mixed[0] if self.kinds[0] == "ema" else mixed[0][0]).shape[0]
        device = (mixed[0] if self.kinds[0] == "ema" else mixed[0][0]).device
        z_hat = torch.zeros(B, L, self.embed_dim, device=device)
        next_concepts = []

        for i in range(num_levels - 1):
            unit = self.units[i]
            if self.kinds[i] == "ema":
                q_BLC = unit.embedding(mixed[i])
            else:
                support, alpha = mixed[i]
                D = F.normalize(unit.dictionary, p=2, dim=-1)
                q_BLC = (alpha.unsqueeze(-1) * D[support]).sum(dim=2)
            quantized = self._up_to_full(q_BLC, i, L)
            quantized = self._apply_quant_resi(quantized, i)
            z_hat = z_hat + quantized
            next_concepts.append(self._downsample(z_hat, self.levels[i + 1]))

        if not next_concepts:
            return z_hat.new_empty((B, 0, self.embed_dim))
        return torch.cat(next_concepts, dim=1)


if __name__ == "__main__":
    vq = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=512, embed_dim=256, levels=[16, 32, 64]
    )
    z = torch.randn(1, 64, 256)
    idx = vq.z_to_idx(z)
    print(idx.shape)
    z_q = vq.idx_to_z_q(idx)
    print(z_q.shape)
