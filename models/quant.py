import math
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn import functional as F
from utils.registry import level_schedulers
from tokenization.cholesky_omp import BatchedCholeskyOMP, revive_dead_codes_


_MPS_AREA_MAT_CACHE = {}


def _area_downsample_bcl(z_BCL: torch.Tensor, target_len: int) -> torch.Tensor:
    """1D area interpolation along the last dim of (..., C, L), MPS-safe for non-divisible ratios."""
    src_len = z_BCL.shape[-1]
    if src_len == target_len:
        return z_BCL
    if z_BCL.device.type != "mps" or (src_len % target_len == 0):
        return F.interpolate(z_BCL, size=(target_len,), mode="area")
    key = (src_len, target_len, z_BCL.device, z_BCL.dtype)
    mat = _MPS_AREA_MAT_CACHE.get(key)
    if mat is None:
        with torch.no_grad():
            basis = torch.eye(src_len, dtype=torch.float32)[None]
            mat = (
                F.interpolate(basis, size=(target_len,), mode="area")[0]
                .to(device=z_BCL.device, dtype=z_BCL.dtype)
                .contiguous()
            )
        _MPS_AREA_MAT_CACHE[key] = mat
    with torch.autocast(device_type=z_BCL.device.type, enabled=False):
        return torch.matmul(z_BCL, mat)


# Phi (quant_resi): per-level residual conv after upsample, blending (1-r)*h + r*Conv1d(h).
class Phi(nn.Conv1d):
    def __init__(self, embed_dim, quant_resi, learnable_ratio=False):
        ks = 3
        super().__init__(
            in_channels=embed_dim,
            out_channels=embed_dim,
            kernel_size=ks,
            stride=1,
            padding=ks // 2,
        )
        init_ratio = abs(quant_resi)
        self._learnable_ratio = bool(learnable_ratio)
        if self._learnable_ratio:
            r_clamped = min(max(init_ratio, 1e-4), 1 - 1e-4)
            init_logit = math.log(r_clamped / (1 - r_clamped))
            self.ratio_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        else:
            self._ratio_const = init_ratio

    @property
    def resi_ratio(self):
        if self._learnable_ratio:
            return torch.sigmoid(self.ratio_logit)
        return self._ratio_const

    def forward(self, h_BCL):
        r = self.resi_ratio
        return h_BCL * (1 - r) + super().forward(h_BCL) * r


class PhiConvStack(nn.Module):
    def __init__(self, embed_dim, kernel_size=3, hidden_mult=1):
        super().__init__()
        ks = kernel_size
        pad = ks // 2
        h = embed_dim * hidden_mult
        self.c1 = nn.Conv1d(embed_dim, h, kernel_size=ks, padding=pad)
        self.act1 = nn.GELU()
        self.c2 = nn.Conv1d(h, h, kernel_size=ks, padding=pad)
        self.act2 = nn.GELU()
        self.c3 = nn.Conv1d(h, embed_dim, kernel_size=ks, padding=pad)
        nn.init.zeros_(self.c3.weight)
        nn.init.zeros_(self.c3.bias)

    def forward(self, h_BCL):
        y = self.act1(self.c1(h_BCL))
        y = self.act2(self.c2(y))
        y = self.c3(y)
        return h_BCL + y


class PhiShared(nn.Module):
    def __init__(self, qresi):
        super().__init__()
        self.qresi = qresi

    def __getitem__(self, _):
        return self.qresi


class PhiPartiallyShared(nn.Module):
    def __init__(self, qresi_ls):
        super().__init__()
        self.qresi_ls = qresi_ls
        K = len(qresi_ls)
        self.ticks = np.linspace(1 / 3 / K, 1 - 1 / 3 / K, K) if K == 4 else np.linspace(1 / 2 / K, 1 - 1 / 2 / K, K)

    def __getitem__(self, at_from_0_to_1):
        return self.qresi_ls[np.argmin(np.abs(self.ticks - at_from_0_to_1)).item()]

    def extra_repr(self):
        return f'ticks={self.ticks}'


class PhiNonShared(nn.ModuleList):
    def __init__(self, qresi):
        super().__init__(qresi)
        K = len(qresi)
        self.ticks = np.linspace(1 / 3 / K, 1 - 1 / 3 / K, K) if K == 4 else np.linspace(1 / 2 / K, 1 - 1 / 2 / K, K)

    def __getitem__(self, at_from_0_to_1):
        return super().__getitem__(np.argmin(np.abs(self.ticks - at_from_0_to_1)).item())

    def extra_repr(self):
        return f'ticks={self.ticks}'


def _householder_reflect(x_BLC, v_BLC, eps=1e-8):
    denom = (v_BLC * v_BLC).sum(-1, keepdim=True).clamp_min(eps)
    coeff = 2.0 * (v_BLC * x_BLC).sum(-1, keepdim=True) / denom
    return x_BLC - coeff * v_BLC


class HouseholderAligner(nn.Module):
    """
    Conditioning-dependent orthogonal transform Q(cond) built from a product of
    Householder reflections (plan.md Track A). Each reflection is self-inverse, so
    applying them in reverse order inverts the whole transform exactly.

    The reflection vector v=0 is a true singularity of the Householder map (its output
    is invariant to the scale of v, so the map has no well-defined limit as v -> 0; it
    depends on direction of approach), not merely a "small rotation" point, so zero-
    initializing it the way other modules here zero-init a residual conv would start
    training on a dead (zero-gradient) point. v0 offsets every reflection vector by a
    fixed nonzero learned base direction so the conditioning net starts at an ordinary,
    non-degenerate point instead.
    """

    def __init__(self, embed_dim, num_reflections=1, hidden_mult=2, v0_std=1.0):
        super().__init__()
        self.num_reflections = int(num_reflections)
        hidden = embed_dim * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim * self.num_reflections),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.v0 = nn.Parameter(torch.randn(self.num_reflections, embed_dim) * v0_std)

    def _vectors(self, cond_BLC):
        B, L, C = cond_BLC.shape
        delta = self.net(cond_BLC).view(B, L, self.num_reflections, C)
        return delta + self.v0.view(1, 1, self.num_reflections, C)

    def forward(self, x_BLC, cond_BLC):
        vs = self._vectors(cond_BLC)
        for m in range(self.num_reflections):
            x_BLC = _householder_reflect(x_BLC, vs[:, :, m, :])
        return x_BLC

    def inverse(self, x_BLC, cond_BLC):
        vs = self._vectors(cond_BLC)
        for m in reversed(range(self.num_reflections)):
            x_BLC = _householder_reflect(x_BLC, vs[:, :, m, :])
        return x_BLC


def _cfg_get(cfg, key, default):
    if cfg is None:
        return default
    if hasattr(cfg, key):
        return getattr(cfg, key, default)
    if isinstance(cfg, dict) and key in cfg:
        return cfg[key]
    return default


def _build_quant_resi(embed_dim, num_levels, quant_resi_config):
    enabled = bool(_cfg_get(quant_resi_config, 'enabled', True))
    if not enabled:
        return None
    raw_ratio = _cfg_get(quant_resi_config, 'ratio', 0.5)
    share_mode = int(_cfg_get(quant_resi_config, 'share_mode', 0))
    learnable_ratio = bool(_cfg_get(quant_resi_config, 'learnable_ratio', False))
    arch = str(_cfg_get(quant_resi_config, 'arch', 'blend'))
    hidden_mult = int(_cfg_get(quant_resi_config, 'hidden_mult', 1))
    kernel_size = int(_cfg_get(quant_resi_config, 'kernel_size', 3))

    if isinstance(raw_ratio, (list, tuple)) or (hasattr(raw_ratio, '__len__') and not isinstance(raw_ratio, str)):
        ratios_per_level = [float(r) for r in raw_ratio]
        if share_mode != 0:
            raise ValueError(
                f"per-level ratio list requires share_mode=0 (non-shared); got share_mode={share_mode}"
            )
        if len(ratios_per_level) != num_levels:
            raise ValueError(
                f"ratio list must have length {num_levels} (one per level); got {len(ratios_per_level)}"
            )
    else:
        ratios_per_level = [float(raw_ratio)] * num_levels

    def make_phi(r):
        if arch == 'convstack':
            return PhiConvStack(embed_dim, kernel_size=kernel_size, hidden_mult=hidden_mult)
        if learnable_ratio:
            return Phi(embed_dim, r, learnable_ratio=True)
        return Phi(embed_dim, r) if abs(r) > 1e-6 else nn.Identity()

    if share_mode == 0:
        return PhiNonShared([make_phi(r) for r in ratios_per_level])
    if share_mode == 1:
        return PhiShared(make_phi(ratios_per_level[0]))
    return PhiPartiallyShared(nn.ModuleList([make_phi(ratios_per_level[0]) for _ in range(share_mode)]))

def _make_learned_down_l1(D, stride=4):
    conv = nn.Conv1d(D, D, kernel_size=stride, stride=stride, bias=True)
    with torch.no_grad():
        conv.weight.zero_()
        eye_idx = torch.arange(D)
        conv.weight[eye_idx, eye_idx, :] = 1.0 / stride
        conv.bias.zero_()
    return conv


def _make_learned_up_l1(D, stride=4):
    convT = nn.ConvTranspose1d(D, D, kernel_size=stride, stride=stride, bias=True)
    with torch.no_grad():
        convT.weight.zero_()
        eye_idx = torch.arange(D)
        convT.weight[eye_idx, eye_idx, :] = 1.0
        convT.bias.zero_()
    return convT


def _plan_cascade_strides(total_stride, base=4):
    S = int(total_stride)
    strides = []
    while S > 1:
        f = min(base, S)
        while f > 1 and S % f != 0:
            f -= 1
        if f <= 1:
            strides.append(S)
            S = 1
        else:
            strides.append(f)
            S //= f
    return strides or [1]


def _cascade_norm(D, groups=8):
    return nn.GroupNorm(groups, D, affine=False)


def _make_cascaded_down_l1(D, total_stride, base=4, inter_norm=False, final_norm=False):
    strides = _plan_cascade_strides(total_stride, base)
    mods = []
    for i, s in enumerate(strides):
        if inter_norm and i > 0:
            mods.append(_cascade_norm(D))
        mods.append(_make_learned_down_l1(D, stride=s))
    if final_norm:
        mods.append(_cascade_norm(D))
    return nn.Sequential(*mods)


def _make_cascaded_up_l1(D, total_stride, base=4, inter_norm=False):
    strides = list(reversed(_plan_cascade_strides(total_stride, base)))
    mods = []
    for i, s in enumerate(strides):
        if inter_norm and i > 0:
            mods.append(_cascade_norm(D))
        mods.append(_make_learned_up_l1(D, stride=s))
    return nn.Sequential(*mods)


def _make_zeroinit_residual_conv(D, kernel_size=3):
    pad = kernel_size // 2
    conv = nn.Conv1d(D, D, kernel_size=kernel_size, stride=1, padding=pad, bias=True)
    with torch.no_grad():
        conv.weight.zero_()
        conv.bias.zero_()
    return conv


class VectorQuantizerBaseClass(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputs):
        _ = inputs
        raise NotImplementedError

    @classmethod
    def from_config(cls, config):
        return cls(**{k: v for k, v in config.items() if k != "clss"})

    @staticmethod
    def _resolve_levels(levels):
        if levels.use_manual_levels:
            return levels.manual_levels
        return level_schedulers[levels.scheduler](levels.start, levels.end, levels.num_levels)

    def _apply_quant_resi(self, h_BLC, level_idx):
        if not self.quant_resi_enabled:
            return h_BLC
        h_BCL = h_BLC.transpose(-1, -2).contiguous()
        at = level_idx / max(self._qr_num_levels - 1, 1)
        h_BCL = self.quant_resi[at](h_BCL)
        return h_BCL.transpose(-1, -2).contiguous()

    @staticmethod
    def _downsample(z_BLC, target_len):
        z_BCL = z_BLC.transpose(-1, -2)
        zd_BCL = _area_downsample_bcl(z_BCL, target_len)
        return zd_BCL.transpose(-1, -2).contiguous()

    @staticmethod
    def _upsample(q_BLC, target_len):
        q_BCL = q_BLC.transpose(-1, -2)
        qu_BCL = F.interpolate(q_BCL, size=(target_len,), mode="linear")
        return qu_BCL.transpose(-1, -2).contiguous()

    def _codebook_utilization(self):
        num_levels = len(self.levels)
        per_level = [
            torch.sum(getattr(self, f'codebook_hit_{i}')).item() / self.vqvae_vocab_sizes[i]
            for i in range(num_levels)
        ]
        total_slots = sum(self.vqvae_vocab_sizes)
        used_slots = sum(
            torch.sum(getattr(self, f'codebook_hit_{i}')).item() for i in range(num_levels)
        )
        return per_level, used_slots / total_slots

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