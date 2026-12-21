import torch
import torch.nn as nn
from torch.nn import functional as F

from models.quantization.resampling import (
    Phi,
    PhiConvStack,
    PhiNonShared,
    PhiPartiallyShared,
    PhiShared,
    _area_downsample_bcl,
)
from utils.registry import level_schedulers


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
