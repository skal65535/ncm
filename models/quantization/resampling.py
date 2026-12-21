import math

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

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
