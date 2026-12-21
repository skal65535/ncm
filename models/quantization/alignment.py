import torch
import torch.nn as nn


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
