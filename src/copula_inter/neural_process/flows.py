"""Elementwise monotone rational-quadratic spline (Durkan et al. 2019, "Neural Spline Flows").

The spline maps [-B, B] onto itself through K bins and is the identity outside
(linear tails with unit slope), so it is a bijection of R with a closed-form
inverse. Every element carries its own bins: the parameters have a trailing
dimension of size 3K - 1 (K widths, K heights, K - 1 interior derivatives).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["rq_spline", "spline_param_count"]

_MIN_BIN = 1e-3
_MIN_DERIV = 1e-3


def spline_param_count(n_bins: int) -> int:
    """Raw parameters per element: K widths, K heights and K - 1 interior knot derivatives."""
    return 3 * n_bins - 1


def _knots(raw: Tensor, bound: float) -> tuple[Tensor, Tensor]:
    """Knot positions (..., K + 1) from -bound to bound, and the bin sizes (..., K)."""
    n_bins = raw.shape[-1]
    sizes = _MIN_BIN + (1.0 - _MIN_BIN * n_bins) * F.softmax(raw, dim=-1)
    cum = torch.cumsum(sizes, dim=-1)
    cum = F.pad(cum, (1, 0), value=0.0)
    knots = 2.0 * bound * cum - bound
    # Pin the end knots exactly so the tails meet the spline continuously.
    knots = torch.cat(
        [torch.full_like(knots[..., :1], -bound), knots[..., 1:-1], torch.full_like(knots[..., :1], bound)], -1
    )
    return knots, knots[..., 1:] - knots[..., :-1]


def rq_spline(x: Tensor, params: Tensor, bound: float, inverse: bool = False) -> tuple[Tensor, Tensor]:
    """Apply the spline (or its inverse) elementwise.

    Args:
        x: (...,) inputs.
        params: (..., 3K - 1) unconstrained parameters of each element's spline.
        bound: half-width B of the spline's support.
        inverse: apply the inverse map.

    Returns:
        (y, log|dy/dx|) of the map that was applied, both shaped like x.
    """
    n_bins = (params.shape[-1] + 1) // 3
    raw_w, raw_h, raw_d = params[..., :n_bins], params[..., n_bins : 2 * n_bins], params[..., 2 * n_bins :]
    xk, w = _knots(raw_w, bound)
    yk, h = _knots(raw_h, bound)
    d_inner = _MIN_DERIV + F.softplus(raw_d + math.log(math.expm1(1.0 - _MIN_DERIV)))
    ones = torch.ones_like(d_inner[..., :1])
    deriv = torch.cat([ones, d_inner, ones], dim=-1)  # (..., K + 1)

    inside = (x >= -bound) & (x <= bound)
    xc = x.clamp(-bound, bound)
    knots_in = yk if inverse else xk
    # Bin index: number of interior knots at or below the input.
    idx = (xc.unsqueeze(-1) >= knots_in[..., 1:-1]).sum(-1, keepdim=True)

    def take(t: Tensor) -> Tensor:
        return t.gather(-1, idx).squeeze(-1)

    x_k, w_k, y_k, h_k = take(xk), take(w), take(yk), take(h)
    d_k, d_k1 = take(deriv[..., :-1]), take(deriv[..., 1:])
    s_k = h_k / w_k
    if not inverse:
        xi = ((xc - x_k) / w_k).clamp(0.0, 1.0)
        t = xi * (1.0 - xi)
        denom = s_k + (d_k1 + d_k - 2.0 * s_k) * t
        out = y_k + h_k * (s_k * xi.square() + d_k * t) / denom
        dnum = s_k.square() * (d_k1 * xi.square() + 2.0 * s_k * t + d_k * (1.0 - xi).square())
        logdet = torch.log(dnum) - 2.0 * torch.log(denom)
    else:
        dy = xc - y_k
        c_sum = d_k1 + d_k - 2.0 * s_k
        a = h_k * (s_k - d_k) + dy * c_sum
        b = h_k * d_k - dy * c_sum
        c = -s_k * dy
        disc = (b.square() - 4.0 * a * c).clamp_min(0.0)
        xi = ((2.0 * c) / (-b - torch.sqrt(disc))).clamp(0.0, 1.0)
        out = xi * w_k + x_k
        t = xi * (1.0 - xi)
        denom = s_k + c_sum * t
        dnum = s_k.square() * (d_k1 * xi.square() + 2.0 * s_k * t + d_k * (1.0 - xi).square())
        logdet = -(torch.log(dnum) - 2.0 * torch.log(denom))
    out = torch.where(inside, out, x)
    logdet = torch.where(inside, logdet, torch.zeros_like(logdet))
    return out, logdet
