"""Transformer neural processes (TNP) used as amortized baselines.

One encoder, four predictive heads (``NPConfig.head``):

    diag       TNP-D (Nguyen & Grover 2022): independent Gaussians per query.
    lowrank    Gaussian NP (Bruinsma et al. 2021; Markou et al. 2022, "linear" covariance):
               y_Q ~ N(mu, diag(d) + L L^T), L of rank r.
    gcnp       Gaussian copula NP (Markou et al. 2022): y_i = mu_i + s_i S_i(u_i) with S_i a
               monotone rational-quadratic spline per query and u ~ N(0, R), R the correlation
               of diag(d) + L L^T. Its marginal is exactly f_i(y) = phi(u_i) |du_i/dy|, so the
               total NLL splits into a marginal and a Gaussian-copula term like CopulaTabICL's.
    gcnp_mix   gcnp with a mixture of Gaussian copulas, the copula family of CopulaTabICL's
               mixture (copula_inter.copula): u ~ sum_k pi_k N(M_k, R_k) mapped to uniform
               scores, one low-rank R_k (and optional mean M_k) per component and query,
               episode-level weights pi gated from the pooled context. Its marginals are the
               same spline flows, so only the copula differs from gcnp.
    ar_spline  TNP-A (Nguyen & Grover 2022) with a spline-flow output: the chain rule
               p(y_1..y_N) = prod_k p(y_k | C, y_<k), every conditional an affine + spline
               flow of a standard normal, all N conditionals in one masked pass.

Targets are standardized by the context mean and standard deviation of each episode;
log-densities are returned in the episode's own y units (the Jacobian of the
standardization is added back). Features are zero-padded to ``d_max`` columns, so one
model serves every feature count up to d_max.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from copula_inter.copula.correlation import GaussianCopulaMixture
from copula_inter.copula.loss import copula_log_density
from copula_inter.neural_process.flows import rq_spline, spline_param_count

__all__ = ["NP_HEADS", "NPConfig", "TransformerNP", "np_log_prob", "standardize_context"]

NP_HEADS = ("diag", "lowrank", "gcnp", "gcnp_mix", "ar_spline")
_LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class NPConfig:
    """Architecture of a TransformerNP (stored in its checkpoint)."""

    head: str = "lowrank"
    d_max: int = 32
    dim: int = 256
    depth: int = 6
    n_heads: int = 8
    ff_mult: int = 4
    rank: int = 64
    n_bins: int = 8
    spline_bound: float = 4.0
    min_scale: float = 1e-3
    num_components: int = 4  # gcnp_mix only
    mixture_means: bool = False  # gcnp_mix only: a latent mean per component and query

    def __post_init__(self) -> None:
        if self.head not in NP_HEADS:
            raise ValueError(f"NPConfig.head={self.head!r} not in {NP_HEADS}")
        if self.head == "gcnp_mix" and self.num_components < 2:
            raise ValueError("head=gcnp_mix needs num_components >= 2 (one component is head=gcnp)")


def standardize_context(y_c: Tensor, mask_c: Tensor) -> tuple[Tensor, Tensor]:
    """Per-episode context mean and standard deviation (B,), each over the valid context rows.

    Episodes with fewer than two context rows, or a constant context, get a unit scale.
    """
    w = mask_c.to(y_c.dtype)
    n = w.sum(-1).clamp_min(1.0)
    mean = (y_c * w).sum(-1) / n
    var = ((y_c - mean[:, None]).square() * w).sum(-1) / (n - 1.0).clamp_min(1.0)
    std = var.sqrt()
    std = torch.where((n >= 2) & (std > 1e-6), std, torch.ones_like(std))
    return mean, std


def _pad_features(x: Tensor, d_max: int) -> Tensor:
    """Zero-pad (or truncate) the trailing feature dimension to d_max."""
    d = x.shape[-1]
    if d >= d_max:
        return x[..., :d_max]
    return F.pad(x, (0, d_max - d))


class _MLP(nn.Sequential):
    def __init__(self, d_in: int, d_hidden: int, d_out: int) -> None:
        super().__init__(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class _Block(nn.Module):
    """Pre-LN transformer block whose keys and values are a prefix of its tokens."""

    def __init__(self, dim: int, n_heads: int, ff_mult: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = _MLP(dim, ff_mult * dim, dim)

    def forward(self, x: Tensor, n_kv: int, mask: Tensor) -> Tensor:
        """x (B, L, D); keys/values are x[:, :n_kv]; mask (B, 1, L, n_kv) bool, True = may attend."""
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        k, v = k[:, :n_kv], v[:, :n_kv]
        hd = D // self.n_heads
        q = q.view(B, L, self.n_heads, hd).transpose(1, 2)
        k = k.reshape(B, n_kv, self.n_heads, hd).transpose(1, 2)
        v = v.reshape(B, n_kv, self.n_heads, hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.ff(self.norm2(x))


class TransformerNP(nn.Module):
    """TNP encoder with one of the NP_HEADS."""

    def __init__(self, cfg: NPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.dim
        # Observed points (context, and in ar_spline the revealed targets): [x, y, 1].
        self.obs_embed = _MLP(cfg.d_max + 2, D, D)
        # Query points: [x, 0, 0].
        self.query_embed = _MLP(cfg.d_max + 2, D, D)
        self.blocks = nn.ModuleList(_Block(D, cfg.n_heads, cfg.ff_mult) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(D)
        self.head = _MLP(D, D, self._head_dim())
        if cfg.head == "gcnp_mix":
            # Episode-level mixture weights from the masked mean of the final context states.
            self.gate = _MLP(D, D, cfg.num_components)

    def _head_dim(self) -> int:
        c = self.cfg
        if c.head == "diag":
            return 2
        if c.head == "lowrank":
            return 2 + c.rank
        if c.head == "gcnp":
            return 3 + c.rank + spline_param_count(c.n_bins)
        if c.head == "gcnp_mix":
            return 2 + spline_param_count(c.n_bins) + c.num_components * (1 + c.rank + int(c.mixture_means))
        return 2 + spline_param_count(c.n_bins)  # ar_spline

    def config_dict(self) -> dict:
        """The architecture as a plain dict (checkpoint field "np_config")."""
        return asdict(self.cfg)

    def encode(
        self,
        x_c: Tensor,
        y_c: Tensor,
        mask_c: Tensor,
        x_t: Tensor,
        y_t: Tensor | None = None,
        reveal_targets: bool = False,
    ) -> Tensor:
        """Head outputs (B, N, head_dim) for every query (see encode_full)."""
        return self.encode_full(x_c, y_c, mask_c, x_t, y_t, reveal_targets)[0]

    def encode_full(
        self,
        x_c: Tensor,
        y_c: Tensor,
        mask_c: Tensor,
        x_t: Tensor,
        y_t: Tensor | None = None,
        reveal_targets: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Head outputs (B, N, head_dim) for every query, in standardized-y units, and the final
        normalized context states (B, P, dim).

        x_c (B, P, d), y_c (B, P) standardized, mask_c (B, P); x_t (B, N, d).
        reveal_targets (ar_spline): query k also attends to the revealed targets 1..k-1
        (y_t standardized), in the given order.
        """
        cfg = self.cfg
        B, P = y_c.shape
        N = x_t.shape[1]
        xc = _pad_features(x_c, cfg.d_max)
        xt = _pad_features(x_t, cfg.d_max)
        ones_c = torch.ones_like(y_c)
        obs = self.obs_embed(torch.cat([xc, y_c.unsqueeze(-1), ones_c.unsqueeze(-1)], -1))
        zeros_t = torch.zeros(B, N, 2, dtype=xt.dtype, device=xt.device)
        qry = self.query_embed(torch.cat([xt, zeros_t], -1))
        if reveal_targets:
            if y_t is None:
                raise ValueError("reveal_targets needs y_t")
            rev = self.obs_embed(torch.cat([xt, y_t.unsqueeze(-1), torch.ones_like(y_t).unsqueeze(-1)], -1))
            tokens = torch.cat([obs, rev, qry], 1)
            n_kv = P + N
            ctx_keys = mask_c[:, None, :].expand(B, P + 2 * N, P)
            ar = torch.ones(N, N, dtype=torch.bool, device=x_t.device)
            rev_rows = torch.cat(
                [torch.zeros(P, N, dtype=torch.bool, device=x_t.device), ar.tril(), ar.tril(-1)], 0
            )  # (P + 2N, N): context rows see no target; revealed k sees <= k; query k sees < k
            mask = torch.cat([ctx_keys, rev_rows.unsqueeze(0).expand(B, -1, -1)], -1).unsqueeze(1)
        else:
            tokens = torch.cat([obs, qry], 1)
            n_kv = P
            mask = mask_c[:, None, None, :].expand(B, 1, P + N, P)
        h = tokens
        for blk in self.blocks:
            h = blk(h, n_kv, mask)
        h = self.norm(h)
        out: Tensor = self.head(h[:, -N:])
        return out, h[:, :P]

    def mixture_logits(self, h_c: Tensor, mask_c: Tensor) -> Tensor:
        """gcnp_mix component logits (B, K) from the masked mean of the context states h_c (B, P, dim)."""
        w = mask_c.to(h_c.dtype).unsqueeze(-1)
        pooled = (h_c * w).sum(1) / w.sum(1).clamp_min(1.0)
        logits: Tensor = self.gate(pooled)
        return logits


def _lowrank_gauss_logpdf(r: Tensor, d: Tensor, L: Tensor, mask: Tensor) -> Tensor:
    """log N(r; 0, diag(d) + L L^T) per episode (B,), over the rows where mask is True (Woodbury).

    Computed in float64 on the whitened factor D^{-1/2} L, whose capacitance I + L~^T L~ has every
    eigenvalue >= 1: in float32 a tiny d made it numerically indefinite. An episode whose factor
    is not finite gets NaN (the training loss skips it) instead of failing the whole batch.
    """
    out_dtype = r.dtype
    m = mask.to(torch.float64)
    r = r.double() * m
    d = torch.where(mask, d.double(), torch.ones_like(d, dtype=torch.float64))
    sd = d.rsqrt()
    Lt = L.double() * (m * sd).unsqueeze(-1)
    rt = r * sd
    rank = L.shape[-1]
    eye = torch.eye(rank, dtype=torch.float64, device=r.device)
    A = eye + Lt.transpose(1, 2) @ Lt
    chol, info = torch.linalg.cholesky_ex(A)
    bad = info > 0
    if bool(bad.any()):
        chol = torch.where(bad[:, None, None], eye, chol)
    u = (Lt.transpose(1, 2) @ rt.unsqueeze(-1)).squeeze(-1)
    w = torch.cholesky_solve(u.unsqueeze(-1), chol).squeeze(-1)
    quad = rt.square().sum(-1) - (u * w).sum(-1)
    logdet = torch.log(d).sum(-1) + 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    out = -0.5 * (quad + logdet + m.sum(-1) * _LOG_2PI)
    out = torch.where(bad, torch.full_like(out, float("nan")), out)
    return out.to(out_dtype)


def _std_normal_logpdf(u: Tensor) -> Tensor:
    return -0.5 * (u.square() + _LOG_2PI)


def np_log_prob(
    model: TransformerNP,
    x_c: Tensor,
    y_c: Tensor,
    mask_c: Tensor,
    x_t: Tensor,
    y_t: Tensor,
    mask_t: Tensor,
    marginal_split: bool = True,
) -> dict[str, Tensor]:
    """Joint log-density of the query targets per episode, in the episode's y units.

    Returns sums over the valid queries (B,): "total" = log p(y_Q | C), "marginal" =
    sum_i log f_i(y_i) and "copula" = total - marginal, plus "n" (valid queries) and,
    for heads with a Gaussian copula ("lowrank", "gcnp"), "R" (B, N, N), the copula
    correlation (computed only when marginal_split). For ar_spline the marginal is the
    prediction of each query from the context alone (a second pass); it is skipped when
    marginal_split is False (training), and "marginal"/"copula" are then NaN.
    """
    cfg = model.cfg
    mean, std = standardize_context(y_c, mask_c)
    yc = torch.where(mask_c, (y_c - mean[:, None]) / std[:, None], torch.zeros_like(y_c))
    yt = torch.where(mask_t, (y_t - mean[:, None]) / std[:, None], torch.zeros_like(y_t))
    m = mask_t.to(yt.dtype)
    n = m.sum(-1)
    log_jac = -torch.log(std) * n  # standardization: p(y) = p(y~) / std per point

    reveal = cfg.head == "ar_spline"
    out, h_c = model.encode_full(x_c, yc, mask_c, x_t, yt if reveal else None, reveal_targets=reveal)
    mix_logits = model.mixture_logits(h_c, mask_c) if cfg.head == "gcnp_mix" else None
    # The likelihoods (Woodbury, Cholesky, spline inverse) run in float32 even under autocast.
    dt = torch.promote_types(yt.dtype, torch.float32)  # at least float32 (float64 inputs stay float64)
    with torch.autocast(device_type=out.device.type, enabled=False):
        return _head_log_prob(
            model,
            out.to(dt),
            yt.to(dt),
            m.to(dt),
            n.to(dt),
            log_jac.to(dt),
            marginal_split,
            x_c,
            yc,
            mask_c,
            x_t,
            None if mix_logits is None else mix_logits.to(dt),
        )


def _head_log_prob(
    model: TransformerNP,
    out: Tensor,
    yt: Tensor,
    m: Tensor,
    n: Tensor,
    log_jac: Tensor,
    marginal_split: bool,
    x_c: Tensor,
    yc: Tensor,
    mask_c: Tensor,
    x_t: Tensor,
    mix_logits: Tensor | None = None,
) -> dict[str, Tensor]:
    """np_log_prob after the encoder: head outputs out (B, N, head_dim) in float32 to log-densities."""
    cfg = model.cfg
    mask_t = m > 0
    nan = torch.full_like(n, float("nan"))

    def scale(raw: Tensor) -> Tensor:
        return F.softplus(raw) + cfg.min_scale

    res: dict[str, Tensor] = {"n": n}
    if cfg.head == "diag":
        mu, sd = out[..., 0], scale(out[..., 1])
        lp = (_std_normal_logpdf((yt - mu) / sd) - torch.log(sd)) * m
        res["marginal"] = lp.sum(-1) + log_jac
        res["total"] = res["marginal"]
        res["copula"] = torch.zeros_like(n)
        return res
    if cfg.head == "lowrank":
        mu, d = out[..., 0], scale(out[..., 1]).square()
        L = out[..., 2:] / math.sqrt(cfg.rank)
        res["total"] = _lowrank_gauss_logpdf(yt - mu, d, L, mask_t) + log_jac
        var = d + L.square().sum(-1)
        marg = (_std_normal_logpdf((yt - mu) / var.sqrt()) - 0.5 * torch.log(var)) * m
        res["marginal"] = marg.sum(-1) + log_jac
        res["copula"] = res["total"] - res["marginal"]
        if marginal_split:
            res["R"] = _corr(d, L)
        return res
    if cfg.head == "gcnp":
        mu, s, d = out[..., 0], scale(out[..., 1]), scale(out[..., 2]).square()
        L = out[..., 3 : 3 + cfg.rank] / math.sqrt(cfg.rank)
        sp = out[..., 3 + cfg.rank :]
        u, logdet_inv = rq_spline((yt - mu) / s, sp, cfg.spline_bound, inverse=True)
        u = torch.where(mask_t, u, torch.zeros_like(u))
        var = d + L.square().sum(-1)
        d_r, L_r = d / var, L / var.sqrt().unsqueeze(-1)
        marg = (_std_normal_logpdf(u) + logdet_inv - torch.log(s)) * m
        cop = _lowrank_gauss_logpdf(u, d_r, L_r, mask_t) - (_std_normal_logpdf(u) * m).sum(-1)
        res["marginal"] = marg.sum(-1) + log_jac
        res["copula"] = cop
        res["total"] = res["marginal"] + cop
        if marginal_split:
            res["R"] = _corr(d_r, L_r)
            res["z"] = u
        return res
    if cfg.head == "gcnp_mix":
        if mix_logits is None:
            raise ValueError("head=gcnp_mix needs mixture logits")
        n_sp = spline_param_count(cfg.n_bins)
        mu, s = out[..., 0], scale(out[..., 1])
        u, logdet_inv = rq_spline((yt - mu) / s, out[..., 2 : 2 + n_sp], cfg.spline_bound, inverse=True)
        u = torch.where(mask_t, u, torch.zeros_like(u))
        B, N = u.shape
        K = cfg.num_components
        comp = out[..., 2 + n_sp :].reshape(B, N, K, -1).permute(0, 2, 1, 3)  # (B, K, N, 1 + rank [+ 1])
        d = scale(comp[..., 0]).square()
        L = comp[..., 1 : 1 + cfg.rank] / math.sqrt(cfg.rank)
        var = d + L.square().sum(-1)
        means = comp[..., -1] if cfg.mixture_means else None
        mixture = GaussianCopulaMixture(L / var.sqrt().unsqueeze(-1), d / var, mix_logits, means)
        marg = (_std_normal_logpdf(u) + logdet_inv - torch.log(s)) * m
        res["marginal"] = marg.sum(-1) + log_jac
        res["copula"] = copula_log_density(mixture, u, mask_t).to(u.dtype)
        res["total"] = res["marginal"] + res["copula"]
        if marginal_split:
            res["z"] = u
            res["mixture_weights"] = mixture.weights
        return res
    # ar_spline
    res["total"] = _spline_chain_logpdf(out, yt, m, cfg) + log_jac
    if marginal_split:
        with torch.autocast(device_type=out.device.type, enabled=torch.is_autocast_enabled(out.device.type)):
            out0 = model.encode(x_c, yc, mask_c, x_t).to(out.dtype)
        res["marginal"] = _spline_chain_logpdf(out0, yt, m, cfg) + log_jac
        res["copula"] = res["total"] - res["marginal"]
    else:
        res["marginal"] = res["copula"] = nan
    return res


def _spline_chain_logpdf(out: Tensor, yt: Tensor, m: Tensor, cfg: NPConfig) -> Tensor:
    """Sum over queries of log p(y_k) for per-query affine + spline flows of N(0, 1)."""
    mu, s = out[..., 0], F.softplus(out[..., 1]) + cfg.min_scale
    u, logdet_inv = rq_spline((yt - mu) / s, out[..., 2:], cfg.spline_bound, inverse=True)
    lp = (_std_normal_logpdf(u) + logdet_inv - torch.log(s)) * m
    return lp.sum(-1)


def _corr(d: Tensor, L: Tensor) -> Tensor:
    """Correlation matrix (B, N, N) of diag(d) + L L^T."""
    C = torch.diag_embed(d) + L @ L.transpose(1, 2)
    sd = torch.diagonal(C, dim1=-2, dim2=-1).clamp_min(1e-12).rsqrt()
    return C * sd.unsqueeze(-1) * sd.unsqueeze(-2)
