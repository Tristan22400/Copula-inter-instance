"""Statistical baselines fitted per episode: what a statistician would run on this problem.

Every method predicts the joint density of the N query targets given the P context
points, and returns per-point NLLs {total, marginal, copula} in the episode's y units
(copula = total - marginal), plus the Gaussian-copula correlation R when its copula is
Gaussian. Hyperparameters are fitted on the context only (MAP or REML, L-BFGS, several
restarts); the kernel family is chosen by the same context objective among
Matern 1/2, 3/2, 5/2 and RBF, with ARD lengthscales.

Methods (STAT_METHODS):
    kriging_reml  Universal kriging: linear trend in the features (constant when P is
                  small) + ARD Matern/RBF residual + nugget, fitted by restricted ML (REML)
                  with weakly informative hyperpriors; the prediction integrates the trend
                  coefficients under their flat prior (the REML-consistent predictive).
                  Cressie (1993); Stein (1999).
    warped_gp     Trans-Gaussian kriging / warped GP: a monotone composition of two
                  sinh-arcsinh maps g (tails at least Gaussian-heavy), and a GP on g(y). Exact density
                  N(g(y_Q); mu, Sigma) prod_i g'(y_i); its copula is Gaussian with R = corr(Sigma).
                  Snelson et al. (2004); Rios & Tobar (2019); Jones & Pewsey (2009).
    tprocess      Student-t process: y ~ MVT(nu, m, K), nu fitted; closed-form multivariate-t
                  predictive whose scale grows with the context's misfit (Shah et al. 2014).
    gp_bayes_is   Fully Bayesian GP: the predictive mixture over hyperparameters drawn by
                  importance sampling from a Student-t fitted at the MAP (Laplace curvature);
                  log p = logsumexp_s(w_s + log N(y_Q; mu_s, Sigma_s)).

Inputs are the episode's normalized features; targets are centred on the context mean.
The hyperpriors are the classical GP-MLE rows' (gp_mle._DEFAULT_PRIOR_CFG overridden by the
eval config's data settings), so these rows differ from GP-MLE only in the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from copula_inter.baselines.gp_mle import _DEFAULT_PRIOR_CFG

__all__ = ["STAT_METHODS", "fit_statistical_baseline"]

STAT_METHODS = ("kriging_reml", "warped_gp", "tprocess", "gp_bayes_is")
_KERNELS = ("matern12", "matern32", "matern52", "rbf")
_LOG_2PI = math.log(2.0 * math.pi)
_JITTER = 1e-6
_NOISE_FLOOR = 1e-6


# --------------------------------------------------------------------------- kernels


def _kernel(X1: Tensor, X2: Tensor, log_ls: Tensor, log_os: Tensor, kind: str) -> Tensor:
    """ARD stationary kernel matrix (n1, n2)."""
    ls = log_ls.exp()
    A, B = X1 / ls, X2 / ls
    d2 = (A.square().sum(-1)[:, None] + B.square().sum(-1)[None, :] - 2.0 * A @ B.T).clamp_min(0.0)
    os = log_os.exp()
    if kind == "rbf":
        return os * torch.exp(-0.5 * d2)
    r = torch.sqrt(d2 + 1e-12)
    if kind == "matern12":
        return os * torch.exp(-r)
    if kind == "matern32":
        s = math.sqrt(3.0) * r
        return os * (1.0 + s) * torch.exp(-s)
    if kind == "matern52":
        s = math.sqrt(5.0) * r
        return os * (1.0 + s + s.square() / 3.0) * torch.exp(-s)
    raise ValueError(f"unknown kernel {kind!r}")


def _lognormal_logpdf(log_x: Tensor, loc: float, scale: float) -> Tensor:
    """Log density of LogNormal(loc, scale) evaluated in log space (includes the log-Jacobian)."""
    return -0.5 * ((log_x - loc) / scale).square() - math.log(scale) - 0.5 * _LOG_2PI


@dataclass
class _Layout:
    """Slices of the unconstrained parameter vector theta."""

    d: int
    n_extra: int  # method-specific parameters after [log_ls (d), log_os, log_noise]

    @property
    def size(self) -> int:
        return self.d + 2 + self.n_extra

    def split(self, theta: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        d = self.d
        return theta[:d], theta[d], theta[d + 1], theta[d + 2 :]


def _resolve_prior(prior_cfg: dict | None) -> dict[str, float]:
    """The classical GP-MLE hyperprior constants (copula_inter.baselines.gp_mle), overridden by prior_cfg."""
    cfg = {**_DEFAULT_PRIOR_CFG, **(prior_cfg or {})}
    return {k: float(cfg[k]) for k in _DEFAULT_PRIOR_CFG}


def _hyper_logprior(log_ls: Tensor, log_os: Tensor, log_noise: Tensor, pc: dict[str, float]) -> Tensor:
    """The classical rows' hyperpriors, as densities of the log-parameters (Jacobian included).

    Lengthscales ~ LogNormal(l_loc, l_scale) per dimension, signal variance ~ Gamma(conc, rate),
    noise variance ~ LogNormal(nugget_loc, nugget_scale): the same priors as gp_mle's MAP fits,
    so the comparison with the GP-MLE rows is like for like.
    """
    lp = _lognormal_logpdf(log_ls, pc["l_lognormal_loc"], pc["l_lognormal_scale"]).sum()
    conc, rate = pc["alpha2_gamma_concentration"], pc["alpha2_gamma_rate"]
    lp = lp + conc * math.log(rate) - math.lgamma(conc) + conc * log_os - rate * log_os.exp()
    return lp + _lognormal_logpdf(log_noise, pc["nugget_lognormal_loc"], pc["nugget_lognormal_scale"])


def _cov(X: Tensor, log_ls: Tensor, log_os: Tensor, log_noise: Tensor, kind: str) -> Tensor:
    K = _kernel(X, X, log_ls, log_os, kind)
    noise = log_noise.exp() + _NOISE_FLOOR
    return K + (noise + _JITTER) * torch.eye(X.shape[0], dtype=X.dtype, device=X.device)


# --------------------------------------------------------------------------- optimization


def _lbfgs(objective: Callable[[Tensor], Tensor], theta0: Tensor, max_iter: int) -> tuple[Tensor, float]:
    """Minimize objective from theta0 with L-BFGS (strong Wolfe); returns the best finite iterate and its value.

    An evaluation that fails (Cholesky of a numerically singular covariance) or is not finite
    returns a large value with zero gradient, which the Wolfe line search rejects, instead of
    aborting the restart. (theta0, inf) only when no evaluation was finite.
    """
    theta = theta0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe", tolerance_grad=1e-7)
    best: list = [theta0.clone(), math.inf]

    def closure() -> Tensor:
        opt.zero_grad()
        try:
            val = objective(theta)
            ok = bool(torch.isfinite(val))
        except (RuntimeError, ValueError):
            ok = False
        if not ok:
            val = 1e10 + 0.0 * theta.sum()
        elif float(val) < best[1]:
            best[0], best[1] = theta.detach().clone(), float(val)
        val.backward()
        if not ok or theta.grad is None or not bool(torch.isfinite(theta.grad).all()):
            theta.grad = torch.zeros_like(theta)
        return val

    try:
        opt.step(closure)
    except (RuntimeError, ValueError):
        pass
    return best[0], best[1]


def _fit_best(
    objective_for: Callable[[str], Callable[[Tensor], Tensor]],
    inits: Callable[[str, int], Tensor],
    n_restarts: int,
    max_iter: int,
) -> tuple[str, Tensor, float]:
    """Best (kernel, theta, objective) over _KERNELS x restarts."""
    best: tuple[str, Tensor, float] = ("", torch.empty(0), math.inf)
    for kind in _KERNELS:
        obj = objective_for(kind)
        for r in range(n_restarts):
            theta, val = _lbfgs(obj, inits(kind, r), max_iter)
            if val < best[2]:
                best = (kind, theta, val)
    if not math.isfinite(best[2]):
        raise RuntimeError("every restart failed")
    return best


def _init_theta(layout: _Layout, restart: int, X: Tensor, extra: Tensor, gen: torch.Generator) -> Tensor:
    """Restart 0: lengthscales at the median feature spread, unit signal, small noise; later restarts jittered."""
    d = layout.d
    spread = X.std(0).clamp_min(1e-3) if X.shape[0] > 1 else torch.ones(d, dtype=X.dtype)
    log_ls = torch.log(spread * math.sqrt(d))
    base = torch.cat([log_ls, torch.zeros(1, dtype=X.dtype), torch.full((1,), math.log(0.05), dtype=X.dtype), extra])
    if restart == 0:
        return base
    noise = torch.randn(base.shape, generator=gen, dtype=X.dtype) * 0.8
    noise[d + 2 :] *= 0.25
    return base + noise


# --------------------------------------------------------------------------- Gaussian helpers


def _gauss_parts(r: Tensor, S: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(log N(r; 0, S), sum_i log N(r_i; 0, S_ii), per-point marginal log densities) for a dense S."""
    n = r.numel()
    L = torch.linalg.cholesky(S)
    alpha = torch.cholesky_solve(r.unsqueeze(-1), L).squeeze(-1)
    total = -0.5 * (r @ alpha + 2.0 * torch.log(torch.diagonal(L)).sum() + n * _LOG_2PI)
    v = torch.diagonal(S)
    marg_i = -0.5 * (r.square() / v + torch.log(v) + _LOG_2PI)
    return total, marg_i.sum(), marg_i


def _posterior(
    Xc: Tensor, Xq: Tensor, rc: Tensor, log_ls: Tensor, log_os: Tensor, log_noise: Tensor, kind: str
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """GP posterior of the queries (with noise): (mean of the residual, covariance, L_cc, K_cc^{-1} K_cq)."""
    Kcc = _cov(Xc, log_ls, log_os, log_noise, kind)
    Kqc = _kernel(Xq, Xc, log_ls, log_os, kind)
    Kqq = _cov(Xq, log_ls, log_os, log_noise, kind)
    L = torch.linalg.cholesky(Kcc)
    A = torch.cholesky_solve(Kqc.T, L)  # (P, N) = K_cc^{-1} K_cq
    mean = A.T @ rc
    S = Kqq - Kqc @ A
    return mean, 0.5 * (S + S.T), L, A


def _corr(S: Tensor) -> Tensor:
    sd = torch.diagonal(S).clamp_min(1e-12).rsqrt()
    R = S * sd[:, None] * sd[None, :]
    return 0.5 * (R + R.T)


def _result(total: Tensor, marginal: Tensor, n: int, log_scale: float, R: Tensor | None) -> dict:
    """Per-point NLL parts in the episode's y units (standardization Jacobian added back)."""
    tot = float(-total) / n + log_scale
    mar = float(-marginal) / n + log_scale
    out: dict = {"y_nll": {"total": tot, "marginal": mar, "copula": tot - mar}}
    if R is not None:
        out["R"] = R.float()
    return out


# --------------------------------------------------------------------------- methods


def _trend_basis(Xc: Tensor, Xq: Tensor) -> tuple[Tensor, Tensor]:
    """Trend design matrices (H_c, H_q): [1, X] when P >= 3 (d + 1), else [1].

    [1, X] is projected onto the right singular vectors of H_c with a non-negligible singular
    value: features constant over the context (an all-ocean land-sea mask, say) or collinear
    with others would make H_c^T K^-1 H_c singular; the projection spans the same trend.
    """
    P, d = Xc.shape
    if P < 3 * (d + 1):
        return torch.ones(P, 1, dtype=Xc.dtype), torch.ones(Xq.shape[0], 1, dtype=Xq.dtype)
    Hc = torch.cat([torch.ones(P, 1, dtype=Xc.dtype), Xc], 1)
    Hq = torch.cat([torch.ones(Xq.shape[0], 1, dtype=Xq.dtype), Xq], 1)
    _, S, Vh = torch.linalg.svd(Hc, full_matrices=False)
    keep = S > 1e-6 * S[0]
    V = Vh[keep].T
    return Hc @ V, Hq @ V


def _kriging_reml(
    Xc: Tensor,
    yc: Tensor,
    Xq: Tensor,
    yq: Tensor,
    n_restarts: int,
    max_iter: int,
    gen: torch.Generator,
    pc: dict[str, float],
) -> dict:
    P, d = Xc.shape
    Hc, Hq = _trend_basis(Xc, Xq)
    q = Hc.shape[1]
    layout = _Layout(d, 0)

    def reml(kind: str) -> Callable[[Tensor], Tensor]:
        def f(theta: Tensor) -> Tensor:
            log_ls, log_os, log_noise, _ = layout.split(theta)
            K = _cov(Xc, log_ls, log_os, log_noise, kind)
            L = torch.linalg.cholesky(K)
            KiH = torch.cholesky_solve(Hc, L)
            Kiy = torch.cholesky_solve(yc.unsqueeze(-1), L).squeeze(-1)
            M = Hc.T @ KiH
            LM = torch.linalg.cholesky(M)
            beta = torch.cholesky_solve((Hc.T @ Kiy).unsqueeze(-1), LM).squeeze(-1)
            quad = yc @ Kiy - (Hc.T @ Kiy) @ beta
            ll = -0.5 * (quad + 2 * torch.log(torch.diagonal(L)).sum() + 2 * torch.log(torch.diagonal(LM)).sum())
            ll = ll - 0.5 * (P - q) * _LOG_2PI
            return -(ll + _hyper_logprior(log_ls, log_os, log_noise, pc))

        return f

    kind, theta, _ = _fit_best(
        reml, lambda k, r: _init_theta(layout, r, Xc, torch.empty(0, dtype=Xc.dtype), gen), n_restarts, max_iter
    )
    log_ls, log_os, log_noise, _ = layout.split(theta)
    with torch.no_grad():
        K = _cov(Xc, log_ls, log_os, log_noise, kind)
        L = torch.linalg.cholesky(K)
        KiH = torch.cholesky_solve(Hc, L)
        M = Hc.T @ KiH
        Minv = torch.linalg.inv(M)
        beta = Minv @ (KiH.T @ yc)
        mean_r, S, _, A = _posterior(Xc, Xq, yc - Hc @ beta, log_ls, log_os, log_noise, kind)
        mean = Hq @ beta + mean_r
        G = Hq - A.T @ Hc  # (N, q): trend-coefficient uncertainty propagated to the queries
        S = S + G @ Minv @ G.T
        S = 0.5 * (S + S.T)
        total, marginal, _ = _gauss_parts(yq - mean, S)
    return {"kernel": kind, **_theta_info(layout, theta), **_parts_dict(total, marginal, S)}


def _logcosh(a: Tensor) -> Tensor:
    """log cosh(a), stable for large |a|."""
    return a.abs() + torch.log1p(torch.exp(-2.0 * a.abs())) - math.log(2.0)


# Raw tail parameter b of each warp layer: delta = exp(-softplus(b)) in (0, 1). b = _WARP_B0 is
# delta ~ 0.95, near the identity.
_WARP_B0 = -3.0


def _sinh_arcsinh(y: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """Two stacked sinh-arcsinh maps x -> sinh(delta asinh(x) - eps): (g(y), log g'(y)).

    w = (eps_1, b_1, eps_2, b_2) with delta_k = exp(-softplus(b_k)) < 1. For large |y|,
    g(y) ~ |y|^(delta_1 delta_2), so p(y) has tails at least as heavy as a Gaussian's: with
    delta > 1 a target beyond the context range (common at small P) got a density decaying like
    exp(-|y|^(2 delta_1 delta_2)) and NLLs in the hundreds.
    """
    x = y
    logdet = torch.zeros_like(y)
    for k in range(2):
        eps = w[2 * k]
        log_delta = -torch.nn.functional.softplus(w[2 * k + 1])
        a = log_delta.exp() * torch.asinh(x) - eps
        logdet = logdet + log_delta + _logcosh(a) - 0.5 * torch.log1p(x.square())
        x = torch.sinh(a)
    return x, logdet


def _warp_logprior(w: Tensor) -> Tensor:
    """Shrink the warp toward the identity: eps ~ N(0, 1), b ~ N(_WARP_B0, 1.5^2)."""
    eps, b = w[0::2], w[1::2]
    return -0.5 * eps.square().sum() - 0.5 * ((b - _WARP_B0) / 1.5).square().sum()


def _warped_gp(
    Xc: Tensor,
    yc: Tensor,
    Xq: Tensor,
    yq: Tensor,
    n_restarts: int,
    max_iter: int,
    gen: torch.Generator,
    pc: dict[str, float],
) -> dict:
    P, d = Xc.shape
    layout = _Layout(d, 5)  # constant mean, then 2 x (eps, log delta)

    def obj(kind: str) -> Callable[[Tensor], Tensor]:
        def f(theta: Tensor) -> Tensor:
            log_ls, log_os, log_noise, ex = layout.split(theta)
            m, w = ex[0], ex[1:]
            g, logdet = _sinh_arcsinh(yc, w)
            K = _cov(Xc, log_ls, log_os, log_noise, kind)
            L = torch.linalg.cholesky(K)
            r = g - m
            a = torch.cholesky_solve(r.unsqueeze(-1), L).squeeze(-1)
            ll = -0.5 * (r @ a + 2 * torch.log(torch.diagonal(L)).sum() + P * _LOG_2PI) + logdet.sum()
            prior = _hyper_logprior(log_ls, log_os, log_noise, pc) + _warp_logprior(w) - 0.5 * m.square()
            return -(ll + prior)

        return f

    kind, theta, _ = _fit_best(
        obj,
        lambda k, r: _init_theta(layout, r, Xc, torch.tensor([0.0, 0.0, _WARP_B0, 0.0, _WARP_B0], dtype=Xc.dtype), gen),
        n_restarts,
        max_iter,
    )
    log_ls, log_os, log_noise, ex = layout.split(theta)
    m, w = ex[0], ex[1:]
    with torch.no_grad():
        gc, _ = _sinh_arcsinh(yc, w)
        gq, logdet_q = _sinh_arcsinh(yq, w)
        mean_r, S, _, _ = _posterior(Xc, Xq, gc - m, log_ls, log_os, log_noise, kind)
        total, marginal, _ = _gauss_parts(gq - m - mean_r, S)
        total, marginal = total + logdet_q.sum(), marginal + logdet_q.sum()
    return {
        "kernel": kind,
        **_theta_info(layout, theta),
        "warp": [float(v) for v in w],
        **_parts_dict(total, marginal, S),
    }


def _mvt_logpdf(r: Tensor, S: Tensor, nu: Tensor) -> tuple[Tensor, Tensor]:
    """Multivariate t (Shah et al. 2014 parametrization: covariance S, nu > 2) log density, and its per-point marginals summed."""
    n = r.numel()
    L = torch.linalg.cholesky(S)
    a = torch.cholesky_solve(r.unsqueeze(-1), L).squeeze(-1)
    beta = r @ a
    total = (
        torch.lgamma((nu + n) / 2)
        - torch.lgamma(nu / 2)
        - 0.5 * n * torch.log((nu - 2) * math.pi)
        - torch.log(torch.diagonal(L)).sum()
        - 0.5 * (nu + n) * torch.log1p(beta / (nu - 2))
    )
    v = torch.diagonal(S)
    marg = (
        torch.lgamma((nu + 1) / 2)
        - torch.lgamma(nu / 2)
        - 0.5 * torch.log((nu - 2) * math.pi * v)
        - 0.5 * (nu + 1) * torch.log1p(r.square() / ((nu - 2) * v))
    )
    return total, marg.sum()


def _tprocess(
    Xc: Tensor,
    yc: Tensor,
    Xq: Tensor,
    yq: Tensor,
    n_restarts: int,
    max_iter: int,
    gen: torch.Generator,
    pc: dict[str, float],
) -> dict:
    P, d = Xc.shape
    layout = _Layout(d, 2)  # constant mean, log(nu - 2)

    def obj(kind: str) -> Callable[[Tensor], Tensor]:
        def f(theta: Tensor) -> Tensor:
            log_ls, log_os, log_noise, ex = layout.split(theta)
            m, nu = ex[0], 2.0 + torch.exp(ex[1])
            K = _cov(Xc, log_ls, log_os, log_noise, kind)
            ll, _ = _mvt_logpdf(yc - m, K, nu)
            # log(nu - 2) ~ N(log 8, 1.5^2): weakly favours moderate tails.
            prior = _hyper_logprior(log_ls, log_os, log_noise, pc) - 0.5 * ((ex[1] - math.log(8.0)) / 1.5).square()
            return -(ll + prior - 0.5 * m.square())

        return f

    extra0 = torch.tensor([0.0, math.log(8.0)], dtype=Xc.dtype)
    kind, theta, _ = _fit_best(obj, lambda k, r: _init_theta(layout, r, Xc, extra0, gen), n_restarts, max_iter)
    log_ls, log_os, log_noise, ex = layout.split(theta)
    m, nu = ex[0], 2.0 + torch.exp(ex[1])
    with torch.no_grad():
        rc = yc - m
        mean_r, S, L, _ = _posterior(Xc, Xq, rc, log_ls, log_os, log_noise, kind)
        beta_c = rc @ torch.cholesky_solve(rc.unsqueeze(-1), L).squeeze(-1)
        nu_post = nu + P
        S_post = S * (nu + beta_c - 2.0) / (nu + P - 2.0)
        total, marginal = _mvt_logpdf(yq - m - mean_r, S_post, nu_post)
    return {"kernel": kind, "nu": float(nu), **_theta_info(layout, theta), **_parts_dict(total, marginal, None)}


def _gp_bayes_is(
    Xc: Tensor,
    yc: Tensor,
    Xq: Tensor,
    yq: Tensor,
    n_restarts: int,
    max_iter: int,
    gen: torch.Generator,
    pc: dict[str, float],
    n_draws: int = 64,
) -> dict:
    """Importance-sampled hyperparameter posterior around the MAP of the best kernel; mixture predictive."""
    P, d = Xc.shape
    layout = _Layout(d, 1)  # constant mean

    def neg_log_post(kind: str) -> Callable[[Tensor], Tensor]:
        def f(theta: Tensor) -> Tensor:
            log_ls, log_os, log_noise, ex = layout.split(theta)
            r = yc - ex[0]
            K = _cov(Xc, log_ls, log_os, log_noise, kind)
            L = torch.linalg.cholesky(K)
            a = torch.cholesky_solve(r.unsqueeze(-1), L).squeeze(-1)
            ll = -0.5 * (r @ a + 2 * torch.log(torch.diagonal(L)).sum() + P * _LOG_2PI)
            return -(ll + _hyper_logprior(log_ls, log_os, log_noise, pc) - 0.5 * ex[0].square())

        return f

    kind, theta_map, _ = _fit_best(
        neg_log_post, lambda k, r: _init_theta(layout, r, Xc, torch.zeros(1, dtype=Xc.dtype), gen), n_restarts, max_iter
    )
    f = neg_log_post(kind)
    H = torch.autograd.functional.hessian(f, theta_map)
    H = 0.5 * (H + H.T)
    evals, evecs = torch.linalg.eigh(H)
    evals = evals.clamp_min(1e-2)  # flat directions get a broad proposal
    cov = (evecs / evals) @ evecs.T
    # Multivariate t proposal (4 dof), 1.2x inflated: heavier tails than the posterior.
    df = 4.0
    Lp = torch.linalg.cholesky(cov * 1.44 + 1e-9 * torch.eye(layout.size, dtype=cov.dtype))
    z = torch.randn(n_draws, layout.size, generator=gen, dtype=cov.dtype)
    chi = torch.distributions.Chi2(torch.tensor(df, dtype=cov.dtype)).sample((n_draws,))
    draws = theta_map + (z @ Lp.T) / torch.sqrt(chi / df).unsqueeze(-1)
    draws[0] = theta_map
    k = layout.size
    log_q_const = (
        torch.lgamma(torch.tensor((df + k) / 2))
        - torch.lgamma(torch.tensor(df / 2))
        - torch.log(torch.diagonal(Lp)).sum()
    )
    log_w, totals, margs = [], [], []
    with torch.no_grad():
        for s in range(n_draws):
            th = draws[s]
            try:
                lp = -f(th)
                dev = torch.linalg.solve_triangular(Lp, (th - theta_map).unsqueeze(-1), upper=False).squeeze(-1)
                log_q = (
                    log_q_const
                    - 0.5 * k * math.log(df * math.pi)
                    - 0.5 * (df + k) * torch.log1p(dev.square().sum() / df)
                )
                log_ls, log_os, log_noise, ex = layout.split(th)
                mean_r, S, _, _ = _posterior(Xc, Xq, yc - ex[0], log_ls, log_os, log_noise, kind)
                total, _, marg_i = _gauss_parts(yq - ex[0] - mean_r, S)
            except RuntimeError:
                continue
            if not (torch.isfinite(lp) and torch.isfinite(total)):
                continue
            log_w.append(lp - log_q)
            totals.append(total)
            margs.append(marg_i)
    if not log_w:
        raise RuntimeError("every importance draw failed")
    lw = torch.stack(log_w)
    lw = lw - torch.logsumexp(lw, 0)
    ess = float(1.0 / lw.exp().square().sum())
    total = torch.logsumexp(lw + torch.stack(totals), 0)
    # Each query's marginal is the same mixture of its univariate predictives.
    marginal = torch.logsumexp(lw[:, None] + torch.stack(margs), 0).sum()
    return {"kernel": kind, "ess": ess, **_theta_info(layout, theta_map), **_parts_dict(total, marginal, None)}


def _theta_info(layout: _Layout, theta: Tensor) -> dict:
    """Fitted hyperparameters for the cache entry's info (standardized-y units)."""
    log_ls, log_os, log_noise, _ = layout.split(theta)
    return {
        "lengthscales": [float(v) for v in log_ls.exp()],
        "outputscale": float(log_os.exp()),
        "noise": float(log_noise.exp()) + _NOISE_FLOOR,
    }


def _parts_dict(total: Tensor, marginal: Tensor, S: Tensor | None) -> dict:
    return {"log_total": total, "log_marginal": marginal, "S": S}


_FITTERS = {"kriging_reml": _kriging_reml, "warped_gp": _warped_gp, "tprocess": _tprocess, "gp_bayes_is": _gp_bayes_is}


def fit_statistical_baseline(
    method: str,
    X_train: Tensor,
    y_train: Tensor,
    X_test: Tensor,
    y_test: Tensor,
    n_restarts: int = 3,
    max_iter: int = 200,
    seed: int = 0,
    prior_cfg: dict | None = None,
) -> dict:
    """Fit one STAT_METHODS baseline on the context and score the queries.

    Returns {"y_nll": {total, marginal, copula} per point in y units, "R": (N, N) float32
    or absent, "info": {...}}. Raises on failure (the caller records NaN rows).
    """
    if method not in _FITTERS:
        raise ValueError(f"unknown statistical baseline {method!r}; expected one of {STAT_METHODS}")
    Xc, Xq = X_train.double().cpu(), X_test.double().cpu()
    y_c, y_q = y_train.double().cpu(), y_test.double().cpu()
    mean = y_c.mean()
    # Centred, not rescaled: the hyperpriors are the classical rows', stated in the episode's y units.
    std = torch.ones((), dtype=torch.float64)
    yc, yq = y_c - mean, y_q - mean
    gen = torch.Generator().manual_seed(int(seed))
    fit = _FITTERS[method](Xc, yc, Xq, yq, n_restarts, max_iter, gen, _resolve_prior(prior_cfg))
    S = fit.pop("S")
    total, marginal = fit.pop("log_total"), fit.pop("log_marginal")
    out = _result(total, marginal, y_q.numel(), float(torch.log(std)), _corr(S) if S is not None else None)
    out["info"] = fit
    return out
