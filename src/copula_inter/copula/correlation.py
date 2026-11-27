"""Low-rank correlation parametrizations.

Each builder maps unconstrained outputs to R = U U^T + diag(D) with D > 0
(strictly positive definite) and returns a LowRankCorrelationFactor, which
provides dense(), log_det() and solve()/quad_form() in O(d r^2), and a dense
inverse().
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

_EPS = 1e-6


@dataclass
class LowRankCorrelationFactor:
    """R = U @ U^T + diag(D), exposed via Woodbury-identity operations.

    U: (B, d, r) low-rank interaction factor.
    D: (B, d)    strictly-positive diagonal ("idiosyncratic noise"), stored
       as a vector — never materialized as a (B, d, d) diagonal matrix
       except where the caller explicitly asks for the dense matrix.
    """

    U: Tensor
    D: Tensor

    def dense(self) -> Tensor:
        """Materialize R = U U^T + diag(D) as a dense (B, d, d) tensor."""
        R = torch.matmul(self.U, self.U.transpose(-1, -2))
        d = self.D.shape[-1]
        idx = torch.arange(d, device=self.D.device)
        R = R.clone()
        R[..., idx, idx] = R[..., idx, idx] + self.D
        return R

    def _capacitance_cholesky(self) -> Tensor:
        """Cholesky factor L of the r x r capacitance matrix
        M = I_r + U^T D^{-1} U, used by both log_det() and the Woodbury ops.
        """
        B, d, r = self.U.shape
        D_inv = self.D.reciprocal()  # (B, d)
        Ut_Dinv = self.U.transpose(-1, -2) * D_inv.unsqueeze(-2)  # (B, r, d)
        M = torch.matmul(Ut_Dinv, self.U)  # (B, r, r)
        eye_r = torch.eye(r, device=self.U.device, dtype=self.U.dtype)
        M = M + eye_r
        return torch.linalg.cholesky(M)  # (B, r, r)

    def log_det(self) -> Tensor:
        """log det(R) via the Matrix Determinant Lemma. O(d r^2)."""
        L_M = self._capacitance_cholesky()  # (B, r, r)
        log_det_M = 2.0 * L_M.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).log().sum(-1)
        log_det_D = self.D.clamp_min(1e-12).log().sum(-1)
        return log_det_M + log_det_D

    def solve(self, z: Tensor) -> Tensor:
        """Apply R^{-1} to z via the Woodbury identity. O(d r^2).

        R^{-1} z = D^{-1} z - D^{-1} U (I_r + U^T D^{-1} U)^{-1} U^T D^{-1} z

        z: (B, d) — batch dims must match self.U/self.D.
        """
        D_inv = self.D.reciprocal()
        D_inv_z = D_inv * z  # (B, d)
        L_M = self._capacitance_cholesky()  # (B, r, r)
        Ut_Dinv_z = torch.matmul(self.U.transpose(-1, -2), D_inv_z.unsqueeze(-1))  # (B, r, 1)
        tmp = torch.linalg.solve_triangular(L_M, Ut_Dinv_z, upper=False)
        v = torch.linalg.solve_triangular(L_M.transpose(-1, -2), tmp, upper=True)  # (B, r, 1)
        correction = torch.matmul(self.U, v).squeeze(-1)  # (B, d)
        correction = D_inv * correction
        return D_inv_z - correction

    def quad_form(self, z: Tensor) -> Tensor:
        """z^T R^{-1} z, per batch element. O(d r^2)."""
        return (z * self.solve(z)).sum(-1)

    def inverse(self) -> Tensor:
        """Dense (B, d, d) precision matrix R^{-1} via the Woodbury identity.

        R^{-1} = D^{-1} - D^{-1} U (I_r + U^T D^{-1} U)^{-1} U^T D^{-1}

        See module docstring: materializing this dense (d, d) tensor costs
        O(d^2 r), not O(d r^2) — the low-rank complexity bound applies to
        solve()/log_det(), which never form this dense matrix.
        """
        B, d, r = self.U.shape
        D_inv = self.D.reciprocal()  # (B, d)
        L_M = self._capacitance_cholesky()  # (B, r, r)
        M_inv = torch.cholesky_inverse(L_M)  # (B, r, r)

        Dinv_U = self.U * D_inv.unsqueeze(-1)  # (B, d, r) == D^{-1} U
        correction = torch.matmul(Dinv_U, torch.matmul(M_inv, Dinv_U.transpose(-1, -2)))  # (B, d, d)

        idx = torch.arange(d, device=self.U.device)
        R_inv = -correction
        R_inv[..., idx, idx] = R_inv[..., idx, idx] + D_inv
        return R_inv


def _mixture_log_tail(t: Tensor, means: Tensor, log_weights: Tensor, upper: bool) -> Tensor:
    """log P(T_i <= t_i), or log P(T_i > t_i) if upper, for T_i ~ sum_k pi_k N(mu_ki, 1).

    t (B, N), means (B, K, N), log_weights (B, K).
    """
    x = t.unsqueeze(1) - means
    return torch.logsumexp(log_weights.unsqueeze(-1) + torch.special.log_ndtr(-x if upper else x), dim=1)


def _mixture_log_pdf(t: Tensor, means: Tensor, log_weights: Tensor) -> Tensor:
    """log g_i(t_i) of the unit-variance marginal mixture, without the -log(2 pi)/2 constant."""
    x = t.unsqueeze(1) - means
    return torch.logsumexp(log_weights.unsqueeze(-1) - 0.5 * x.square(), dim=1)


def mixture_latent(z: Tensor, means: Tensor, logits: Tensor, iterations: int = 64) -> Tensor:
    """Latent t with F_i(t_i) = Phi(z_i), where F_i is the marginal CDF of sum_k pi_k N(mu_ki, 1).

    Computed in float64 by bisection in log-tail space (accurate for |z| up to ~35),
    then one Newton step that carries the implicit gradient
    dt/dtheta = -(dF_i/dtheta) / g_i(t) to the means and logits. z (B, N) holds
    standard-normal scores Phi^{-1}(u); means (B, K, N); logits (B, K).
    """
    z = z.double()
    means = means.double()
    log_weights = logits.double().log_softmax(dim=-1)
    upper = z > 0
    # Compare the smaller tail: log F(t) vs log Phi(z) below the median, log(1 - F(t)) vs log Phi(-z) above.
    target = torch.special.log_ndtr(torch.where(upper, -z, z))

    def gap(t: Tensor, m: Tensor, lw: Tensor) -> Tensor:
        lower_tail = _mixture_log_tail(t, m, lw, upper=False)
        upper_tail = _mixture_log_tail(t, m, lw, upper=True)
        # Increasing in t in both branches.
        return torch.where(upper, target - upper_tail, lower_tail - target)

    with torch.no_grad():
        m0, lw0 = means.detach(), log_weights.detach()
        # Phi(t - max mu) <= F(t) <= Phi(t - min mu) brackets the root in [z + min mu, z + max mu].
        lo = z + m0.min(dim=1).values
        hi = z + m0.max(dim=1).values
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            below = gap(mid, m0, lw0) < 0
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        t0 = 0.5 * (lo + hi)
        # d gap / dt = g(t) / F(t) below the median, g(t) / (1 - F(t)) above.
        tail = torch.where(
            upper, _mixture_log_tail(t0, m0, lw0, upper=True), _mixture_log_tail(t0, m0, lw0, upper=False)
        )
        slope = (_mixture_log_pdf(t0, m0, lw0) - 0.5 * math.log(2 * math.pi) - tail).exp()
    return t0 - gap(t0, means, log_weights) / slope


def mixture_normal_scores(t: Tensor, means: Tensor, logits: Tensor) -> Tensor:
    """Phi^{-1}(F_i(t_i)): the inverse of mixture_latent, computed from the smaller tail."""
    t, means = t.double(), means.double()
    log_weights = logits.double().log_softmax(dim=-1)
    lower_tail = _mixture_log_tail(t, means, log_weights, upper=False)
    upper_tail = _mixture_log_tail(t, means, log_weights, upper=True)
    return torch.where(
        lower_tail < math.log(0.5), torch.special.ndtri(lower_tail.exp()), -torch.special.ndtri(upper_tail.exp())
    )


@dataclass
class GaussianCopulaMixture:
    """Normalized factors U (B, K, N, r), D (B, K, N), logits (B, K) and optional means M (B, K, N).

    Component k is N(M_k, R_k) with R_k = U_k U_k^T + diag(D_k) a correlation
    matrix. Without means every component has N(0, 1) marginals, so latent
    scores are z = Phi^{-1}(u). With means, the copula is that of the Gaussian
    mixture: latent t_i = F_i^{-1}(u_i) for the marginal mixture CDF F_i, and
    c(u) = g(t) / prod_i g_i(t_i).
    """

    U: Tensor
    D: Tensor
    logits: Tensor
    M: Tensor | None = None

    @property
    def weights(self) -> Tensor:
        return self.logits.softmax(dim=-1)

    def select(self, episodes: slice = slice(None), queries: Tensor | slice = slice(None)) -> GaussianCopulaMixture:
        return GaussianCopulaMixture(
            self.U[episodes][:, :, queries],
            self.D[episodes][:, :, queries],
            self.logits[episodes],
            None if self.M is None else self.M[episodes][:, :, queries],
        )

    def component(self, k: int) -> LowRankCorrelationFactor:
        return LowRankCorrelationFactor(self.U[:, k], self.D[:, k])

    def correlation_summary(self) -> Tensor:
        """Latent correlation E[R_k] for plots and second-moment diagnostics."""
        weights = self.weights
        weighted = self.U * weights.sqrt()[..., None, None]
        combined = weighted.transpose(1, 2).flatten(start_dim=2)
        return LowRankCorrelationFactor(combined, (weights.unsqueeze(-1) * self.D).sum(dim=1)).dense()

    def dense(self) -> Tensor:
        """Weighted correlation summary, as used by training diagnostics."""
        return self.correlation_summary()

    def sample(
        self, n_samples: int, generator: torch.Generator | None = None, point_noise: Tensor | None = None
    ) -> Tensor:
        """Draw normal scores Phi^{-1}(u) (S, B, N) with one component per trajectory.

        point_noise optionally supplies independent standard normals (S, B, N)
        for paired Monte Carlo comparisons. Without means the latent draw is
        already a normal score. With means, the latent draw t ~ N(M_k, R_k) is
        mapped through the marginal mixture CDF, so callers keep applying Phi.
        """
        b, k, n, rank = self.U.shape
        if n_samples == 0:
            return self.U.new_empty((0, b, n))

        device, dtype = self.U.device, self.U.dtype
        if k == 1:
            choices = None
        else:
            choices = torch.multinomial(self.weights, n_samples, replacement=True, generator=generator).T
        shared = torch.randn(n_samples, b, rank, device=device, dtype=dtype, generator=generator)
        if point_noise is None:
            point_noise = torch.randn(n_samples, b, n, device=device, dtype=dtype, generator=generator)
        if choices is None:
            # One component: a constant mean shift does not change the copula.
            return torch.einsum("sbr,bnr->sbn", shared, self.U[:, 0]) + self.D[:, 0].sqrt() * point_noise

        latent = torch.einsum("sbr,bknr->sbkn", shared, self.U) + self.D.sqrt() * point_noise.unsqueeze(2)
        if self.M is not None:
            latent = latent + self.M
        latent = latent.gather(2, choices[..., None, None].expand(-1, -1, 1, n)).squeeze(2)
        if self.M is None:
            return latent
        scores = mixture_normal_scores(
            latent.reshape(n_samples * b, n),
            self.M.repeat(n_samples, 1, 1),
            self.logits.repeat(n_samples, 1),
        )
        return scores.reshape(n_samples, b, n).to(dtype)


def covnorm_correlation(W: Tensor, v: Tensor, eps: float = _EPS) -> LowRankCorrelationFactor:
    """CovNorm: raw W W^T + softplus diagonal, normalized to unit diagonal.

    W: (B, d, r) unconstrained.
    v: (B, d)    unconstrained; softplus(v) + eps sits on the diagonal.

    D_diag = softplus(v) + eps
    C = W W^T + diag(D_diag)
    S = diag(C)^{-1/2}
    R = S C S  =>  effective U = S W,  effective D = S^2 * D_diag
    """
    D_diag = F.softplus(v) + eps  # (B, d) > 0
    C_diag = (W * W).sum(-1) + D_diag  # diag(W W^T + diag(D_diag)), (B, d)
    S = C_diag.clamp_min(eps).rsqrt()  # (B, d)

    U = W * S.unsqueeze(-1)  # S W  (row-scaling, since S is diagonal)
    D = S * S * D_diag  # S^2 * D_diag  (diagonal-diagonal product commutes)
    return LowRankCorrelationFactor(U=U, D=D)


def cossim_correlation(V: Tensor, g: Tensor, eps: float = _EPS) -> LowRankCorrelationFactor:
    """CosSim: unit-sphere row directions, scaled by a sigmoid gate.

    V: (B, d, r) unconstrained.
    g: (B, d)    unconstrained gate; s_i = sigmoid(g_i) * sqrt(1 - eps).

    U_i = s_i * V_i / (||V_i|| + eps)
    D_ii = 1 - s_i^2   (analytic; strictly positive since s_i < sqrt(1-eps))
    """
    V_norm = V.norm(dim=-1, keepdim=True)  # (B, d, 1)
    V_hat = V / (V_norm + eps)  # (B, d, r), unit rows (up to eps)

    s = torch.sigmoid(g) * (1.0 - eps) ** 0.5  # (B, d), strictly < 1
    U = V_hat * s.unsqueeze(-1)
    D = 1.0 - s * s  # (B, d), strictly > 0
    return LowRankCorrelationFactor(U=U, D=D)


def tanhnorm_correlation(W: Tensor, eps: float = _EPS) -> LowRankCorrelationFactor:
    """TanhNorm: clamp each row's magnitude through tanh, keep its direction.

    W: (B, d, r) unconstrained.

    n_i = ||W_i||
    U_i = (tanh(n_i) * sqrt(1 - eps)) * W_i / (n_i + eps)
    D_ii = 1 - ||U_i||^2   (analytic; strictly positive since ||U_i|| < 1)
    """
    n = W.norm(dim=-1, keepdim=True)  # (B, d, 1)
    scale = torch.tanh(n) * (1.0 - eps) ** 0.5  # (B, d, 1), in [0, sqrt(1-eps))
    U = scale * W / (n + eps)  # (B, d, r)
    D = 1.0 - (U * U).sum(-1)  # (B, d), strictly > 0
    return LowRankCorrelationFactor(U=U, D=D)


def sparse_covnorm_correlation(W: Tensor, v: Tensor, lam_raw: Tensor, eps: float = _EPS) -> LowRankCorrelationFactor:
    """SparseCovNorm: CovNorm with a soft-thresholded (sparsified) W.

    W: (B, d, r) unconstrained.
    v: (B, d)    unconstrained diagonal-variance logits.
    lam_raw: (B,) or (1,) unconstrained threshold; softplus(lam_raw) >= 0
             is broadcast against W before soft-thresholding.

    W_tilde = sign(W) * relu(|W| - softplus(lam_raw))
    D_diag  = softplus(v) + eps
    C = W_tilde W_tilde^T + diag(D_diag)
    S = diag(C)^{-1/2}  =>  U = S W_tilde,  D = S^2 * D_diag
    """
    lam = F.softplus(lam_raw)  # (B,) or (1,), >= 0
    while lam.dim() < W.dim() - 1:
        lam = lam.unsqueeze(-1)
    lam = lam.unsqueeze(-1)  # broadcastable against (B, d, r)
    W_tilde = torch.sign(W) * F.relu(W.abs() - lam)

    D_diag = F.softplus(v) + eps
    C_diag = (W_tilde * W_tilde).sum(-1) + D_diag
    S = C_diag.clamp_min(eps).rsqrt()

    U = W_tilde * S.unsqueeze(-1)
    D = S * S * D_diag
    return LowRankCorrelationFactor(U=U, D=D)
