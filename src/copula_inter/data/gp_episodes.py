"""GP episode generation for the inter-instance copula.

Each episode samples a GP kernel and its hyperparameters, draws P + N points,
normalizes features over all P + N, samples targets jointly from the GP, and
returns the prior correlation R_star at the test points plus the PIT
inputs (z_train, z_test, log_pdf_test).

Kernels and their priors live in gp_kernels, the per-call prior sampling
(feature count, kernel choice, composition chains, mean function) in
kernel_sampling, and the feature warps in feature_transforms and
structural_warps.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import random
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional

import gpytorch
import torch
from gpytorch.utils.cholesky import psd_safe_cholesky
from gpytorch.utils.errors import NanError, NotPSDError
from torch import Tensor

from copula_inter.backend_registry import GENERIC_MARGINAL_BACKENDS, batched_pit
from copula_inter.copula.loss import _safe_cholesky
from copula_inter.data.contracts import assemble_episodes
from copula_inter.data.feature_transforms import (
    apply_kernel_hidden_warp,
    apply_mlp_feature_mixing,
    tabiclv2_warp_features,
)
from copula_inter.data.gp_kernels import (
    _build_likelihood,
    _kernel_needs_scalar_input,
    _parse_composite,
    _sample_episode_kernel,
)
from copula_inter.data.kernel_sampling import (
    _build_kernel_chain,
    _resolve_kernel_name,
    _sample_active_dims,
    _sample_d_features,
    _sample_kernel_chain_structure,
    _sample_mean_module,
    _tabicl_mix_prob_for_kernel,
)
from copula_inter.data.scm_prior import (
    GP_EPISODE_PRIOR_CODE,
    MEAN_FAMILY_SCM,
    ScmResidualSettings,
    reject_unpredictable_queries,
    sample_amplitudes,
    sample_scm_tables,
    sample_v2_num_features,
    sample_v2_train_test_sizes,
    validate_scm_settings,
)
from copula_inter.data.structural_warps import apply_structural_feature_warp
from copula_inter.rng import seed_everything
from copula_inter.type_aliases import Device, HasDataConfig

if TYPE_CHECKING:
    from copula_inter.marginal.pit import TabICLLike

# Force exact Cholesky solves for every covariance up to this size (gpytorch uses CG above max_cholesky_size).
_MAX_CHOLESKY = 8192
logger = logging.getLogger(__name__)


# Kernel construction: _sample_episode_kernel samples B episodes' kernels;
# build_kernel_fn rebuilds a kernel from concrete saved hyperparameters.


# Kernel registry: named free functions that evaluate build_kernel_fn.
# Hyperparameters are assigned in place, so these do not backpropagate into them.


def gp_posterior(
    x_train: Tensor,
    y_train: Tensor,
    x_test: Tensor,
    kernel_fn: Callable[[Tensor, Tensor], Tensor],
    noise: float,
    *,
    latent: bool = True,
    return_factors: bool = False,
) -> tuple:
    """Analytical GP posterior at the test points.

    Args:
        latent: posterior over f* (K_ss without noise) instead of noisy y*.
        return_factors: also return (L_ff, alpha).

    Returns:
        mu_star (N,), Sigma_star (N, N), and, if return_factors, L_ff (P, P) and
        alpha = K_ff^{-1} y_train (P,).
    """
    P, N = x_train.shape[0], x_test.shape[0]

    K_ff = kernel_fn(x_train, x_train) + noise * torch.eye(P, device=x_train.device)
    K_sf = kernel_fn(x_test, x_train)  # (N, P)
    K_ss = kernel_fn(x_test, x_test)
    if not latent:
        K_ss = K_ss + noise * torch.eye(N, device=x_test.device)

    L_ff = _safe_cholesky(K_ff, max_attempts=12)
    alpha = torch.cholesky_solve(y_train.unsqueeze(-1), L_ff).squeeze(-1)  # (P,)

    mu_star = K_sf @ alpha  # (N,)

    V = torch.linalg.solve_triangular(L_ff, K_sf.T, upper=False)  # (P, N)
    Sigma_star = K_ss - V.T @ V  # (N, N)
    Sigma_star = 0.5 * (Sigma_star + Sigma_star.T)
    if return_factors:
        return mu_star, Sigma_star, L_ff, alpha
    return mu_star, Sigma_star


def sigma_to_correlation(Sigma: Tensor) -> tuple[Tensor, Tensor]:
    """Convert a covariance matrix to (correlation matrix, marginal std)."""
    sigma = Sigma.diagonal().clamp(min=1e-10).sqrt()  # (N,)
    D_inv = torch.diag(1.0 / sigma)
    R = D_inv @ Sigma @ D_inv
    # Renormalize with the original sigma to remove float32 drift symmetrically.
    d = R.diagonal().clamp(min=1e-10).sqrt()
    R = R / (d.unsqueeze(0) * d.unsqueeze(1))
    return R, sigma


@torch.no_grad()
def generate_gp_task(cfg: HasDataConfig) -> Dict[str, Tensor]:
    """Generate one GP episode: generate_gp_batch(cfg, 1, "cpu", return_kernel_metadata=True)[0].

    Keys: x_norm_train, y_train, x_norm_test, y_test, z_train, z_test,
    log_pdf_test, R_star, Sigma_star, mu_star, sigma_star, n_train, n_test, the
    kernel hyperparameters, kernel_feature_indices, and the unsaved _L_ff/_alpha
    Cholesky factors.
    """
    return generate_gp_batch(cfg, 1, "cpu", return_kernel_metadata=True)[0]


def _gathered_psd_safe_cholesky(K: Tensor, label: str, max_tries: int = 6) -> tuple[Tensor, Tensor]:
    """Batched Cholesky (B, N, N) -> (L, failed).

    One cholesky_ex on the whole batch, then gpytorch's psd_safe_cholesky
    (escalating jitter) only on the episodes that failed. Episodes that are NaN or
    still not PSD at maximum jitter get an identity L and failed=True, and the
    discard rate is logged.
    """
    L, info = torch.linalg.cholesky_ex(K)
    failed = info.ne(0)
    if not failed.any():
        return L, failed
    idx = failed.nonzero(as_tuple=True)[0]
    eye = torch.eye(K.shape[-1], device=K.device, dtype=K.dtype)
    try:
        L[idx] = psd_safe_cholesky(K[idx], max_tries=max_tries)
        return L, torch.zeros_like(failed)
    except (NotPSDError, NanError):
        jitter0 = gpytorch.settings.cholesky_jitter.value(K.dtype)
        max_jitter = jitter0 * (10 ** (max_tries - 1))
        K_boosted = K[idx] + max_jitter * eye
        nan_mask = torch.isnan(K_boosted).any(dim=-1).any(dim=-1)
        if nan_mask.any():
            K_boosted = K_boosted.clone()
            K_boosted[nan_mask] = eye
        L_sub, info_sub = torch.linalg.cholesky_ex(K_boosted)
        L[idx] = L_sub
        still_failed = torch.zeros_like(failed)
        still_failed[idx] = info_sub.ne(0) | nan_mask
        warnings.warn(
            f"{label}: {int(still_failed.sum())}/{K.shape[0]} episodes fell back "
            f"to an identity Cholesky factor (unrecoverable even at jitter="
            f"{max_jitter:.1e}, or had NaN entries) and will be discarded.",
            RuntimeWarning,
        )
        L[still_failed] = eye.unsqueeze(0).expand_as(L[still_failed])
        return L, still_failed


def _batched_cholesky(K: Tensor) -> tuple[Tensor, Tensor]:
    """Cholesky of K_ff for the LOO PIT; see _gathered_psd_safe_cholesky."""
    return _gathered_psd_safe_cholesky(K, label="_batched_cholesky (K_ff)")


def _psd_safe_batch(K: Tensor, max_tries: int = 6) -> tuple[Tensor, Tensor]:
    """Cholesky of K_all for sampling; see _gathered_psd_safe_cholesky.

    Episodes with NaN kernel entries are replaced by identity and marked failed.
    """
    nan_failed = torch.isnan(K).any(dim=-1).any(dim=-1)
    if nan_failed.any():
        eye = torch.eye(K.shape[-1], device=K.device, dtype=K.dtype)
        K = K.clone()
        K[nan_failed] = eye
        warnings.warn(
            f"_psd_safe_batch: {int(nan_failed.sum())}/{K.shape[0]} episodes had "
            f"NaN entries in K_all (kernel evaluation produced NaN) and will be "
            f"discarded.",
            RuntimeWarning,
        )
    L, failed = _gathered_psd_safe_cholesky(K, label="_psd_safe_batch (K_all)", max_tries=max_tries)
    return L, failed | nan_failed


# z_train corruption: optional robustness augmentation toward N(0, 1) noise.
DEFAULT_Z_CORRUPTION_RHO_BETA_A = 2.0
DEFAULT_Z_CORRUPTION_RHO_BETA_B = 3.0


def corrupt_z_train(z_train: Tensor, data_cfg: Any) -> Tensor:
    """Mix z_train with i.i.d. N(0, 1) noise per episode (cfg.data.z_train_corruption_*).

        z = sqrt(rho) * z_train + sqrt(1 - rho) * eps,   rho ~ Beta(a, b)

    applied to a fraction of episodes; a no-op unless z_train_corruption_enabled.

    Args:
        z_train: (B, P).
        data_cfg: cfg.data.

    Returns:
        (B, P) tensor.
    """
    # getattr so plain dataclass configs work too.
    if not bool(getattr(data_cfg, "z_train_corruption_enabled", False)):
        return z_train

    prob = float(getattr(data_cfg, "z_train_corruption_prob", 0.5))
    if prob <= 0.0:
        return z_train

    beta_a = float(getattr(data_cfg, "z_train_corruption_rho_beta_a", DEFAULT_Z_CORRUPTION_RHO_BETA_A))
    beta_b = float(getattr(data_cfg, "z_train_corruption_rho_beta_b", DEFAULT_Z_CORRUPTION_RHO_BETA_B))

    B, P = z_train.shape
    device = z_train.device

    apply_ep = torch.rand(B, device=device) < prob  # (B,) which episodes get corrupted at all
    if not bool(apply_ep.any()):
        return z_train

    rho = torch.distributions.Beta(beta_a, beta_b).sample((B,)).to(device=device, dtype=z_train.dtype)
    noise = torch.randn(B, P, device=device, dtype=z_train.dtype)

    sqrt_rho = rho.clamp(0.0, 1.0).sqrt().unsqueeze(-1)
    sqrt_1m_rho = (1.0 - rho).clamp(0.0, 1.0).sqrt().unsqueeze(-1)
    z_blend = sqrt_rho * z_train + sqrt_1m_rho * noise

    return torch.where(apply_ep.unsqueeze(-1), z_blend, z_train)


def _max_batch_for_context(B: int, T: int, device: Device) -> int:
    """Largest episode batch that fits in free CUDA memory for context length T = P + N (<= B)."""
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return B
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # About 6 (B, T, T) float32 buffers are live at peak; budget half of free memory.
    bytes_per_episode = 6 * T * T * 4
    budget = 0.5 * free_bytes
    return max(1, min(B, int(budget // bytes_per_episode)))


def _evaluate_kernel_dense(kernel_obj: gpytorch.kernels.Kernel, x_norm: Tensor) -> Tensor:
    """Evaluate kernel_obj(x_norm) as a dense (B, T, T) tensor."""
    return kernel_obj(x_norm).to_dense()


@dataclass
class _CallShape:
    """Settings every episode of one generation call shares."""

    d: int
    kernel_name: str
    systematic: bool
    chain_names: List[str]
    chain_ops: List[str]
    P: int
    N: int
    P_C: int  # calibration-only points (tabicl_split), after train and test
    B: int
    kernel_cols: Optional[List[int]]  # None = every column

    @property
    def T(self) -> int:
        return self.P + self.N + self.P_C

    @property
    def k(self) -> int:
        return self.d if self.kernel_cols is None else len(self.kernel_cols)


def _sample_call_shape(
    cfg: HasDataConfig,
    B: int,
    device: Device,
    d_override: Optional[int],
    kernel_weights: Optional[Tensor],
    tabicl_split_calib_frac: float,
    pn_override: Optional[tuple[int, int]] = None,
) -> _CallShape:
    """Draw the call-shared kernel, feature count, (P, N) and active dims; cap B to fit memory.

    pn_override fixes (P, N) (SCM episodes take them from TabICLv2's prior) without drawing them.
    """
    # d_override pins d across generate_gp_batch's top-up calls.
    d = d_override if d_override is not None else _sample_d_features(cfg)

    # systematic_composition samples a chain instead of cfg.data.kernel(s).
    systematic = bool(getattr(cfg.data, "systematic_composition", False))
    chain_names: List[str] = []
    chain_ops: List[str] = []
    if systematic:
        chain_names, chain_ops, kernel_name = _sample_kernel_chain_structure(cfg, kernel_weights=kernel_weights)
    else:
        kernel_name = _resolve_kernel_name(cfg, kernel_weights=kernel_weights)
    if pn_override is not None:
        P, N = pn_override
    else:
        P = random.randint(cfg.data.P_min, cfg.data.P_max)
        N = random.randint(cfg.data.N_min, cfg.data.N_max)
    # Calibration-only points for tabicl_split_calib_frac > 0, placed after train and
    # test so the train/test sample does not depend on them.
    P_C = max(1, round(tabicl_split_calib_frac * P)) if tabicl_split_calib_frac > 0 else 0
    # Cap B so the (B, T, T) buffers fit in free memory.
    B = _max_batch_for_context(B, P + N + P_C, device)

    # periodic is capped to k=1 (the period is not identifiable in higher dimensions).
    kernel_cols: Optional[List[int]]
    if _kernel_needs_scalar_input(kernel_name) or "periodic" in kernel_name:
        kernel_cols = [random.randint(0, d - 1)]
    elif kernel_name == "dot_product":
        # dot_product uses every column.
        kernel_cols = None
    else:
        kernel_cols = _sample_active_dims(d, cfg)
    return _CallShape(d, kernel_name, systematic, chain_names, chain_ops, P, N, P_C, B, kernel_cols)


@dataclass
class _EpisodePriors:
    """Per-episode kernel, hyperparameters, noise and mean function (B independent draws)."""

    kernel_obj: gpytorch.kernels.Kernel
    params: Dict[str, Tensor]
    component_params: List[Dict[str, Tensor]]  # systematic chains only
    likelihood: gpytorch.likelihoods.GaussianLikelihood
    mean_module: gpytorch.means.Mean
    mean_params: Dict[str, Tensor]


def _sample_episode_priors(cfg: HasDataConfig, shape: _CallShape, device: Device) -> _EpisodePriors:
    """Draw every episode's kernel hyperparameters, noise and mean function."""
    B = shape.B
    component_params: List[Dict[str, Tensor]] = []
    if shape.systematic:
        kernel_obj, component_params, outer_sign_params = _build_kernel_chain(
            cfg,
            shape.chain_names,
            shape.chain_ops,
            shape.k,
            B,
            device,
            active_dims=shape.kernel_cols,
            d_total=shape.d,
        )
        # Chains fill the flat schema with 0.0 (per-component values are in
        # component_params); outer sign-modulation params stay in the flat schema.
        params = {
            key: torch.zeros(B, device=device)
            for key in (
                "l",
                "alpha2",
                "period",
                "rq_alpha",
                "power",
                "l_b",
                "alpha2_b",
                "period_b",
                "rq_alpha_b",
                "power_b",
            )
        }
        params.update(outer_sign_params)
    else:
        kernel_obj, params = _sample_episode_kernel(
            cfg, shape.kernel_name, shape.k, B, device, active_dims=shape.kernel_cols, d_total=shape.d
        )
    likelihood = _build_likelihood(cfg, shape.kernel_name, B, device)
    mean_module, mean_params = _sample_mean_module(cfg, shape.d, B, device)
    return _EpisodePriors(kernel_obj, params, component_params, likelihood, mean_module, mean_params)


@dataclass
class _Features:
    x_norm: Tensor  # (B, T, d) model-visible, z-scored per episode
    x_kernel: Tensor  # (B, T, d) what the kernel and mean see (hidden warp of x_norm)
    mlp_mixed: Optional[Tensor]  # (B,) gates, only with kernel metadata
    kernel_hidden_applied: Optional[Tensor]


SPLIT_MODES = ("random", "block", "halfspace", "axis")


def split_mode_probs(cfg: HasDataConfig) -> Optional[Tensor]:
    """data.split_mode_probs as a normalized SPLIT_MODES-ordered tensor, or None when only random."""
    raw = getattr(cfg.data, "split_mode_probs", None)
    if raw is None:
        return None
    get = raw.get if hasattr(raw, "get") else lambda k, d: getattr(raw, k, d)
    unknown = set(raw.keys()) - set(SPLIT_MODES) if hasattr(raw, "keys") else set()
    if unknown:
        raise ValueError(f"data.split_mode_probs has unknown modes {sorted(unknown)}; expected {SPLIT_MODES}.")
    w = torch.tensor([float(get(m, 0.0) or 0.0) for m in SPLIT_MODES], dtype=torch.float64)
    if bool((w < 0).any()) or float(w.sum()) <= 0:
        raise ValueError(
            f"data.split_mode_probs={dict(zip(SPLIT_MODES, w.tolist()))} must be >= 0 with a positive sum."
        )
    if float(w[1:].sum()) == 0.0:
        return None
    return w / w.sum()


def _split_order(x: Tensor, P: int, N: int, cols: Optional[List[int]], probs: Tensor) -> tuple[Tensor, Tensor]:
    """Per-episode row order (B, T) whose first P rows are the context and next N the queries.

    Each episode draws a mode from SPLIT_MODES with probs, on its first P + N rows of x (the
    kernel's view, restricted to cols); later (calibration) rows keep their place:
      random    a uniform split (the exchangeable default);
      block     the N rows nearest to a random anchor row are the queries (a hole in the context);
      halfspace the N rows furthest along a random unit direction (extrapolation past a hyperplane);
      axis      the same along one random column (a time- or coordinate-like cutoff).
    The order depends on x only, never on y, so the GP posterior given x stays the oracle.
    Returns (order, mode index per episode); context and query rows are shuffled within each set.
    """
    B, T, _ = x.shape
    M = P + N
    xs = x[:, :M] if cols is None else x[:, :M][..., cols]
    dev = x.device
    modes = torch.multinomial(probs.to(dev, torch.float64), B, replacement=True)
    score = torch.rand(B, M, device=dev, dtype=xs.dtype)  # random: any N rows
    anchor = xs[torch.arange(B, device=dev), torch.randint(M, (B,), device=dev)]  # (B, d')
    block = -(xs - anchor[:, None]).square().sum(-1)  # nearest to the anchor first
    u = torch.randn(B, xs.shape[-1], device=dev, dtype=xs.dtype)
    halfspace = (xs * (u / u.norm(dim=-1, keepdim=True).clamp(min=1e-12))[:, None]).sum(-1)
    col = torch.randint(xs.shape[-1], (B,), device=dev)
    axis = xs.gather(2, col.view(B, 1, 1).expand(B, M, 1)).squeeze(-1)
    for m, s in ((1, block), (2, halfspace), (3, axis)):
        score = torch.where((modes == m)[:, None], s, score)
    queries = score.topk(N, dim=1).indices  # (B, N)
    is_query = torch.zeros(B, M, dtype=torch.bool, device=dev).scatter_(1, queries, True)
    jitter = torch.rand(B, M, device=dev)
    # Context first (key in [0, 1)), queries after (key in [1, 2)), each set in random order.
    head = (jitter + is_query.to(jitter.dtype)).argsort(dim=1)
    tail = torch.arange(M, T, device=dev).expand(B, T - M)
    return torch.cat([head, tail], dim=1), modes


def _reorder_rows(t: Tensor, order: Tensor) -> Tensor:
    """t (B, T, ...) with its rows in order (B, T)."""
    index = order.view(*order.shape, *([1] * (t.dim() - 2))).expand(*order.shape, *t.shape[2:])
    return t.gather(1, index)


def _sample_features(
    cfg: HasDataConfig,
    shape: _CallShape,
    device: Device,
    with_gates: bool,
    *,
    x_base: Optional[Tensor] = None,
    apply_warps: bool = True,
) -> _Features:
    """Features (B, T, d) ~ N(0, 1), warped and normalised per episode, plus the kernel's hidden view.

    x_base replaces the N(0, 1) draw (the SCM prior's tables); apply_warps=False skips the
    TabICLv2, structural and MLP warps on it. The hidden kernel warp always applies.
    """
    x_raw = torch.randn(shape.B, shape.T, shape.d, device=device) if x_base is None else x_base
    mlp_mixed = kernel_hidden_applied = None
    if apply_warps:
        x_raw = tabiclv2_warp_features(x_raw)
        x_raw = apply_structural_feature_warp(x_raw, cfg, device)
        if with_gates:
            x_raw, mlp_mixed = apply_mlp_feature_mixing(x_raw, cfg, device, return_gate=True)
        else:
            x_raw = apply_mlp_feature_mixing(x_raw, cfg, device)
    elif with_gates:
        mlp_mixed = torch.zeros(shape.B, dtype=torch.bool, device=device)
    x_norm = (x_raw - x_raw.mean(1, keepdim=True)) / x_raw.std(1, keepdim=True).clamp(min=1e-8)

    # The kernel and mean are evaluated on x_kernel, a hidden transform of x_norm
    # (identity unless kernel_hidden_enabled); the model sees x_norm.
    if with_gates:
        x_kernel, kernel_hidden_applied = apply_kernel_hidden_warp(x_norm, cfg, device, return_gate=True)
    else:
        x_kernel = apply_kernel_hidden_warp(x_norm, cfg, device)
    return _Features(x_norm, x_kernel, mlp_mixed, kernel_hidden_applied)


@dataclass
class _GPDraw:
    """One joint GP sample per episode and its exact (analytic) oracle and PIT."""

    x_norm_train: Tensor  # (B, P, d)
    x_norm_test: Tensor  # (B, N, d)
    x_norm_calib: Tensor  # (B, P_C, d), tabicl_split PIT context only
    x_kernel_train: Tensor  # oracle-only, never returned
    x_kernel_test: Tensor
    y_train: Tensor  # (B, P)
    y_test: Tensor  # (B, N)
    y_calib: Tensor  # (B, P_C)
    L_ff: Tensor  # (B, P, P) Cholesky of the training covariance
    alpha: Tensor  # (B, P) K_ff^{-1} (y_train - mean_train)
    mu_star: Tensor  # (B, N) prior mean at the test points
    sigma_star: Tensor  # (B, N) prior std
    R_star: Tensor  # (B, N, N) prior correlation
    R_prior: Tensor  # (B, N, N) same as R_star, kept for the schema
    Sigma_full: Tensor  # (B, N, N) R_star rescaled by sigma_star
    z_train: Tensor  # (B, P) exact LOO PIT
    z_test: Tensor  # (B, N) exact posterior PIT
    log_pdf_test: Tensor  # (B, N)
    discard: Tensor  # (B,) bool, Cholesky failures
    # SCM + GP residual prior only (None otherwise): the known mean m of the P train and N
    # test rows (B, P + N), the factor c (B,) applied to the kernel, so K_all = c K + sigma_n^2 I,
    # and the kernel's unscaled mean prior variance mean_i K_ii over the T rows (B,).
    mean_all: Optional[Tensor] = None
    kernel_scale: Optional[Tensor] = None
    kernel_diag_mean: Optional[Tensor] = None
    copula_information: Optional[Tensor] = None  # (B,) oracle nats per query


@dataclass
class _ResidualMean:
    """A known per-row mean and the kernel's factor, replacing the mean function (SCM + GP residual prior).

    K_all = kernel_factor * K + sigma_n^2 I: the kernel keeps its own output scale, kernel_factor
    is 1 (or 0 for an i.i.d. TabICLv2 episode).
    """

    mean: Tensor  # (B, T) a_g * g~
    kernel_factor: Tensor  # (B,)


def _draw_gp(
    cfg: HasDataConfig,
    shape: _CallShape,
    priors: _EpisodePriors,
    feats: _Features,
    device: Device,
    residual: Optional[_ResidualMean] = None,
    *,
    measure_copula_information: bool = False,
) -> Optional[_GPDraw]:
    """Sample y jointly from each episode's GP; None when kernel evaluation fails for the whole batch.

    With residual the mean is residual.mean instead of priors.mean_module(x_kernel), and the
    kernel is scaled by residual.kernel_factor. Every oracle formula below then holds with
    the known mean vector in place of the mean function.
    """
    B, P, N, T = shape.B, shape.P, shape.N, shape.T
    x_norm, x_kernel = feats.x_norm, feats.x_kernel
    likelihood, mean_module = priors.likelihood, priors.mean_module

    # Joint prior covariance (B, T, T): dense kernel + nugget on the diagonal. Only
    # kernel evaluation can raise; factorization happens per episode in
    # _psd_safe_batch.
    with gpytorch.settings.max_cholesky_size(_MAX_CHOLESKY):
        try:
            K_full_dense = _evaluate_kernel_dense(priors.kernel_obj, x_kernel)  # (B, T, T), no nugget yet
        except (NotPSDError, torch.linalg.LinAlgError):
            warnings.warn(
                f"_generate_gp_batch_raw: kernel evaluation for this "
                f"{B}-episode batch (kernel={shape.kernel_name!r}) raised NotPSDError "
                f"or LinAlgError; discarding the whole batch and resampling.",
                RuntimeWarning,
            )
            return None
    kernel_scale: Optional[Tensor] = None
    diag_mean: Optional[Tensor] = None
    if residual is not None:
        diag_mean = K_full_dense.diagonal(dim1=1, dim2=2).mean(-1).clamp(min=1e-12)  # (B,)
        kernel_scale = residual.kernel_factor.to(K_full_dense.dtype)
        K_full_dense = K_full_dense * kernel_scale.reshape(B, 1, 1)
    nugget_eye = torch.eye(T, device=device, dtype=K_full_dense.dtype).expand(B, T, T)
    K_all_raw = K_full_dense + likelihood.noise.reshape(B, 1, 1) * nugget_eye

    # K_all = L_all L_all^T from a PSD-repaired Cholesky, so the sample y_all and the
    # reported covariances come from the same PSD matrix.
    L_all, failed_all = _psd_safe_batch(K_all_raw)
    copula_information = None
    if measure_copula_information:
        # The query diagonal block of the joint Cholesky is already the conditional
        # Cholesky. Rescale its rows to unit marginal variance to get log det R_post.
        L_query = L_all[:, P : P + N, P : P + N]
        log_sd = 0.5 * L_query.square().sum(dim=-1).double().log()
        log_chol_diag = L_query.diagonal(dim1=-2, dim2=-1).double().log()
        copula_information = (log_sd - log_chol_diag).mean(dim=-1).clamp_min(0.0)
    K_all = L_all @ L_all.mT  # (B, T, T), PSD by construction
    y_all = (L_all @ torch.randn(B, T, 1, device=device)).squeeze(-1)  # zero-mean GP sample

    x_kernel_train = x_kernel[:, :P]
    x_kernel_test = x_kernel[:, P : P + N]
    if residual is None:
        # Add the mean function (evaluated on x_kernel).
        y_all = y_all + mean_module(x_kernel)
        mean_train = mean_module(x_kernel_train)  # (B, P)
        mean_test = mean_module(x_kernel_test)  # (B, N)
    else:
        mean_all = residual.mean.to(y_all.dtype)
        y_all = y_all + mean_all
        mean_train = mean_all[:, :P]
        mean_test = mean_all[:, P : P + N]
    y_train = y_all[:, :P]
    y_test = y_all[:, P : P + N]

    # --- Sub-matrices of K_all (nugget already on diagonal) ---
    K_ff = K_all[:, :P, :P]  # (B, P, P) -- P_C never enters K_ff/LOO/oracle
    K_ss = K_all[:, P : P + N, P : P + N]  # (B, N, N)

    # LOO PIT needs L_ff and alpha = K_ff^{-1} (y_train - mean_train).
    L_ff, failed_ff = _batched_cholesky(K_ff)
    alpha = torch.cholesky_solve((y_train - mean_train).unsqueeze(-1), L_ff).squeeze(-1)  # (B, P)

    oracle_mode = getattr(cfg.data, "oracle_mode", "prior")
    if oracle_mode == "prior":
        # Prior oracle: R_star is the prior correlation of the test block of K_all.
        # The copula target is the posterior correlation R_post (see z_test below).
        mu_star = mean_test
        Sigma_star = K_ss
    else:
        raise ValueError(f"Unknown data.oracle_mode '{oracle_mode}'; only 'prior' is supported.")
    Sigma_star = 0.5 * (Sigma_star + Sigma_star.permute(0, 2, 1))

    # sigma_to_correlation (batched)
    var_diag = Sigma_star.diagonal(dim1=1, dim2=2).clamp(min=1e-10)  # (B, N)
    sigma_star = var_diag.sqrt()
    inv_s = var_diag.rsqrt()
    R_star = Sigma_star * inv_s.unsqueeze(1) * inv_s.unsqueeze(2)  # (B, N, N)
    d_diag = R_star.diagonal(dim1=1, dim2=2).clamp(min=1e-10).sqrt()
    R_star = R_star / (d_diag.unsqueeze(1) * d_diag.unsqueeze(2))

    # Prior correlation among the test points (same as R_star; kept for the schema).
    prior_var = K_ss.diagonal(dim1=1, dim2=2).clamp(min=1e-10)  # (B, N)
    prior_inv = prior_var.rsqrt()
    R_prior = K_ss * prior_inv.unsqueeze(1) * prior_inv.unsqueeze(2)  # (B, N, N)
    pd_diag = R_prior.diagonal(dim1=1, dim2=2).clamp(min=1e-10).sqrt()
    R_prior = R_prior / (pd_diag.unsqueeze(1) * pd_diag.unsqueeze(2))

    # LOO PIT for z_train; diag(K_ff^{-1}) is the column-wise squared norm of L_ff^{-1}.
    eye_P = torch.eye(P, device=device)
    L_inv = torch.linalg.solve_triangular(L_ff, eye_P.unsqueeze(0).expand(B, -1, -1), upper=False)  # (B, P, P)
    K_inv_diag = (L_inv**2).sum(dim=1).clamp(min=1e-12)  # (B, P)
    z_train = alpha * K_inv_diag.rsqrt()  # (B, P)

    # Posterior PIT for z_test: standardize by the GP posterior marginals
    # N(mu_post_i, Sigma_post_ii), matching what a TabICL marginal conditioned on
    # the context gives. mu_star/sigma_star stay prior quantities. Only diag of the
    # Schur complement is used (each entry >= nugget).
    K_sf = K_all[:, P : P + N, :P]  # (B, N, P)
    V_sf = torch.linalg.solve_triangular(L_ff, K_sf.mT, upper=False)  # (B, P, N)
    mu_post = mu_star + torch.bmm(K_sf, alpha.unsqueeze(-1)).squeeze(-1)  # (B, N)
    var_post = K_ss.diagonal(dim1=1, dim2=2) - (V_sf**2).sum(dim=1)  # (B, N)
    var_post = var_post.clamp(min=likelihood.noise.reshape(B, 1).clamp(min=1e-10))
    sig_c = var_post.sqrt()
    z_test = (y_test - mu_post) / sig_c  # (B, N)
    log_pdf_test = -0.5 * math.log(2.0 * math.pi) - sig_c.log() - 0.5 * z_test**2  # (B, N)

    # Full prior covariance at the test points (for the Y-space oracle).
    Sigma_full = R_star * sigma_star.unsqueeze(1) * sigma_star.unsqueeze(2)  # (B, N, N)

    return _GPDraw(
        x_norm_train=x_norm[:, :P],
        x_norm_test=x_norm[:, P : P + N],
        x_norm_calib=x_norm[:, P + N :],
        x_kernel_train=x_kernel_train,
        x_kernel_test=x_kernel_test,
        y_train=y_train,
        y_test=y_test,
        y_calib=y_all[:, P + N :],
        L_ff=L_ff,
        alpha=alpha,
        mu_star=mu_star,
        sigma_star=sigma_star,
        R_star=R_star,
        R_prior=R_prior,
        Sigma_full=Sigma_full,
        z_train=z_train,
        z_test=z_test,
        log_pdf_test=log_pdf_test,
        discard=failed_all | failed_ff,
        mean_all=None if residual is None else torch.cat([mean_train, mean_test], dim=1),
        kernel_scale=kernel_scale,
        kernel_diag_mean=diag_mean,
        copula_information=copula_information,
    )


@contextmanager
def _default_dtype(dtype: Optional[torch.dtype]) -> Iterator[None]:
    """torch's default floating dtype set to dtype inside the block (no-op for None)."""
    if dtype is None:
        yield
        return
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _draw_to(draw: _GPDraw, device: Device) -> _GPDraw:
    """The draw on device, floating fields in float32 (the dtype every marginal PIT expects)."""

    def move(t: Optional[Tensor]) -> Optional[Tensor]:
        if t is None:
            return None
        return t.to(device=device, dtype=torch.float32) if t.is_floating_point() else t.to(device)

    changes: Dict[str, Any] = {f.name: move(getattr(draw, f.name)) for f in dataclasses.fields(draw)}
    return dataclasses.replace(draw, **changes)


def _degenerate_episodes(draw: _GPDraw, shape: _CallShape, x_norm: Tensor) -> Tensor:
    """(B,) bool: episodes with a degenerate LOO z or whose every active kernel column is near-constant."""
    B = shape.B
    non_finite = ~torch.isfinite(draw.z_train).all(dim=1)
    z_std = draw.z_train.std(dim=1)
    degen = non_finite | (z_std < 0.1) | (z_std > 3.0)
    if degen.any():
        warnings.warn(
            f"generate_gp_batch: {int(degen.sum())}/{B} episodes have degenerate LOO z "
            f"({int(non_finite.sum())} non-finite) and will be discarded.",
            RuntimeWarning,
        )

    # Every active kernel dimension collapsed to a constant would make R_star constant.
    active_cols = shape.kernel_cols if shape.kernel_cols is not None else list(range(shape.d))
    active_stds = x_norm[:, :, active_cols].std(dim=1)  # (B, len(active_cols))
    degenerate_active_col = (active_stds.max(dim=1).values) < 1e-4
    if degenerate_active_col.any():
        warnings.warn(
            f"generate_gp_batch: {int(degenerate_active_col.sum())}/{B} episodes have a "
            f"degenerate (near-constant) active kernel column and will be discarded.",
            RuntimeWarning,
        )
    return degen | degenerate_active_col


def _scm_episode_rejections(
    draw: _GPDraw, settings: ScmResidualSettings, eligible: Tensor, modes: Tensor | None, P: int
) -> Tensor:
    """Apply the oracle and ExtraTrees gates to the completed SCM episodes."""
    weak_copula = torch.zeros_like(eligible)
    if settings.min_copula_information is not None:
        information = draw.copula_information
        assert information is not None and draw.kernel_scale is not None
        weak_copula = eligible & (
            (draw.kernel_scale == 0)
            | ~information.isfinite()
            | (information <= 0.0)
            | (information < settings.min_copula_information)
        )

    tree_eligible = eligible & ~weak_copula
    weak_prediction = torch.zeros_like(eligible)
    if settings.min_query_mse_gain is not None:
        weak_prediction = reject_unpredictable_queries(
            draw.x_norm_train, draw.y_train, draw.x_norm_test, draw.y_test, tree_eligible, settings.min_query_mse_gain
        )
    if logger.isEnabledFor(logging.DEBUG):
        if modes is None:
            modes = torch.zeros_like(eligible, dtype=torch.long)
        for i, mode in enumerate(SPLIT_MODES):
            mask = modes == i
            checked = int((eligible & mask).sum())
            if checked:
                logger.debug(
                    "SCM split=%s P=%d eligible=%d rejected_copula=%d checked_extratrees=%d rejected_extratrees=%d",
                    mode,
                    P,
                    checked,
                    int((weak_copula & mask).sum()),
                    int((tree_eligible & mask).sum()) if settings.min_query_mse_gain is not None else 0,
                    int((weak_prediction & mask).sum()),
                )
    return weak_copula | weak_prediction


def _marginal_pit(
    cfg: HasDataConfig,
    draw: _GPDraw,
    shape: _CallShape,
    device: Device,
    *,
    apply_tabicl: bool,
    tabicl_model: Optional[TabICLLike],
    tabicl_k_folds: int,
    tabicl_split_calib_frac: float,
    marginal_backend: Optional[str],
    marginal_regressor: Any,
    raw_y_override: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """(z_train, z_test, log_pdf_test): the exact PIT, or its replacement by a marginal model.

    Targets are z-scored per episode before a marginal model sees them, and its
    log-densities are converted back to raw-y nats.
    """
    z_train, z_test, log_pdf_test = draw.z_train, draw.z_test, draw.log_pdf_test
    y_train, y_test, y_calib = draw.y_train, draw.y_test, draw.y_calib
    if raw_y_override:
        # "y_train": z_train is the z-scored target; z_test/log_pdf_test stay analytic.
        y_mean = y_train.mean(dim=1, keepdim=True)
        y_std = y_train.std(dim=1, keepdim=True).clamp(min=1e-8)
        z_train = ((y_train - y_mean) / y_std).detach()
    elif marginal_backend in GENERIC_MARGINAL_BACKENDS or (
        apply_tabicl and tabicl_split_calib_frac <= 0 and marginal_backend in (None, "tabicl")
    ):
        z_train, z_test, log_pdf_test = marginal_pit_tables(
            draw.x_norm_train,
            y_train,
            draw.x_norm_test,
            y_test,
            device,
            seed=int(getattr(cfg, "seed", None) or 0),
            k_folds=tabicl_k_folds,
            tabicl_model=tabicl_model if marginal_backend in (None, "tabicl") else None,
            marginal_backend=marginal_backend,
            marginal_regressor=marginal_regressor,
        )
    elif marginal_backend is not None and marginal_backend != "tabicl":
        raise ValueError(f"marginal_backend={marginal_backend!r} has no batched PIT (backend_registry.batched_pit).")
    elif apply_tabicl and tabicl_split_calib_frac > 0:
        # "tabicl_split": one forward with the calibration points as context.
        from copula_inter.marginal.pit import run_pit_calib_split_batched  # local: pit.py imports from this module

        assert tabicl_model is not None

        y_mean = y_train.mean(dim=1, keepdim=True)
        y_std = y_train.std(dim=1, keepdim=True).clamp(min=1e-8)
        y_train_scaled = ((y_train - y_mean) / y_std).unsqueeze(-1)  # (B, P, 1)
        y_calib_scaled = ((y_calib - y_mean) / y_std).unsqueeze(-1)  # (B, P_C, 1)
        split_pit = run_pit_calib_split_batched(
            tabicl_model,
            draw.x_norm_train,
            y_train_scaled,
            draw.x_norm_calib,
            y_calib_scaled,
            Y_query_raw=y_train.unsqueeze(-1),
            Y_calib_raw=y_calib.unsqueeze(-1),
        )
        z_train = split_pit["z_train"].squeeze(-1)  # (B, P)
    return z_train, z_test, log_pdf_test


def marginal_pit_tables(
    x_norm_train: Tensor,
    y_train: Tensor,
    x_norm_test: Tensor,
    y_test: Tensor,
    device: Device,
    *,
    seed: int,
    k_folds: int,
    tabicl_model: Optional[TabICLLike] = None,
    marginal_backend: Optional[str] = None,
    marginal_regressor: Any = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """(z_train, z_test, log_pdf_test) of a batch of tables under a frozen marginal model.

    z_train is the K-fold PIT of the P context rows (each fold predicted from the
    other folds; zeros for TabICL with k_folds=0, which scores the query rows only), z_test the PIT of the N query rows given all P context rows, and
    log_pdf_test their log-density in raw-y nats. Targets are z-scored per table
    before the model sees them. The model is TabICL when tabicl_model is given,
    else the backend named by marginal_backend (GENERIC_MARGINAL_BACKENDS).

    Args:
        x_norm_train: (B, P, d). y_train: (B, P). x_norm_test: (B, N, d). y_test: (B, N).
        seed: fold-assignment seed of the generic backends.
    """
    y_mean = y_train.mean(dim=1, keepdim=True)
    y_std = y_train.std(dim=1, keepdim=True).clamp(min=1e-8)
    if tabicl_model is not None:
        # K-fold PIT on the training points and a full-context PIT on the real test points.
        from copula_inter.marginal.pit import run_pit_batched  # local: pit.py imports from this module

        y_train_scaled = ((y_train - y_mean) / y_std).unsqueeze(-1)  # (B, P, 1)
        y_test_scaled = ((y_test - y_mean) / y_std).unsqueeze(-1)  # (B, N, 1)
        if k_folds == 0:
            # Query rows only: one forward with the full context; z_train is left at 0 (a copula with
            # model.y_train_input=replace never reads it).
            from copula_inter.marginal.pit import _run_pit_batched_impl

            tabicl_pit = _run_pit_batched_impl(
                tabicl_model,
                x_norm_train,
                y_train_scaled,
                x_norm_test,
                y_test_scaled,
                0,
                1e-6,
                fold_subset=[],
                Y_train_raw=y_train.unsqueeze(-1),
            )
            tabicl_pit["z_train"] = torch.zeros_like(y_train).unsqueeze(-1)
        else:
            tabicl_pit = run_pit_batched(
                tabicl_model,
                x_norm_train,
                y_train_scaled,
                x_norm_test,
                y_test_scaled,
                k_folds=k_folds,
                Y_train_raw=y_train.unsqueeze(-1),
            )
        z_train = tabicl_pit["z_train"].squeeze(-1)  # (B, P)
        z_test = tabicl_pit["z_test"].squeeze(-1)  # (B, N)
        # Jacobian back to raw-y nats: log p_raw = log p_scaled - log(std).
        log_pdf_test = tabicl_pit["log_pdf_test"].squeeze(-1) - y_std.log()  # (B, N) - (B, 1) broadcast
        return z_train, z_test, log_pdf_test
    if marginal_backend not in GENERIC_MARGINAL_BACKENDS:
        raise ValueError(f"marginal_backend={marginal_backend!r} has no batched PIT (backend_registry.batched_pit).")
    # Batched PIT for a non-TabICL backend from its full predictive distribution:
    # (k_folds + 1) fused forwards for the call.
    out = batched_pit(marginal_backend)(
        marginal_regressor,
        x_norm_train.detach().cpu().numpy(),
        ((y_train - y_mean) / y_std).detach().cpu().numpy(),
        x_norm_test.detach().cpu().numpy(),
        ((y_test - y_mean) / y_std).detach().cpu().numpy(),
        k_folds=k_folds,
        seed=seed,
    )
    z_train = torch.from_numpy(out["z_train"]).to(device=device)
    z_test = torch.from_numpy(out["z_test"]).to(device=device)
    # Jacobian back to raw-y nats.
    log_pdf_test = torch.from_numpy(out["log_pdf_test"]).to(device=device) - y_std.log()  # (B,N) - (B,1) broadcast
    return z_train, z_test, log_pdf_test


# Flat per-episode hyperparameter keys saved with kernel metadata.
_FLAT_KERNEL_KEYS = [
    "l",
    "alpha2",
    "period",
    "rq_alpha",
    "power",
    "l_b",
    "alpha2_b",
    "period_b",
    "rq_alpha_b",
    "power_b",
    "sign_applied_outer",
    "sign_w_outer",
    "sign_b_outer",
    "sign_a_outer",
]
_MEAN_KEYS = (
    "mean_weight",
    "mean_bias",
    "mean_nonzero",
    "mean_family",
    "mean_linear",
    "mean_exp_direction",
    "mean_exp_rate",
    "mean_exp_scale",
    "mean_anomaly_direction",
    "mean_anomaly_threshold",
    "mean_anomaly_magnitude",
)


def residual_share(residual: _ResidualMean, draw: _GPDraw) -> Tensor:
    """(B,) effective residual share lambda = c mean_i K_ii / (a_g^2 + c mean_i K_ii).

    The SCM mean a_g g~ has variance a_g^2 over the T rows and the residual c K has mean prior
    variance c mean_i K_ii, so this is the GP residual's share of the signal variance.
    """
    assert draw.kernel_scale is not None and draw.kernel_diag_mean is not None
    resid_var = draw.kernel_scale * draw.kernel_diag_mean
    mean_var = residual.mean.pow(2).sum(1) / max(residual.mean.shape[1] - 1, 1)  # a_g^2 (g~ has unit std)
    return resid_var / (mean_var.to(resid_var.dtype) + resid_var).clamp(min=1e-12)


def _scm_metadata(
    shape: _CallShape,
    priors: _EpisodePriors,
    draw: _GPDraw,
    residual: Optional[_ResidualMean],
    scm_prior_type: Optional[Tensor],
) -> Dict[str, Tensor]:
    """The SCM + GP residual fields, saved for every episode of an SCM-enabled run.

    An SCM episode carries mean_family=MEAN_FAMILY_SCM, its residual share lambda_resid, the
    kernel factor kernel_scale (lambda / mean_i K_ii coupled, 1 decoupled) and the mean vectors mean_train (P,) and
    mean_test (N,), from which pit._kernel_fn_from_task and pit._mean_train_from_task rebuild
    the conditional oracle without the mean bank. A GP-prior episode of the same run keeps its
    mean-bank fields and gets lambda_resid=-1, scm_prior_type=-1, kernel_scale=1 and its mean
    function's values as mean_train/mean_test, so every episode has the same keys.
    """
    B, P, N = shape.B, shape.P, shape.N
    if residual is None:
        mean_train = priors.mean_module(draw.x_kernel_train)
        mean_test = priors.mean_module(draw.x_kernel_test)
        return {
            "lambda_resid": torch.full((B,), -1.0),
            "scm_prior_type": torch.full((B,), GP_EPISODE_PRIOR_CODE, dtype=torch.long),
            "kernel_scale": torch.ones(B),
            "mean_train": mean_train.float().cpu(),
            "mean_test": mean_test.float().cpu(),
        }
    assert draw.mean_all is not None and draw.kernel_scale is not None and scm_prior_type is not None
    return {
        "lambda_resid": residual_share(residual, draw).float().cpu(),
        "scm_prior_type": scm_prior_type.cpu(),
        "kernel_scale": draw.kernel_scale.float().cpu(),
        "mean_train": draw.mean_all[:, :P].float().cpu(),
        "mean_test": draw.mean_all[:, P : P + N].float().cpu(),
    }


def _kernel_metadata(
    shape: _CallShape, priors: _EpisodePriors, feats: _Features, draw: _GPDraw
) -> tuple[Dict[str, Tensor], Dict[str, object]]:
    """Per-episode hyperparameters and factors, plus the call-shared kernel name and active dims."""
    flat_keys = list(_FLAT_KERNEL_KEYS)
    if not shape.systematic:
        # Chains carry per-component sign fields in kernel_component_params instead.
        flat_keys += ["sign_applied", "sign_w", "sign_b", "sign_a"]
        if _parse_composite(shape.kernel_name) is not None:
            flat_keys += ["sign_applied_b", "sign_w_b", "sign_b_b", "sign_a_b"]
    assert feats.mlp_mixed is not None and feats.kernel_hidden_applied is not None
    tensors = {key: priors.params[key].cpu() for key in flat_keys}
    tensors["nugget"] = priors.likelihood.noise.reshape(shape.B).cpu()  # name kept for the saved schema
    tensors["mlp_mixed"] = feats.mlp_mixed.cpu()
    tensors["kernel_hidden_applied"] = feats.kernel_hidden_applied.cpu()
    tensors["x_kernel_train"] = draw.x_kernel_train.cpu()
    tensors["x_kernel_test"] = draw.x_kernel_test.cpu()
    for key in _MEAN_KEYS:
        tensors[key] = priors.mean_params[key].cpu()
    tensors["_L_ff"] = draw.L_ff
    tensors["_alpha"] = draw.alpha
    extra: Dict[str, object] = {
        "kernel": shape.kernel_name,
        "kernel_feature_indices": torch.tensor(
            shape.kernel_cols if shape.kernel_cols is not None else list(range(shape.d)), dtype=torch.long
        ),
    }
    return tensors, extra


@torch.no_grad()
def _generate_gp_batch_raw(
    cfg: HasDataConfig,
    B: int,
    device: Device = "cpu",
    *,
    return_kernel_metadata: bool = False,
    d_override: Optional[int] = None,
    tabicl_model: Optional[TabICLLike] = None,
    tabicl_k_folds: int = 10,
    tabicl_split_calib_frac: float = 0.0,
    kernel_weights: Optional[Tensor] = None,
    tabicl_mix_weights: Optional[Tensor] = None,
    marginal_backend: Optional[str] = None,
    marginal_regressor: Any = None,
    raw_y_override: bool = False,
    pit_device: Optional[Device] = None,
    synthesis_dtype: Optional[torch.dtype] = None,
    pn_pin: Optional[tuple[int, int]] = None,
) -> List[Dict[str, Tensor]]:
    """Generate up to B GP episodes in one vectorized call (pn_pin fixes its (P, N)).

    All episodes share one kernel family, (P, N) and active_dims, with independent
    hyperparameters, noise and features. Episodes whose Cholesky fails are
    dropped, so fewer than B may be returned; use generate_gp_batch for exactly B.
    If cfg.seed is set all RNGs are reseeded from it.

    Args:
        cfg: config.
        B: number of episodes.
        device: "cpu" or "cuda".
        return_kernel_metadata: also return kernel name, hyperparameters,
            kernel_feature_indices, mlp_mixed and the _L_ff/_alpha factors.
        tabicl_model: replace z_train with this TabICL's K-fold PIT.
        tabicl_k_folds: K for that PIT.
        tabicl_split_calib_frac: > 0 uses a calibration-split PIT with an extra
            round(frac * P) context points instead of K-fold; features are then
            normalized over train + test + calibration points.
        kernel_weights: _COMPOSABLE_KERNELS-ordered sampling weights.
        tabicl_mix_weights: per-family probability that the z_train override
            applies to this call (None = always).
        marginal_backend: a non-TabICL marginal (copula_inter.marginal.backends)
            whose PIT replaces z_train, z_test and log_pdf_test.
        marginal_regressor: that backend's regressor.
        raw_y_override: z_train = per-episode z-scored y_train (no PIT).
        pit_device: where the marginal PIT runs (default: device). The GP is
            synthesized on device and the draw moved here in float32.
        synthesis_dtype: default floating dtype while the GP is synthesized
            (None: torch's default); returned fields are float32 either way.

    Returns:
        list of episode dicts.
    """
    seed = getattr(cfg, "seed", None)
    if seed is not None:
        seed_everything(seed)

    scm = ScmResidualSettings.from_cfg(cfg)
    if scm.enabled:
        validate_scm_settings(cfg, scm)
    # Drawn only when enabled, so the disabled prior's random stream is unchanged.
    use_scm = scm.enabled and random.random() < scm.prob
    pn_override: Optional[tuple[int, int]] = None
    if use_scm and scm.prior_shapes:
        # The table's shape comes from TabICLv2's prior, not from data.d_features* / P_* / N_*.
        if d_override is None:
            d_override = sample_v2_num_features()
        pn_override = sample_v2_train_test_sizes(scm.prior_P_min, scm.prior_P_max, scm.prior_P_dist)
    if pn_pin is not None:
        pn_override = pn_pin

    residual: Optional[_ResidualMean] = None
    scm_prior_type: Optional[Tensor] = None
    with _default_dtype(synthesis_dtype):
        shape = _sample_call_shape(
            cfg, B, device, d_override, kernel_weights, tabicl_split_calib_frac, pn_override=pn_override
        )
        priors = _sample_episode_priors(cfg, shape, device)
        if use_scm:
            # SCM table -> the same per-episode z-score and hidden kernel warp as the GP features.
            tables = sample_scm_tables(shape.B, shape.T, shape.d, scm.prior_type, device=device)
            feats = _sample_features(
                cfg,
                shape,
                device,
                with_gates=return_kernel_metadata,
                x_base=tables.X.to(torch.get_default_dtype()),
                apply_warps=False,  # features are TabICLv2's; only the GP residual is ours
            )
            amps = sample_amplitudes(scm, shape.B, device)
            g_tilde = tables.g.to(torch.get_default_dtype())
            residual = _ResidualMean(
                mean=amps.mean_amp2.to(g_tilde.dtype).clamp(min=0.0).sqrt().unsqueeze(-1) * g_tilde,
                kernel_factor=amps.kernel_factor,
            )
            scm_prior_type = tables.prior_type
        else:
            feats = _sample_features(cfg, shape, device, with_gates=return_kernel_metadata)
        split_probs = split_mode_probs(cfg)
        modes = None
        if split_probs is not None:
            # Non-random context/query split, chosen from the kernel's view of the features only.
            order, modes = _split_order(feats.x_kernel, shape.P, shape.N, shape.kernel_cols, split_probs)
            feats = _Features(
                _reorder_rows(feats.x_norm, order),
                _reorder_rows(feats.x_kernel, order),
                feats.mlp_mixed,
                feats.kernel_hidden_applied,
            )
            if residual is not None:
                residual = _ResidualMean(mean=_reorder_rows(residual.mean, order), kernel_factor=residual.kernel_factor)
        synthesized = _draw_gp(
            cfg,
            shape,
            priors,
            feats,
            device,
            residual,
            measure_copula_information=use_scm and scm.min_copula_information is not None,
        )
        if synthesized is None:
            return []
        discard = synthesized.discard | _degenerate_episodes(synthesized, shape, feats.x_norm)
        if use_scm:
            discard = discard | ~tables.valid.to(discard.device)
            discard = discard | _scm_episode_rejections(synthesized, scm, ~discard, modes, shape.P)
            if bool(discard.all()):
                return []
    convert = synthesis_dtype is not None or (pit_device is not None and pit_device != device)
    if pit_device is None:
        pit_device = device
    draw = _draw_to(synthesized, pit_device) if convert else synthesized

    # With tabicl_mix_weights the TabICL override applies with the kernel's mix probability.
    if tabicl_mix_weights is not None:
        apply_tabicl = tabicl_model is not None and (
            random.random() < _tabicl_mix_prob_for_kernel(shape.kernel_name, tabicl_mix_weights)
        )
    else:
        apply_tabicl = tabicl_model is not None
    z_train, z_test, log_pdf_test = _marginal_pit(
        cfg,
        draw,
        shape,
        pit_device,
        apply_tabicl=apply_tabicl,
        tabicl_model=tabicl_model,
        tabicl_k_folds=tabicl_k_folds,
        tabicl_split_calib_frac=tabicl_split_calib_frac,
        marginal_backend=marginal_backend,
        marginal_regressor=marginal_regressor,
        raw_y_override=raw_y_override,
    )
    # Optional z_train corruption, skipped when this call used the adaptive TabICL mix.
    if not (tabicl_mix_weights is not None and apply_tabicl):
        z_train = corrupt_z_train(z_train, cfg.data)

    # --- Pack into list of dicts (single D→H transfer) ---
    tensors = {
        "x_norm_train": draw.x_norm_train.cpu(),
        "x_norm_test": draw.x_norm_test.cpu(),
        "y_train": draw.y_train.cpu(),
        "y_test": draw.y_test.cpu(),
        "z_train": z_train.cpu(),
        "z_test": z_test.cpu(),
        "log_pdf_test": log_pdf_test.cpu(),
        "R_star": draw.R_star.cpu(),
        "R_prior": draw.R_prior.cpu(),
        "Sigma_star": draw.Sigma_full.cpu(),
        "mu_star": draw.mu_star.cpu(),
        "sigma_star": draw.sigma_star.cpu(),
    }

    # Discard any episode with a non-finite saved field.
    non_finite = torch.zeros(shape.B, dtype=torch.bool)
    for _t in tensors.values():
        non_finite = non_finite | ~_t.reshape(_t.shape[0], -1).isfinite().all(dim=1)
    if non_finite.any():
        warnings.warn(
            f"generate_gp_batch: {int(non_finite.sum())}/{shape.B} episodes contain "
            f"NaN/Inf in a saved field and will be discarded.",
            RuntimeWarning,
        )
    discard = discard | non_finite.to(discard.device)

    extra: Dict[str, object] = {"n_train": torch.tensor(shape.P), "n_test": torch.tensor(shape.N)}
    if return_kernel_metadata:
        # From the draw as synthesized: the cached factors stay on the synthesis device.
        meta_tensors, meta_extra = _kernel_metadata(shape, priors, feats, synthesized)
        tensors.update(meta_tensors)
        extra.update(meta_extra)
        if scm.enabled:
            tensors.update(_scm_metadata(shape, priors, synthesized, residual, scm_prior_type))
            if residual is not None:
                # The mean is the SCM mechanism, not the mean bank: zero its parameters.
                for key in _MEAN_KEYS:
                    tensors[key] = torch.zeros_like(tensors[key])
                tensors["mean_family"] = torch.full_like(tensors["mean_family"], MEAN_FAMILY_SCM)
                tensors["mean_nonzero"] = torch.ones_like(tensors["mean_nonzero"])
    if convert:
        tensors = {k: v.float() if v.is_floating_point() else v for k, v in tensors.items()}

    # Drop discarded episodes from the per-episode tensors (the extra fields are call-shared).
    chains = (
        (shape.chain_names, shape.chain_ops, priors.component_params)
        if return_kernel_metadata and shape.systematic
        else None
    )
    return assemble_episodes(tensors, extra, discard, chains)


def episode_shape(episode: Dict[str, Tensor]) -> tuple[int, int]:
    """(P, N) of an episode: its context and query row counts."""
    return int(episode["x_norm_train"].shape[0]), int(episode["x_norm_test"].shape[0])


def generate_gp_batch(
    cfg: HasDataConfig,
    B: int,
    device: Device = "cpu",
    *,
    return_kernel_metadata: bool = False,
    tabicl_model: Optional[TabICLLike] = None,
    tabicl_k_folds: int = 10,
    tabicl_split_calib_frac: float = 0.0,
    d_override: Optional[int] = None,
    kernel_weights: Optional[Tensor] = None,
    tabicl_mix_weights: Optional[Tensor] = None,
    marginal_backend: Optional[str] = None,
    marginal_regressor: Any = None,
    raw_y_override: bool = False,
    pit_device: Optional[Device] = None,
    synthesis_dtype: Optional[torch.dtype] = None,
    pn_override: Optional[tuple[int, int]] = None,
) -> List[Dict[str, Tensor]]:
    """Generate exactly B GP episodes, topping up discarded ones with further calls.

    Top-up calls resample kernel and active_dims but keep d and (P, N) (pinned to
    d_override / pn_override if given, else to the first call's), so the B episodes
    share one shape and batch without padding. Raises after max_rounds.
    """
    base_seed = getattr(cfg, "seed", None)
    episodes = _generate_gp_batch_raw(
        cfg,
        B,
        device,
        return_kernel_metadata=return_kernel_metadata,
        d_override=d_override,
        tabicl_model=tabicl_model,
        tabicl_k_folds=tabicl_k_folds,
        tabicl_split_calib_frac=tabicl_split_calib_frac,
        kernel_weights=kernel_weights,
        tabicl_mix_weights=tabicl_mix_weights,
        marginal_backend=marginal_backend,
        marginal_regressor=marginal_regressor,
        raw_y_override=raw_y_override,
        pit_device=pit_device,
        synthesis_dtype=synthesis_dtype,
        pn_pin=pn_override,
    )
    # Pin every top-up round to the first round's d and (P, N) (or the overrides).
    d_fixed: Optional[int]
    pn_fixed: Optional[tuple[int, int]] = pn_override
    if episodes:
        d_fixed = int(episodes[0]["x_norm_train"].shape[-1])
        pn_fixed = episode_shape(episodes[0])
    else:
        d_fixed = d_override
    scm = ScmResidualSettings.from_cfg(cfg)
    filters_enabled = (
        scm.enabled
        and scm.prob > 0.0
        and (scm.min_query_mse_gain is not None or scm.min_copula_information is not None)
    )
    max_rounds = 64 if filters_enabled else 20
    for round_idx in range(1, max_rounds + 1):
        if len(episodes) >= B:
            break
        shortfall = B - len(episodes)
        # With the SCM gates, the last slot can take many draws on a hard split.
        # Try several candidates together, within the original batch's memory budget.
        retry_size = max(shortfall, min(B, 8)) if filters_enabled else shortfall
        if base_seed is not None:
            # Offset the seed per round so retries draw new kernels.
            setattr(cfg, "seed", base_seed + round_idx * 104_729)
        new_episodes = _generate_gp_batch_raw(
            cfg,
            retry_size,
            device,
            return_kernel_metadata=return_kernel_metadata,
            d_override=d_fixed,
            tabicl_model=tabicl_model,
            tabicl_k_folds=tabicl_k_folds,
            tabicl_split_calib_frac=tabicl_split_calib_frac,
            kernel_weights=kernel_weights,
            tabicl_mix_weights=tabicl_mix_weights,
            marginal_backend=marginal_backend,
            marginal_regressor=marginal_regressor,
            raw_y_override=raw_y_override,
            pit_device=pit_device,
            synthesis_dtype=synthesis_dtype,
            pn_pin=pn_fixed,
        )
        if d_fixed is None and new_episodes:
            d_fixed = int(new_episodes[0]["x_norm_train"].shape[-1])
        if pn_fixed is None and new_episodes:
            pn_fixed = episode_shape(new_episodes[0])
        episodes += new_episodes
    if base_seed is not None:
        setattr(cfg, "seed", base_seed)
    if len(episodes) < B:
        raise RuntimeError(
            f"generate_gp_batch: could not assemble {B} valid episodes after "
            f"{max_rounds} top-up rounds ({len(episodes)} obtained). Check the kernel settings "
            "and any enabled SCM episode filters."
        )
    return episodes[:B]


# Fixed evaluation sets are synthesized on CPU in float64.
FIXED_SET_SYNTHESIS_DEVICE = "cpu"
FIXED_SET_SYNTHESIS_DTYPE = torch.float64


def generate_fixed_gp_batch(
    cfg: HasDataConfig, B: int, *, pit_device: Device = "cpu", **kwargs: Any
) -> List[Dict[str, Tensor]]:
    """generate_gp_batch for a fixed evaluation set: one seed gives the same episodes on every machine.

    The GP is synthesized on CPU in float64: CUDA draws a different random
    stream than CPU from the same seed, float32 Cholesky factors differ between
    GPU architectures, and on CUDA the batch is capped by free memory. Only the
    marginal PIT runs on pit_device, so the (x, y) episodes do not depend on the
    GPU, its free memory or the z_train source, and validation totals are
    comparable across runs and marginals. kwargs go to generate_gp_batch.
    """
    return generate_gp_batch(
        cfg,
        B,
        FIXED_SET_SYNTHESIS_DEVICE,
        pit_device=pit_device,
        synthesis_dtype=FIXED_SET_SYNTHESIS_DTYPE,
        **kwargs,
    )


# Per-episode fields indexed by query row, and the N x N query matrices (both axes).
_QUERY_ROW_KEYS = ("mu_star", "sigma_star", "mu_post", "sigma_post")
_QUERY_MATRIX_KEYS = ("R_star", "R_prior", "Sigma_star", "R_post")


def subsample_query_rows(episode: Dict[str, Any], n: int, generator: torch.Generator) -> Dict[str, Any]:
    """The episode restricted to n query rows drawn without replacement (kept in their order).

    Exact for the oracle (mu_star, sigma_star and R_star of a row subset are the sub-blocks of
    the Gaussian posterior given the context) and for a marginal whose query predictions are
    independent given the context (TabICL, TabPFN): the P context rows are untouched.
    """
    N = int(episode["x_norm_test"].shape[0])
    if not 1 <= n <= N:
        raise ValueError(f"data.query_rows={n}; the episode has {N} query rows.")
    keep = torch.randperm(N, generator=generator)[:n].sort().values
    out = dict(episode)
    for key, value in episode.items():
        if not isinstance(value, Tensor) or value.dim() == 0:
            continue
        if key in _QUERY_MATRIX_KEYS:
            out[key] = value[keep][:, keep]
        elif key.endswith("_test") or key in _QUERY_ROW_KEYS:
            out[key] = value[keep]
    if "n_test" in episode:
        out["n_test"] = torch.tensor(n)
    return out
