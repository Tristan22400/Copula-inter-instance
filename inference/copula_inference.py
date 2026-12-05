"""Inference API for the copula model: marginals, PIT, correlation and sampling.

Features must be standardized first with normalize_features (jointly over
train and test). Targets are z-scored internally before reaching TabICL.

get_marginal_quantiles returns TabICL's (quantile_grid (n_query, Q), probs):
the 999-level grid, or the icdf at given probs.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from scipy.stats import norm

from copula_inter.copula.correlation import GaussianCopulaMixture
from copula_inter.copula.model import CopulaTabICL, build_copula, build_copula_transformer
from copula_inter.marginal.pit import load_tabicl, normalize_features, normalize_targets, run_pit

if TYPE_CHECKING:
    from tabicl._model.tabicl import TabICL

__all__ = [
    "normalize_features",
    "load_tabicl_marginal",
    "get_marginal_quantiles",
    "loo_pit",
    "load_copula_model",
    "get_test_correlation",
    "get_test_copula",
    "sample_trajectories",
]


def load_tabicl_marginal(ckpt_name: str, device: str) -> TabICL:
    """Load a frozen TabICL regressor (pit.load_tabicl)."""
    return load_tabicl(ckpt_name, device)


@torch.no_grad()
def get_marginal_quantiles(
    tabicl: TabICL,
    X_context: np.ndarray,
    y_context: np.ndarray,
    X_query: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """TabICL's predictive quantiles at X_query.

    Args:
        tabicl: TabICL regressor.
        X_context: (n_ctx, d).
        y_context: (n_ctx,) raw targets (z-scored internally).
        X_query: (n_q, d).
        probs: optional (Q,) levels; None uses TabICL's 999-level grid,
            otherwise QuantileDistribution.icdf at these levels.

    Returns:
        quantile_grid (n_q, Q) in raw y units and the probs used.
    """
    device = next(tabicl.parameters()).device
    dtype = next(tabicl.parameters()).dtype

    y_ctx_raw_t = torch.as_tensor(np.asarray(y_context), dtype=dtype, device=device)
    y_ctx_t, _, y_mean, y_std = normalize_targets(y_ctx_raw_t)

    X_ctx_t = torch.as_tensor(np.asarray(X_context), dtype=dtype, device=device)
    X_qry_t = torch.as_tensor(np.asarray(X_query), dtype=dtype, device=device)

    X_full = torch.cat([X_ctx_t, X_qry_t], dim=0).unsqueeze(0)  # (1, T, d_x)
    y_ctx_b = y_ctx_t.unsqueeze(0)  # (1, P)

    raw_quantiles = tabicl(X_full, y_ctx_b)  # (1, n_q, 999)
    dist = tabicl.quantile_dist(raw_quantiles)

    if probs is None:
        quantile_grid = dist.quantiles[0]
        probs_out = dist.alpha_levels
    else:
        probs_t = torch.as_tensor(np.asarray(probs), dtype=raw_quantiles.dtype, device=device)
        quantile_grid = dist.icdf(probs_t)[0]  # (n_q, len(probs))
        probs_out = probs_t

    # Upcast float16 quantiles before un-scaling (large y values overflow float16).
    quantile_grid = y_mean.double() + y_std.double() * quantile_grid.double()
    return quantile_grid.cpu().numpy(), probs_out.cpu().numpy()


def loo_pit(
    tabicl: TabICL,
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_folds: int = 10,
    eps: float = 1e-6,
) -> np.ndarray:
    """K-fold PIT of the training set through TabICL (k_folds=len(X_train) for true LOO).

    Args:
        tabicl: TabICL regressor.
        X_train: (P, d).
        y_train: (P,) raw targets.
        k_folds: number of folds.
        eps: probit clamp.

    Returns:
        (P,) Gaussianized residuals.
    """
    device = next(tabicl.parameters()).device
    dtype = next(tabicl.parameters()).dtype

    X_t = torch.as_tensor(np.asarray(X_train), dtype=dtype, device=device)
    y_train_raw_t = torch.as_tensor(np.asarray(y_train), dtype=dtype, device=device)
    y_train_scaled, _, _, _ = normalize_targets(y_train_raw_t)
    y_t = y_train_scaled.unsqueeze(-1)  # (P, 1)

    out = run_pit(
        tabicl,
        X_t,
        y_t,
        X_t[:1],
        y_t[:1],
        k_folds=k_folds,
        eps=eps,
        Y_train_raw=y_train_raw_t.unsqueeze(-1),
    )
    return out["z_train"].squeeze(-1).cpu().numpy()


def _resolve_copula_checkpoint(ckpt_path: str) -> str:
    """Resolve a checkpoint file; for a directory, the highest step_<n>[_final].pt (final preferred on ties)."""
    if not os.path.isdir(ckpt_path):
        return ckpt_path

    candidates = []
    for name in os.listdir(ckpt_path):
        match = re.fullmatch(r"step_(\d+)(?:_final)?\.pt", name)
        path = os.path.join(ckpt_path, name)
        if match and os.path.isfile(path):
            candidates.append((int(match.group(1)), name.endswith("_final.pt"), path))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint files named step_<number>.pt or step_<number>_final.pt found in directory '{ckpt_path}'."
        )

    _, _, resolved = max(candidates)
    print(f"Resolved checkpoint directory '{ckpt_path}' to '{resolved}'.")
    return resolved


def load_copula_model(
    ckpt_path: str,
    config_path: Optional[str] = None,
    device: str = "cpu",
) -> tuple[CopulaTabICL, DictConfig]:
    """Load a CopulaTabICL checkpoint.

    Args:
        ckpt_path: checkpoint file, or a directory of step_<n>.pt files.
        config_path: config to use when the checkpoint has no saved cfg.
        device: torch device.

    Returns:
        (model in eval mode, cfg).
    """
    ckpt_path = _resolve_copula_checkpoint(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    cfg = ckpt.get("cfg")
    if cfg is None:
        if config_path is None:
            raise ValueError(f"Checkpoint '{ckpt_path}' has no saved 'cfg' and no config_path was given.")
        cfg = OmegaConf.load(config_path)
    elif isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)

    model = build_copula_transformer(cfg).to(device)
    state = ckpt.get("model_state", ckpt.get("state_dict"))
    raw = getattr(model, "_orig_mod", model)
    raw.load_state_dict(state)
    model.eval()
    print(f"Loaded CopulaTabICL checkpoint '{ckpt_path}' (step {ckpt.get('step')}) on {device}.")
    return model, cfg


@torch.no_grad()
def get_test_copula(
    copula_model: CopulaTabICL,
    X_train: np.ndarray,
    Z_train: np.ndarray,
    X_test: np.ndarray,
    Y_train: np.ndarray | None = None,
) -> GaussianCopulaMixture:
    """Normalized component factors and logits for one episode, on the model's device.

    Y_train (raw context targets) is required by models trained with model.y_train_input != "none".
    """
    device = next(copula_model.parameters()).device
    dtype = next(copula_model.parameters()).dtype

    x_train_t = torch.as_tensor(np.asarray(X_train), dtype=dtype, device=device).unsqueeze(0)
    x_test_t = torch.as_tensor(np.asarray(X_test), dtype=dtype, device=device).unsqueeze(0)
    z_train_t = torch.as_tensor(np.asarray(Z_train), dtype=dtype, device=device).unsqueeze(0)

    batch = {"x_train": x_train_t, "x_test": x_test_t, "z_train": z_train_t}
    if Y_train is not None:
        batch["y_train"] = torch.as_tensor(np.asarray(Y_train), dtype=dtype, device=device).unsqueeze(0)
    out = copula_model(batch)
    return build_copula(
        out,
        getattr(copula_model, "sigma_jitter", 1e-4),
        getattr(copula_model, "correlation_parametrization", "covnorm"),
    )


def get_test_correlation(
    copula_model: CopulaTabICL,
    X_train: np.ndarray,
    Z_train: np.ndarray,
    X_test: np.ndarray,
    Y_train: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted latent correlation summary with a unit diagonal."""
    Sigma = get_test_copula(copula_model, X_train, Z_train, X_test, Y_train).correlation_summary()
    R = Sigma[0].cpu().numpy()
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def sample_trajectories(
    quantile_grid: np.ndarray,
    probs: np.ndarray,
    R: np.ndarray | GaussianCopulaMixture,
    n_samples: int,
    eps_reg: float = 1e-6,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, int]:
    """Sample correlated trajectories: z = chol(R + eps_reg I) eps, y_i = F_i^{-1}(Phi(z_i)).

    Probabilities are clipped to [probs[0], probs[-1]].

    Args:
        quantile_grid: (n_test, Q), quantile_grid[i, j] = F_i^{-1}(probs[j]).
        probs: (Q,) levels.
        R: dense correlation (np.eye for independence) or one episode of mixture factors.
        n_samples: number of trajectories.
        eps_reg: diagonal jitter.
        rng: optional np.random.Generator.

    Returns:
        samples (n_samples, n_test) and the number of clipped probabilities.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_test = quantile_grid.shape[0]
    if isinstance(R, GaussianCopulaMixture):
        if R.D.shape[0] != 1:
            raise ValueError("sample_trajectories expects one episode")
        generator = torch.Generator(device=R.U.device).manual_seed(int(rng.integers(2**63 - 1)))
        z = R.sample(n_samples, generator)[:, 0].detach().cpu().numpy()
    else:
        R_safe = R + eps_reg * np.eye(n_test)
        scale = np.sqrt(np.diag(R_safe))
        R_safe = R_safe / np.outer(scale, scale)
        L = np.linalg.cholesky(R_safe)
        z = rng.standard_normal((n_samples, n_test)) @ L.T
    p = norm.cdf(z)

    lo, hi = probs[0], probs[-1]
    n_clipped = int(np.sum((p < lo) | (p > hi)))
    p_clipped = np.clip(p, lo, hi)

    samples = np.empty_like(p_clipped)
    for i in range(n_test):
        samples[:, i] = np.interp(p_clipped[:, i], probs, quantile_grid[i])

    return samples, n_clipped
