"""Fixed validation probe batches and their z_train/z_test: size grid, posterior probe and TabICL PIT."""

from __future__ import annotations

import zlib
from typing import Iterable

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from copula_inter.data.dataset import (
    collate_fn,
)
from copula_inter.data.gp_episodes import generate_fixed_gp_batch
from copula_inter.marginal.backends import BackendMarginal
from copula_inter.marginal.pit import (
    TabICLLike,
    gp_analytical_posterior,
    normalize_targets,
    run_pit,
)


def _sigma_stats(Sigma: torch.Tensor, mask: torch.Tensor) -> dict:
    """Off-diagonal mean/std and diagonal mean over a batch of correlation matrices.

    Args:
        Sigma: (B, N_max, N_max).
        mask: (B, N_max) bool, True for valid rows.

    Returns:
        dict with offdiag_mean, offdiag_std, diag_mean.
    """
    B, N, _ = Sigma.shape
    ri, ci = torch.triu_indices(N, N, offset=1, device=Sigma.device)
    mask_2d = mask.unsqueeze(-1) & mask.unsqueeze(-2)  # (B, N, N)
    valid_off = mask_2d[:, ri, ci]  # (B, n_pairs)
    off_vals = Sigma[:, ri, ci][valid_off]  # flat valid off-diagonal entries
    diag_vals = Sigma.diagonal(dim1=-2, dim2=-1)[mask]  # flat valid diagonal entries
    if off_vals.numel() == 0:
        return {"offdiag_mean": 0.0, "offdiag_std": 0.0, "diag_mean": 1.0}
    return {
        "offdiag_mean": off_vals.mean().item(),
        "offdiag_std": off_vals.std().item(),
        "diag_mean": diag_vals.mean().item(),
    }


def _name_seed(base_seed: int, name: str) -> int:
    """Deterministic per-name seed derived from base_seed (zlib.crc32)."""
    return base_seed + (zlib.crc32(name.encode()) % 10_000)


def _macro_average(values: list[float]) -> float:
    """Unweighted mean of the finite values, NaN if none."""
    return float(np.mean(values)) if values else float("nan")


def size_grid_key(P: int, N: int) -> str:
    """Metric-name fragment of one size_fit/* grid cell, e.g. "P32_N100"."""
    return f"P{P}_N{N}"


def _build_size_grid_batches(cfg: DictConfig, device: str) -> dict[tuple[int, int], dict]:
    """Fixed probe episodes on a (P, N) grid for the size_fit/* metrics.

    One cell per (P, N) in baselines.size_grid_P x baselines.size_grid_N, each
    with exactly P context and N test points (no padding), the run's own
    cfg.data kernel prior and a per-cell fixed seed. The grid ignores
    cfg.data.P_*/N_*, so the metrics are comparable between runs trained on
    different size ranges. The analytic posterior ceiling of every episode is
    computed here once, not at each validation.

    Returns:
        {(P, N): {"batch": collated batch on device, "oracle_total": (E,),
        "oracle_copula": (E,)}}, oracle values in nats per test point, NaN
        where gp_analytical_posterior does not support the episode's kernel.
    """
    bcfg = cfg.get("baselines", {}) or {}
    P_values = [int(p) for p in bcfg.get("size_grid_P", [10, 32, 100, 316, 1000])]
    N_values = [int(n) for n in bcfg.get("size_grid_N", [10, 100, 1000])]
    n_episodes = int(bcfg.get("size_grid_n_episodes", 32))
    base_seed = int(bcfg.get("synth_seed", 20260718)) + 3  # +1, +2 are the other fixed probes

    cells: dict[tuple[int, int], dict] = {}
    for P in P_values:
        for N in N_values:
            cell_cfg = OmegaConf.merge(
                cfg,
                OmegaConf.create(
                    {
                        "seed": _name_seed(base_seed, size_grid_key(P, N)),
                        "data": {"P_min": P, "P_max": P, "N_min": N, "N_max": N},
                    }
                ),
            )
            episodes = generate_fixed_gp_batch(cell_cfg, n_episodes, return_kernel_metadata=True)
            oracle_total = np.full(len(episodes), np.nan)
            oracle_copula = np.full(len(episodes), np.nan)
            for e, ep in enumerate(episodes):
                n_te = int(ep["x_norm_test"].shape[0])
                try:
                    post = gp_analytical_posterior(ep)
                except (KeyError, NotImplementedError):
                    continue  # rare unsupported kernel schema, as in the oracle limit
                oracle_total[e] = post["nll_post"] / n_te
                oracle_copula[e] = post["nll_post_copula"] / n_te
            batch = collate_fn(episodes)
            cells[(P, N)] = {
                "batch": {k: v.to(device) for k, v in batch.items()},
                "oracle_total": oracle_total,
                "oracle_copula": oracle_copula,
            }
    # Fixed per run, so printed once instead of logged at every validation.
    headroom = "  ".join(
        f"{size_grid_key(P, N)}={-float(np.nanmean(c['oracle_copula'])):.4f}"
        for (P, N), c in cells.items()
        if np.isfinite(c["oracle_copula"]).any()
    )
    print(f"[train] size_fit copula headroom (oracle gain over independence, nats/point): {headroom}")
    return cells


def _build_posterior_probe_batches(cfg: DictConfig, device: str) -> dict:
    """Fixed probe set for the Bayes-optimal-ceiling metrics when val_loader has no kernel metadata.

    Used for on-disk training and real-ERA5 live data. Draws
    baselines.posterior_probe_n_episodes episodes from cfg.data with kernel
    metadata.

    Returns:
        {"episodes": [CPU episode dicts], "batch": collated batch on device}, same order.
    """
    bcfg = cfg.get("baselines", {}) or {}
    n_episodes = int(bcfg.get("posterior_probe_n_episodes", 32))
    base_seed = int(bcfg.get("synth_seed", 20260718)) + 2  # +1 is _compute_tabicl_z_train_gap's
    probe_cfg = OmegaConf.merge(cfg, OmegaConf.create({"seed": base_seed}))
    episodes = generate_fixed_gp_batch(probe_cfg, n_episodes, return_kernel_metadata=True)
    batch = collate_fn(episodes)
    return {"episodes": episodes, "batch": {k: v.to(device) for k, v in batch.items()}}


@torch.no_grad()
def _tabicl_pit_batch(
    batch: dict,
    tabicl_marginal: TabICLLike | BackendMarginal,
    k_folds: int,
    device: str,
) -> dict[str, torch.Tensor]:
    """K-fold PIT of each episode in a collated batch: pit.run_pit for TabICL, BackendMarginal.pit otherwise.

    Targets are z-scored with pit.normalize_targets; log_pdf_test is converted
    back to raw-y nats.

    Returns:
        CPU {"z_train": (B, P_max), "z_test": (B, N_max), "log_pdf_test":
        (B, N_max)}, zero outside each episode's valid rows.
    """
    x_train = batch["x_train"].to(device)
    y_train = batch["y_train"].to(device)
    x_test = batch["x_test"].to(device)
    y_test = batch["y_test"].to(device)
    train_mask = batch["train_mask"].to(device)
    test_mask = batch["test_mask"].to(device)
    B, P_max = y_train.shape
    N_max = y_test.shape[1]
    z_tabicl = torch.zeros(B, P_max, device=device)
    z_test_tabicl = torch.zeros(B, N_max, device=device)
    log_pdf_test_tabicl = torch.zeros(B, N_max, device=device)
    for b in range(B):
        n = int(train_mask[b].sum())
        n_te = int(test_mask[b].sum())
        if n < 2 or n_te < 1:
            continue  # run_pit's fold split needs >=2 context points
        X_b = x_train[b, :n]
        X_te = x_test[b, :n_te]
        y_b_scaled, y_te_scaled, _, std = normalize_targets(y_train[b, :n], y_test[b, :n_te])
        if isinstance(tabicl_marginal, BackendMarginal):
            out = tabicl_marginal.pit(
                X_b.cpu().numpy(),
                y_b_scaled.cpu().numpy(),
                X_te.cpu().numpy(),
                y_te_scaled.cpu().numpy(),
                k_folds=k_folds,
            )
            z_tabicl[b, :n] = torch.as_tensor(out["z_train"], device=device)
            z_test_tabicl[b, :n_te] = torch.as_tensor(out["z_test"], device=device)
            log_pdf_test_tabicl[b, :n_te] = torch.as_tensor(out["log_pdf_test"], device=device) - std.log()
            continue
        Y_b = y_b_scaled.unsqueeze(-1)
        Y_te = y_te_scaled.unsqueeze(-1)
        pit_out = run_pit(
            tabicl_marginal,
            X_b,
            Y_b,
            X_te,
            Y_te,
            k_folds=k_folds,
            Y_train_raw=y_train[b, :n].unsqueeze(-1),
        )
        z_tabicl[b, :n] = pit_out["z_train"].squeeze(-1)
        z_test_tabicl[b, :n_te] = pit_out["z_test"].squeeze(-1)
        log_pdf_test_tabicl[b, :n_te] = pit_out["log_pdf_test"].squeeze(-1) - std.log()
    return {
        "z_train": z_tabicl.cpu(),
        "z_test": z_test_tabicl.cpu(),
        "log_pdf_test": log_pdf_test_tabicl.cpu(),
    }


@torch.no_grad()
def _build_tabicl_val_z(
    val_loader: Iterable[dict[str, torch.Tensor]],
    tabicl_marginal: TabICLLike,
    k_folds: int,
    device: str,
) -> dict[int, dict[str, torch.Tensor]]:
    """TabICL PIT of every val_loader episode, computed once before training.

    Used for val/y_nll_*. Pass the val episodes' own fold count when they were
    generated with a TabICL z_train.

    Returns:
        {batch_idx: {"z_train", "z_test", "log_pdf_test"}} on CPU, zero-padded.
    """
    cache: dict[int, dict[str, torch.Tensor]] = {}
    for batch_idx, batch in enumerate(val_loader):
        cache[batch_idx] = _tabicl_pit_batch(batch, tabicl_marginal, k_folds, device)
    return cache
