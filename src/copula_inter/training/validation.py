"""validate(): the training loop's validation pass, its metrics and figures."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import matplotlib

from copula_inter.training.era5_probes import _era5_marginal_variance_fig, _era5_viz_fig, _era5_z_samples_fig
from copula_inter.training.probe_batches import _macro_average, size_grid_key

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.figure import Figure
from omegaconf import DictConfig

from copula_inter.copula.correlation import GaussianCopulaMixture
from copula_inter.copula.loss import copula_log_density, y_space_nll
from copula_inter.copula.model import build_copula, build_sigma
from copula_inter.marginal.pit import gp_analytical_posterior


@dataclass
class _ValAccumulators:
    """Values collected over the validation batches."""

    tabicl_total: list[float] = field(default_factory=list)
    tabicl_marginal: list[float] = field(default_factory=list)
    tabicl_copula: list[float] = field(default_factory=list)
    # The oracle limit (exact GP posterior NLL, nats/point), filled inline when
    # val_episodes_meta is available, else by _posterior_probe_pass.
    nll_post: list[float] = field(default_factory=list)


def _extend_valid(dst: list[float], values: torch.Tensor, valid: torch.Tensor) -> None:
    dst.extend(values[valid].cpu().tolist())


def _scoring_copula(
    out: dict[str, torch.Tensor], cfg: DictConfig, jitter: float
) -> torch.Tensor | GaussianCopulaMixture:
    if "mixture_logits" in out:
        return build_copula(out, jitter)
    return build_sigma(out, jitter)


def _pred_mean(out: dict) -> torch.Tensor | None:
    """The predicted z-space mean of a forward-pass dict in float32, or None for the zero-mean model."""
    m = out.get("m")
    return None if m is None else m.float()


def _single_episode_nll(
    model: nn.Module,
    cfg: DictConfig,
    jitter: float,
    device: str,
    batch: dict[str, torch.Tensor],
    b: int,
    n_tr: int,
    n_te: int,
    z_cache: dict,
) -> dict[str, torch.Tensor]:
    """Y-space NLL of episode b re-run on a cached PIT's z_train and scored under its z_test/log_pdf_test."""
    sub_batch = {
        "x_train": batch["x_train"][b : b + 1, :n_tr],
        "z_train": z_cache["z_train"][b, :n_tr].to(device).unsqueeze(0),
        "x_test": batch["x_test"][b : b + 1, :n_te],
        "y_train": batch["y_train"][b : b + 1, :n_tr],
    }
    out = model(sub_batch)
    Sigma = _scoring_copula(out, cfg, jitter)
    z_test = z_cache["z_test"][b, :n_te].to(device).unsqueeze(0)
    log_pdf = z_cache["log_pdf_test"][b, :n_te].to(device).unsqueeze(0)
    mask = torch.ones(1, n_te, dtype=torch.bool, device=device)
    return y_space_nll(Sigma, z_test, log_pdf, mask, mean=_pred_mean(out))


def _add_posterior_ceiling(acc: _ValAccumulators, episode: dict, n: int) -> None:
    """The oracle limit of one episode from its kernel metadata (gp_analytical_posterior)."""
    try:
        post = gp_analytical_posterior(episode)
    except (KeyError, NotImplementedError):
        return  # rare unsupported kernel schema — see gp_analytical_posterior's docstring
    acc.nll_post.append(post["nll_post"] / n)  # raw-sum -> nats/point, matching y_space_nll


def _score_val_batch(
    acc: _ValAccumulators,
    model: nn.Module,
    cfg: DictConfig,
    jitter: float,
    device: str,
    batch: dict[str, torch.Tensor],
    z_cache_b: dict | None,
    eps_b: list[dict] | None,
    score_oracle: bool,
) -> None:
    """Accumulate one validation batch's TabICL-marginal scores and oracle limit."""
    # A learned-marginal validation batch already carries its own PIT.
    if z_cache_b is None and cfg.get("data", {}).get("z_train_source", "analytic") != "analytic":
        out = model(batch)
        factors = build_copula(out, jitter)
        mask = batch["test_mask"]
        count = mask.sum(-1)
        denom = count.clamp_min(1)
        copula = -copula_log_density(factors, batch["z_test"].float(), mask, _pred_mean(out)) / denom
        marginal = -batch["log_pdf_test"].float().masked_fill(~mask, 0).sum(-1) / denom
        _extend_valid(acc.tabicl_copula, copula, count > 0)
        _extend_valid(acc.tabicl_marginal, marginal, count > 0)
        _extend_valid(acc.tabicl_total, copula + marginal, count > 0)

    for b in range(batch["test_mask"].shape[0]):
        n = int(batch["test_mask"][b].sum())
        if n < 2:
            continue
        # TabICL-marginal NLL, conditioned on the precomputed TabICL z_train (feeds val/y_nll_*).
        if z_cache_b is not None:
            n_tr = int(batch["train_mask"][b].sum())
            if n_tr >= 2:
                parts = _single_episode_nll(model, cfg, jitter, device, batch, b, n_tr, n, z_cache_b)
                acc.tabicl_total.append(parts["total"].item())
                acc.tabicl_marginal.append(parts["marginal"].item())
                acc.tabicl_copula.append(parts["copula"].item())
        if score_oracle and eps_b is not None and b < len(eps_b):
            _add_posterior_ceiling(acc, eps_b[b], n)


def _posterior_probe_pass(acc: _ValAccumulators, posterior_probe: dict) -> None:
    """Fill the oracle limit from the separately drawn posterior_probe (no model forward)."""
    for ep in posterior_probe["episodes"]:
        n = int(ep["x_norm_test"].shape[0])
        if n >= 1:
            _add_posterior_ceiling(acc, ep, n)


def _tabicl_metrics(acc: _ValAccumulators) -> dict:
    """TabICL-marginal total Y-space NLL, when available."""
    metrics: dict = {}
    if acc.tabicl_total:
        metrics["y_nll_total"] = float(np.mean(acc.tabicl_total))
        metrics["y_nll_marginal"] = float(np.mean(acc.tabicl_marginal))
        metrics["y_nll_copula"] = float(np.mean(acc.tabicl_copula))
    return metrics


def _oracle_metrics(acc: _ValAccumulators, *, include_oracle_diagnostics: bool) -> dict:
    """TabICL-marginal NLLs plus the oracle limit y_nll_oracle_posterior."""
    metrics = _tabicl_metrics(acc)
    if include_oracle_diagnostics and acc.nll_post:
        metrics["y_nll_oracle_posterior"] = float(np.mean(acc.nll_post))
    return metrics


# Below this oracle copula gain (nats/point) copula_capture is a ratio of two
# numbers near 0 and is reported as NaN instead.
_SIZE_FIT_MIN_HEADROOM = 1e-3


def _nanmean_or_nan(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def _size_fit_cell(model: nn.Module, cfg: DictConfig, jitter: float, cell: dict, chunk_size: int) -> dict[str, float]:
    """Model vs analytic-posterior NLL on one (P, N) cell, averaged over episodes with a finite oracle."""
    batch = cell["batch"]
    n_eps = int(batch["x_train"].shape[0])
    model_total = np.full(n_eps, np.nan)
    model_copula = np.full(n_eps, np.nan)
    for start in range(0, n_eps, chunk_size):
        sub = {k: v[start : start + chunk_size] for k, v in batch.items()}
        out_c = model(sub)
        mean_c = _pred_mean(out_c)
        Sigma = _scoring_copula(out_c, cfg, jitter)
        for i in range(sub["z_test"].shape[0]):
            episode = slice(i, i + 1)
            parts = y_space_nll(
                Sigma.select(episodes=episode) if isinstance(Sigma, GaussianCopulaMixture) else Sigma[episode],
                sub["z_test"][i : i + 1].float(),
                sub["log_pdf_test"][i : i + 1].float(),
                sub["test_mask"][i : i + 1],
                mean=None if mean_c is None else mean_c[i : i + 1],
            )
            model_total[start + i] = parts["total"].item()
            model_copula[start + i] = parts["copula"].item()
    ok = np.isfinite(cell["oracle_total"]) & np.isfinite(model_total)
    if not ok.any():
        return {}
    total = float(model_total[ok].mean())
    copula = float(model_copula[ok].mean())
    oracle_total = float(cell["oracle_total"][ok].mean())
    oracle_copula = float(cell["oracle_copula"][ok].mean())
    headroom = -oracle_copula
    return {
        "gap_nll": total - oracle_total,
        "copula_capture": copula / oracle_copula if headroom > _SIZE_FIT_MIN_HEADROOM else float("nan"),
    }


def _size_fit_metrics(
    model: nn.Module, cfg: DictConfig, jitter: float, size_grid_batches: dict[tuple[int, int], dict]
) -> dict[str, float]:
    """size_fit/* metrics: copula quality as a function of the context size P and the test-set size N.

    Per cell (P, N), in nats per test point on analytic z (so the marginal is
    exact on both sides and the gaps measure the copula only):
        gap_nll = NLL_model - NLL_oracle_posterior               (>= 0, 0 is optimal)
        copula_capture = copula_nll_model / copula_nll_oracle      (1 optimal, 0 independence, < 0 harmful)
    headroom shrinks as P grows (the posterior correlation weakens), so the raw
    copula NLL is not comparable across P; gap_nll and copula_capture are. Also
    the per-P (mean over N) and per-N (mean over P) marginals of gap_nll and
    copula_capture, their overall mean, and P_spread/N_spread = max - min of the
    per-P / per-N gap_nll (0 when the model is equally good at every size).
    """
    bcfg = cfg.get("baselines", {}) or {}
    chunk_size = int(bcfg.get("size_grid_batch_size", 8))
    cells = {pn: _size_fit_cell(model, cfg, jitter, cell, chunk_size) for pn, cell in size_grid_batches.items()}
    metrics: dict[str, float] = {}
    for (P, N), cell_metrics in cells.items():
        for name, value in cell_metrics.items():
            metrics[f"size_fit/{size_grid_key(P, N)}/{name}"] = value
    P_values = sorted({P for P, _ in cells})
    N_values = sorted({N for _, N in cells})
    for name in ("gap_nll", "copula_capture"):
        per_P = {
            P: _nanmean_or_nan([m.get(name, float("nan")) for (p, _), m in cells.items() if p == P]) for P in P_values
        }
        per_N = {
            N: _nanmean_or_nan([m.get(name, float("nan")) for (_, n), m in cells.items() if n == N]) for N in N_values
        }
        for P, value in per_P.items():
            metrics[f"size_fit/P{P}/{name}"] = value
        for N, value in per_N.items():
            metrics[f"size_fit/N{N}/{name}"] = value
        metrics[f"size_fit/mean_{name}"] = _nanmean_or_nan([m.get(name, float("nan")) for m in cells.values()])
        if name == "gap_nll":
            for axis, per in (("P", per_P), ("N", per_N)):
                finite = [v for v in per.values() if math.isfinite(v)]
                metrics[f"size_fit/{axis}_spread_gap_nll"] = (max(finite) - min(finite)) if finite else float("nan")
    return metrics


def _size_fit_figure(metrics: dict[str, float], size_grid_batches: dict[tuple[int, int], dict]) -> Figure | None:
    """Heatmaps of size_fit gap_nll and copula_capture over the (P, N) grid."""
    P_values = sorted({P for P, _ in size_grid_batches})
    N_values = sorted({N for _, N in size_grid_batches})
    if not P_values or not N_values:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name, cmap in zip(axes, ("gap_nll", "copula_capture"), ("viridis", "RdYlGn")):
        grid = np.array(
            [[metrics.get(f"size_fit/{size_grid_key(P, N)}/{name}", float("nan")) for P in P_values] for N in N_values]
        )
        if name == "copula_capture":
            im = ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=1.0, origin="lower", aspect="auto")
        else:
            im = ax.imshow(grid, cmap=cmap, origin="lower", aspect="auto")
        for j in range(len(N_values)):
            for i in range(len(P_values)):
                if math.isfinite(grid[j, i]):
                    ax.text(i, j, f"{grid[j, i]:.3f}", ha="center", va="center", fontsize=8, color="black")
        ax.set_xticks(range(len(P_values)), [str(P) for P in P_values])
        ax.set_yticks(range(len(N_values)), [str(N) for N in N_values])
        ax.set_xlabel("context size P")
        ax.set_ylabel("test-set size N")
        ax.set_title(name)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def _era5_fit_metrics(model: nn.Module, cfg: DictConfig, jitter: float, era5_val_batches: dict) -> dict:
    """Per-region Y-space NLL on each real-ERA5 probe's held-out points, GP baselines, macro averages."""
    metrics: dict = {}
    region_total: list[float] = []
    region_marginal: list[float] = []
    region_copula: list[float] = []
    region_gp_baseline_total: dict[str, list[float]] = {}
    for region, probe in era5_val_batches.items():
        if "nll_test_z" in probe:
            out_e = model(probe["batch"])
            mean_e = _pred_mean(out_e)
            Sigma_e = _scoring_copula(out_e, cfg, jitter)
            idx = torch.as_tensor(
                probe["nll_test_idx"],
                dtype=torch.long,
                device=Sigma_e.U.device if isinstance(Sigma_e, GaussianCopulaMixture) else Sigma_e.device,
            )
            Sigma_nll = (
                Sigma_e.select(queries=idx)
                if isinstance(Sigma_e, GaussianCopulaMixture)
                else Sigma_e.index_select(1, idx).index_select(2, idx)
            )
            z_nll, log_pdf_nll = probe["nll_test_z"], probe["nll_test_log_pdf"]
            parts_e = y_space_nll(
                Sigma_nll,
                z_nll,
                log_pdf_nll,
                torch.ones_like(z_nll, dtype=torch.bool),
                mean=None if mean_e is None else mean_e.index_select(1, idx),
            )
            y_total = parts_e["total"].item()
            y_marginal = parts_e["marginal"].item()
            y_copula = parts_e["copula"].item()
            metrics[f"era5_fit/{region}/y_nll_total"] = y_total
            metrics[f"era5_fit/{region}/y_nll_copula"] = y_copula
            if not math.isnan(y_total):
                region_total.append(y_total)
                region_marginal.append(y_marginal)
                region_copula.append(y_copula)

        for kname, parts in probe.get("gp_baseline_nll", {}).items():
            metrics[f"era5_fit/{region}/gp_baseline_{kname}_nll_total"] = parts["total"]
            if not math.isnan(parts["total"]):
                region_gp_baseline_total.setdefault(kname, []).append(parts["total"])

    metrics["era5_fit/mean_y_nll_total"] = _macro_average(region_total)
    metrics["era5_fit/mean_y_nll_marginal"] = _macro_average(region_marginal)
    metrics["era5_fit/mean_y_nll_copula"] = _macro_average(region_copula)
    for kname, vals in region_gp_baseline_total.items():
        metrics[f"era5_fit/mean_gp_baseline_{kname}_nll_total"] = _macro_average(vals)
    return metrics


def _era5_figures(model: nn.Module, cfg: DictConfig, era5_viz_batch: dict, jitter: float, device: str) -> dict:
    """ERA5 prediction, residual, latent-sample and marginal-variance figures keyed by wandb name."""
    figs: dict = {}
    fig_pred, fig_resid = _era5_viz_fig(model, cfg, era5_viz_batch, jitter, device)
    figs["val/era5_predictions"] = fig_pred
    figs["val/era5_residuals"] = fig_resid
    figs["val/era5_predictions_z"] = _era5_z_samples_fig(model, cfg, era5_viz_batch, jitter, device)
    figs["val/era5_marginal_variance"] = _era5_marginal_variance_fig(era5_viz_batch)
    return {k: v for k, v in figs.items() if v is not None}


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: Iterable[dict[str, torch.Tensor]],
    cfg: DictConfig,
    device: str,
    step: int = 0,
    do_plot: bool = False,
    tabicl_val_z: dict | None = None,
    era5_val_batches: dict | None = None,
    era5_viz_batch: dict | None = None,
    posterior_probe: dict | None = None,
    val_episodes_meta: dict[int, list[dict]] | None = None,
    include_oracle_diagnostics: bool = True,
    size_grid_batches: dict[tuple[int, int], dict] | None = None,
) -> tuple[dict, dict]:
    """Score the model on the validation batches and the optional probes.

    Metrics: y_nll_total / y_nll_marginal / y_nll_copula (the run's marginal),
    y_nll_oracle_posterior (the oracle limit: mean exact-GP-posterior NLL, no
    model forward; from val_episodes_meta, else from the posterior_probe),
    era5_fit/* and size_fit/*.

    Returns:
        (metrics, figures): metrics keyed by bare names (the caller adds
        "val/"), and {wandb key: matplotlib figure} when do_plot.
    """
    # No model.eval(): TabICL's eval-mode forward uses float16 autocast and can give NaN (the model has no dropout).
    jitter = float(cfg.model.get("sigma_jitter", 1e-4))

    acc = _ValAccumulators()
    for batch_idx, batch in enumerate(val_loader):
        _score_val_batch(
            acc,
            model,
            cfg,
            jitter,
            device,
            {k: v.to(device) for k, v in batch.items()},
            z_cache_b=tabicl_val_z.get(batch_idx) if tabicl_val_z else None,
            eps_b=val_episodes_meta.get(batch_idx) if val_episodes_meta is not None else None,
            score_oracle=include_oracle_diagnostics and val_episodes_meta is not None,
        )

    if include_oracle_diagnostics and posterior_probe is not None and val_episodes_meta is None:
        _posterior_probe_pass(acc, posterior_probe)
    metrics = _oracle_metrics(acc, include_oracle_diagnostics=include_oracle_diagnostics)
    metrics.update(_era5_fit_metrics(model, cfg, jitter, era5_val_batches or {}))
    if size_grid_batches:
        metrics.update(_size_fit_metrics(model, cfg, jitter, size_grid_batches))

    model.train()

    plot_figs: dict = {}
    if do_plot and era5_viz_batch is not None:
        plot_figs = _era5_figures(model, cfg, era5_viz_batch, jitter, device)
    if do_plot and size_grid_batches:
        size_fig = _size_fit_figure(metrics, size_grid_batches)
        if size_fig is not None:
            plot_figs["val/size_fit_grid"] = size_fig
    return metrics, plot_figs
