"""validate()'s scalar contract: the run's-marginal NLLs, the oracle limit and nothing from the removed analytic-z / kernel_fit diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from copula_inter.copula.model import CopulaTabICL, build_copula_transformer
from copula_inter.data.dataset import collate_fn
from copula_inter.data.gp_episodes import generate_gp_batch
from copula_inter.marginal.pit import gp_analytical_posterior
from copula_inter.training.validation import validate


def _cfg(small_cfg: DictConfig, small_model_cfg: DictConfig, num_components: int) -> DictConfig:
    cfg = OmegaConf.create(OmegaConf.to_container(small_cfg, resolve=True))
    assert isinstance(cfg, DictConfig)
    cfg.model = OmegaConf.create(OmegaConf.to_container(small_model_cfg.model, resolve=True))
    cfg.model.num_components = num_components
    cfg.tabicl = OmegaConf.create(OmegaConf.to_container(small_model_cfg.tabicl, resolve=True))
    cfg.data.P_min = cfg.data.P_max = 12
    cfg.data.N_min = cfg.data.N_max = 24
    cfg.data.kernel = "rbf"
    return cfg


def _setup(cfg: DictConfig) -> tuple[CopulaTabICL, list[dict], list[dict]]:
    torch.manual_seed(0)
    episodes = generate_gp_batch(cfg, 4, "cpu", return_kernel_metadata=True)
    return build_copula_transformer(cfg), episodes, [collate_fn(episodes)]


def _expected_oracle(episodes: list[dict]) -> float:
    return float(np.mean([gp_analytical_posterior(ep)["nll_post"] / ep["x_norm_test"].shape[0] for ep in episodes]))


def _scalar_keys(metrics: dict) -> set[str]:
    """Metric keys without the era5_fit/* macro averages (always emitted, NaN without ERA5 probes)."""
    return {k for k in metrics if not k.startswith("era5_fit/")}


def _tabicl_z(batch: dict) -> dict:
    """A stand-in TabICL PIT cache: the batch's own z and log-pdf (exercises the cached-z scoring path)."""
    return {0: {k: batch[k].detach().cpu() for k in ("z_train", "z_test", "log_pdf_test")}}


@pytest.mark.parametrize("num_components", [1, 3])
def test_validate_returns_marginal_nlls_and_oracle_limit_only(
    small_cfg: DictConfig, small_model_cfg: DictConfig, num_components: int
) -> None:
    cfg = _cfg(small_cfg, small_model_cfg, num_components)
    model, episodes, batches = _setup(cfg)

    metrics, figs = validate(
        model, batches, cfg, "cpu", tabicl_val_z=_tabicl_z(batches[0]), val_episodes_meta={0: episodes}
    )

    assert _scalar_keys(metrics) == {"y_nll_total", "y_nll_marginal", "y_nll_copula", "y_nll_oracle_posterior"}
    assert figs == {}
    assert metrics["y_nll_total"] == pytest.approx(metrics["y_nll_marginal"] + metrics["y_nll_copula"], abs=1e-4)
    assert metrics["y_nll_oracle_posterior"] == pytest.approx(_expected_oracle(episodes), rel=1e-6)


def test_oracle_limit_falls_back_to_the_posterior_probe(small_cfg: DictConfig, small_model_cfg: DictConfig) -> None:
    cfg = _cfg(small_cfg, small_model_cfg, 1)
    model, episodes, batches = _setup(cfg)

    metrics, _ = validate(model, batches, cfg, "cpu", posterior_probe={"episodes": episodes})

    assert _scalar_keys(metrics) == {"y_nll_oracle_posterior"}
    assert metrics["y_nll_oracle_posterior"] == pytest.approx(_expected_oracle(episodes), rel=1e-6)


def test_disabled_oracle_diagnostics_drop_the_oracle_limit(small_cfg: DictConfig, small_model_cfg: DictConfig) -> None:
    cfg = _cfg(small_cfg, small_model_cfg, 1)
    model, episodes, batches = _setup(cfg)

    metrics, _ = validate(
        model,
        batches,
        cfg,
        "cpu",
        tabicl_val_z=_tabicl_z(batches[0]),
        val_episodes_meta={0: episodes},
        include_oracle_diagnostics=False,
    )

    assert _scalar_keys(metrics) == {"y_nll_total", "y_nll_marginal", "y_nll_copula"}
