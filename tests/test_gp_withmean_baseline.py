"""The Marginal + GP with Mean rows: the zero-mean GP fit scored as z_test ~ N(m, R)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from pytest import MonkeyPatch

from eval.baselines import prefit

_N, _P = 7, 5


def _episode() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(0)
    ep = {
        "x_norm_train": torch.randn(_P, 2, generator=g),
        "x_norm_test": torch.randn(_N, 2, generator=g),
        "z_test": torch.randn(_N, generator=g),
    }
    pit = {
        "z_train": torch.randn(_P, generator=g),
        "z_test": ep["z_test"].clone(),
        "log_pdf_test": torch.randn(_N, generator=g),
    }
    return ep, pit


def _run(monkeypatch: MonkeyPatch, mean: torch.Tensor) -> tuple[dict[str, float], dict, dict]:
    def fake_fit(*_: Any, **__: Any) -> dict[str, torch.Tensor]:
        return {"R": torch.eye(_N), "mean": mean, "Sigma": torch.eye(_N)}

    monkeypatch.setattr(prefit, "fit_zero_mean_gp_on_marginal", fake_fit)
    ep, pit = _episode()
    return prefit._eval_zero_mean_gp_baselines(
        ep=ep,
        marginal_pit=pit,
        device=torch.device("cpu"),
        n_steps=1,
        lr=0.1,
        n_restarts=1,
        oracle_mode="posterior",
        prior_cfg={},
    )


def test_zero_kriging_mean_reproduces_the_zero_mean_row(monkeypatch: MonkeyPatch) -> None:
    nlls, R_dict, y_nlls = _run(monkeypatch, torch.zeros(_N))
    for k in ("rbf", "matern32"):
        assert nlls[f"gp_withmean_{k}"] == pytest.approx(nlls[f"gp_zeromean_{k}"], abs=1e-6)
        assert y_nlls[f"gp_withmean_{k}"] == pytest.approx(y_nlls[f"gp_zeromean_{k}"], abs=1e-6)
        # Only zero-mean correlations are offered to best-of-baselines selection.
        assert f"gp_zeromean_{k}" in R_dict and f"gp_withmean_{k}" not in R_dict


def test_kriging_mean_shifts_only_the_quadratic_term(monkeypatch: MonkeyPatch) -> None:
    ep, _ = _episode()
    z = ep["z_test"]
    nlls, _, y_nlls = _run(monkeypatch, z.clone())
    # R = I and m = z: copula = 0.5 * (0 + 0 - z'z) / N; the marginal is untouched.
    expected = -0.5 * float((z**2).sum()) / _N
    assert nlls["gp_withmean_rbf"] == pytest.approx(expected, abs=1e-5)
    assert y_nlls["gp_withmean_rbf"]["copula"] == pytest.approx(expected, abs=1e-5)
    assert y_nlls["gp_withmean_rbf"]["marginal"] == pytest.approx(y_nlls["gp_zeromean_rbf"]["marginal"])
