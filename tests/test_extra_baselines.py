"""Optional eval baselines: statistical fits, their isolated caches, and the table rows."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import torch

import eval.baselines.extra as extra
from eval.baselines.statistical import STAT_METHODS, _mvt_logpdf, _sinh_arcsinh, fit_statistical_baseline
from eval.runners.eval_tables import _extra_rows_total, _extra_rows_z


def _gp_episode(P: int = 40, N: int = 20, d: int = 2, seed: int = 0, warp: bool = False) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(P + N, d, generator=g, dtype=torch.float64)
    D2 = torch.cdist(X, X).square()
    K = torch.exp(-0.5 * D2 / 0.8**2) + 1e-2 * torch.eye(P + N, dtype=torch.float64)
    y = torch.linalg.cholesky(K) @ torch.randn(P + N, generator=g, dtype=torch.float64)
    if warp:
        y = torch.exp(1.2 * y)
    return {
        "x_norm_train": X[:P].float(),
        "y_train": y[:P].float(),
        "x_norm_test": X[P:].float(),
        "y_test": y[P:].float(),
        "z_test": torch.randn(N, generator=g),
    }


@pytest.mark.parametrize("method", STAT_METHODS)
def test_statistical_method_scores(method: str) -> None:
    ep = _gp_episode()
    res = fit_statistical_baseline(
        method, ep["x_norm_train"], ep["y_train"], ep["x_norm_test"], ep["y_test"], n_restarts=1, max_iter=60
    )
    parts = res["y_nll"]
    assert all(math.isfinite(parts[k]) for k in ("total", "marginal", "copula"))
    assert parts["total"] == pytest.approx(parts["marginal"] + parts["copula"])
    # Smooth GP data: every method must beat an independent Gaussian on the context moments.
    yq, yc = ep["y_test"].double(), ep["y_train"].double()
    indep = -torch.distributions.Normal(yc.mean(), yc.std()).log_prob(yq).mean()
    assert parts["total"] < float(indep) - 0.3
    if method in ("kriging_reml", "warped_gp"):
        R = res["R"]
        torch.testing.assert_close(torch.diagonal(R), torch.ones(R.shape[0]), atol=1e-5, rtol=0)
    else:
        assert "R" not in res


def test_warped_gp_beats_kriging_on_lognormal_field() -> None:
    ep = _gp_episode(P=80, N=40, seed=3, warp=True)
    args = (ep["x_norm_train"], ep["y_train"], ep["x_norm_test"], ep["y_test"])
    warped = fit_statistical_baseline("warped_gp", *args, n_restarts=2, max_iter=100)["y_nll"]["total"]
    krig = fit_statistical_baseline("kriging_reml", *args, n_restarts=2, max_iter=100)["y_nll"]["total"]
    assert warped < krig


def test_mvt_density_integrates_to_one() -> None:
    grid = torch.linspace(-60.0, 60.0, 200001, dtype=torch.float64)
    S = torch.tensor([[2.0]], dtype=torch.float64)
    nu = torch.tensor(3.5, dtype=torch.float64)
    lp = torch.stack([_mvt_logpdf(g.reshape(1), S, nu)[0] for g in grid[::50]])
    mass = torch.trapezoid(lp.exp(), grid[::50])
    assert abs(float(mass) - 1.0) < 2e-3


def test_sinh_arcsinh_logdet() -> None:
    w = torch.tensor([0.3, -2.0, -0.5, 0.4], dtype=torch.float64)
    y = torch.linspace(-5, 5, 101, dtype=torch.float64).requires_grad_(True)
    g, logdet = _sinh_arcsinh(y, w)
    (grad,) = torch.autograd.grad(g.sum(), y)
    assert bool((grad > 0).all())
    torch.testing.assert_close(torch.log(grad), logdet)


class _Planned(NamedTuple):
    local_i: int
    ep_i: int
    cache_key: str
    ep: dict
    fit_seed: int


def test_extra_cache_is_isolated_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    real_fit = extra.fit_extra_entry

    def counting_fit(
        ep: dict, method: str, fit_seed: int, n_restarts: int, max_iter: int, prior_cfg: dict | None = None
    ) -> dict:
        calls.append(method)
        return real_fit(ep, method, fit_seed, n_restarts, max_iter, prior_cfg)

    monkeypatch.setattr(extra, "fit_extra_entry", counting_fit)
    plan = [_Planned(i, i, f"live:seed42:idx{i}", _gp_episode(P=20, N=10, seed=i), 7 + i) for i in range(2)]
    base_cache = str(tmp_path / "baseline_cache.pt")
    base_fp: dict[str, Any] = {"data_cfg": {"a": 1}, "seed": 42, "live_generate": True, "n_steps_mle": 1000}
    kw: dict[str, Any] = dict(n_restarts=1, max_iter=30, n_workers=1)

    out = extra.prefit_extra_baselines(["kriging_reml"], plan, base_cache, base_fp, **kw)
    assert calls == ["kriging_reml", "kriging_reml"]
    assert set(out["kriging_reml"]) == {p.cache_key for p in plan}
    # Only the method's own shard directory is written; the classical cache is untouched.
    assert sorted(os.listdir(tmp_path)) == ["baseline_cache.pt.extra-kriging_reml.d"]

    # A classical fitting setting changes: the extra cache is still valid (nothing refitted).
    calls.clear()
    fp2 = {**base_fp, "n_steps_mle": 2000}
    out2 = extra.prefit_extra_baselines(["kriging_reml", "tprocess"], plan, base_cache, fp2, **kw)
    assert calls == ["tprocess", "tprocess"]
    for key in out["kriging_reml"]:
        assert out2["kriging_reml"][key]["y_nlls"] == out["kriging_reml"][key]["y_nlls"]

    # A different episode stream (seed) is refitted.
    calls.clear()
    extra.prefit_extra_baselines(["kriging_reml"], plan, base_cache, {**base_fp, "seed": 1}, **kw)
    assert calls == ["kriging_reml", "kriging_reml"]

    nlls, R, y = extra.extra_episode_rows(out2, plan[0].cache_key, plan[0].ep)
    assert set(y) == {"kriging_reml", "tprocess"}
    assert set(nlls) == set(R) == {"kriging_reml"}


def test_extra_rows_in_tables() -> None:
    z_rows = [{"icl": 0.1, "kriging_reml": 0.2, "tprocess": float("nan"), "np_gnp": 0.3}]
    assert [k for k, _ in _extra_rows_z(z_rows)] == ["kriging_reml", "np_gnp"]
    nan3 = {"total": float("nan"), "marginal": float("nan"), "copula": float("nan")}
    t_rows = [{"icl": nan3, "tprocess": {"total": 1.0, "marginal": 1.0, "copula": 0.0}, "np_ar": nan3}]
    assert [k for k, _ in _extra_rows_total(t_rows)] == ["tprocess", "np_ar"]


def test_added_or_removed_data_cfg_keys_keep_cached_fits() -> None:
    from eval.baselines.classical import fingerprints_match

    stored = {"seed": 42, "data_cfg": {"P_max": 128, "scm_residual": {"enabled": False}}}
    added = {"seed": 42, "data_cfg": {"P_max": 128, "repit_overlay": None, "scm_residual": {"enabled": False, "x": 1}}}
    assert fingerprints_match(stored, added)
    assert not fingerprints_match(stored, {"seed": 42, "data_cfg": {"P_max": 64, "scm_residual": {"enabled": False}}})
    assert not fingerprints_match(stored, {**added, "seed": 1})
    # A key removed from the config since does not invalidate it either.
    assert fingerprints_match(stored, {"seed": 42, "data_cfg": {"scm_residual": {"enabled": False}}})


def test_kriging_with_constant_and_collinear_features() -> None:
    """A feature constant over the context (all-ocean land-sea mask) or collinear with another one."""
    ep = _gp_episode(P=40, N=20, d=2, seed=5)
    Xc, Xq = ep["x_norm_train"], ep["x_norm_test"]
    Xc = torch.cat([Xc, torch.zeros(40, 1), 2.0 * Xc[:, :1]], 1)
    Xq = torch.cat([Xq, torch.zeros(20, 1), 2.0 * Xq[:, :1]], 1)
    res = fit_statistical_baseline("kriging_reml", Xc, ep["y_train"], Xq, ep["y_test"], n_restarts=1, max_iter=60)
    assert math.isfinite(res["y_nll"]["total"])


def test_cached_score_gets_fresh_optional_rows() -> None:
    from eval.runners.episode_scoring import with_optional_rows

    nan3 = {"total": float("nan"), "marginal": float("nan"), "copula": float("nan")}
    cached: dict[str, Any] = {
        "nlls": {"icl": 0.1, "np_old": 0.5},
        "total_nlls": {"icl": {"total": 1.0, "marginal": 1.0, "copula": 0.0}, "np_old": nan3, "tprocess": nan3},
        "meta": {"ep_i": 3},
    }
    rows: tuple[dict[str, float], dict[str, torch.Tensor], dict[str, dict[str, float]]] = (
        {"np_new": 0.2},
        {},
        {"np_new": {"total": 0.7, "marginal": 0.8, "copula": -0.1}},
    )
    out = with_optional_rows(cached, rows)
    assert set(out["nlls"]) == {"icl", "np_new"}
    assert set(out["total_nlls"]) == {"icl", "np_new"}
    assert out["meta"] == {"ep_i": 3}
    assert cached["total_nlls"].keys() == {"icl", "np_old", "tprocess"}  # not mutated


def test_results_cache_ignores_optional_row_settings(tmp_path: Path) -> None:
    from eval.results import load_results_cache, save_results_cache

    path = str(tmp_path / "r.json")
    save_results_cache(path, {"seed": 1, "neural_process": ["a"]}, {"0": {"x": 1}})
    assert load_results_cache(path, {"seed": 1}, ignore_keys=("extra", "neural_process")) == {"0": {"x": 1}}
    assert load_results_cache(path, {"seed": 2}, ignore_keys=("extra", "neural_process")) == {}
    assert load_results_cache(path, {"seed": 1}) == {}


def test_warp_tails_are_not_lighter_than_gaussian() -> None:
    """g(y) grows at most linearly, so a target far outside the context costs a bounded NLL."""
    w = torch.tensor([0.0, -8.0, 0.0, -8.0], dtype=torch.float64)  # delta -> 1, the identity
    y = torch.tensor([1e3], dtype=torch.float64)
    g, _ = _sinh_arcsinh(y, w)
    assert float(g) <= 1e3 * 1.01


def test_np_scores_are_cached_once_per_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import copula_inter.neural_process.checkpoint as np_ckpt
    from copula_inter.neural_process.model import NPConfig, TransformerNP

    torch.manual_seed(0)
    ckpt = str(tmp_path / "np" / "step_0000001.pt")
    np_ckpt.save_np_checkpoint(
        ckpt, TransformerNP(NPConfig(head="gcnp", d_max=4, dim=16, depth=1, n_heads=2, rank=2)), 1
    )
    loads: list[str] = []
    real_load = np_ckpt.load_np

    def counting_load(path: str, device: str | torch.device = "cpu") -> Any:
        loads.append(path)
        return real_load(path, device)

    monkeypatch.setattr(np_ckpt, "load_np", counting_load)
    plan = [_Planned(i, i, f"live:seed42:idx{i}", _gp_episode(P=12, N=6, seed=i), 7 + i) for i in range(2)]
    base_cache = str(tmp_path / "baseline_cache.pt")
    base_fp: dict[str, Any] = {"data_cfg": {"a": 1}, "seed": 42, "live_generate": True}
    dev = torch.device("cpu")

    out = extra.prefit_np_baselines([f"t={ckpt}"], plan, base_cache, base_fp, dev)
    assert loads == [ckpt] and set(out["np_t"]) == {p.cache_key for p in plan}
    (cache_dir,) = [d for d in os.listdir(tmp_path) if d.startswith("baseline_cache.pt.extra-np_t-")]
    assert cache_dir.endswith(".d")
    # Second run: every episode comes from the cache, the checkpoint is not even loaded.
    loads.clear()
    out2 = extra.prefit_np_baselines([f"t={ckpt}"], plan, base_cache, base_fp, dev)
    assert loads == []
    for key in out["np_t"]:
        assert out2["np_t"][key]["y_nlls"] == out["np_t"][key]["y_nlls"]
    nlls, R, y = extra.extra_episode_rows(out2, plan[0].cache_key, plan[0].ep)
    assert set(nlls) == set(R) == set(y) == {"np_t"}
    assert math.isfinite(y["np_t"]["total"])
    # New weights under the same label: a separate cache, everything rescored.
    torch.manual_seed(1)
    np_ckpt.save_np_checkpoint(
        ckpt, TransformerNP(NPConfig(head="gcnp", d_max=4, dim=16, depth=1, n_heads=2, rank=2)), 1
    )
    extra.prefit_np_baselines([f"t={ckpt}"], plan, base_cache, base_fp, dev)
    assert loads == [ckpt]


def test_auto_expands_to_saved_methods_and_registered_nps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_cache = str(tmp_path / "baseline_cache.pt")
    assert extra.expand_extra_methods(["auto"], base_cache) == []
    os.makedirs(f"{base_cache}.extra-tprocess.d")
    assert extra.expand_extra_methods(["auto"], base_cache) == ["tprocess"]
    assert extra.expand_extra_methods(["auto"], None) == []
    assert extra.expand_extra_methods(["kriging_reml"], base_cache) == ["kriging_reml"]

    present = str(tmp_path / "a.pt")
    Path(present).write_bytes(b"")
    monkeypatch.setattr(extra, "np_auto_families", lambda domain: ["np-a-gp", "np-b-gp"])
    monkeypatch.setattr(extra, "resolve_np_checkpoint", lambda f: present if f == "np-a-gp" else str(tmp_path / "b.pt"))
    assert extra.expand_np_tokens(["auto"], "synthetic", base_cache) == ["a-gp=np-a-gp"]
    assert extra.expand_np_tokens(["auto"], "synthetic", None) == []
    assert extra.expand_np_tokens(["x=y.pt"], "synthetic", base_cache) == ["x=y.pt"]


def test_registered_np_families_have_a_domain_and_label() -> None:
    from copula_inter.checkpoint_registry import NP_DOMAINS, NP_FAMILIES, np_auto_families

    for name, entry in NP_FAMILIES.items():
        assert entry["domain"] in NP_DOMAINS and entry["label"], name
    assert "np-gcnp-scm" in np_auto_families("synthetic") and "np-gcnp-era5ft" in np_auto_families("era5")
    assert "np-gcnp-mix-gp" not in np_auto_families("synthetic")
    assert extra.extra_row_label("np_gcnp-scm") == "Neural process: GCNP, spline (SCM prior)"
