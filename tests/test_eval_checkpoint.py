"""Tests for eval/baselines/classical.py and eval/runners/eval_checkpoint.py on tiny live GP episodes with a fake ICL model."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf
from pytest import MonkeyPatch

_TESTS = os.path.dirname(os.path.abspath(__file__))

from copula_inter.data.gp_episodes import generate_gp_batch
from copula_inter.marginal.pit import _kernel_fn_from_task, gp_analytical_posterior
from eval.baselines.classical import (
    baseline_fingerprint,
    corr_nll_single,
    episode_cache_key,
    eval_baselines_episode,
    load_baseline_cache,
    save_baseline_cache,
    save_baseline_entry,
)
from eval.baselines.prefit import (
    _pool_decode_tensors,
    _pool_encode_tensors,
    _PoolTensor,
    _prefit_baselines_parallel,
)
from eval.runners.episode_scoring import _eval_icl_episode
from eval.runners.eval_args import EvalSpec

_TINY_DATA_CFG = {
    "d_features": 1,
    "P_min": 5,
    "P_max": 8,
    "N_min": 4,
    "N_max": 6,
    "n_tasks": 4,
    "l_min": 0.5,
    "l_max": 1.5,
    "alpha2_min": 0.5,
    "alpha2_max": 1.5,
    "noise_min": 0.05,
    "noise_max": 0.2,
}


@pytest.fixture(scope="module")
def tiny_episode() -> dict[str, torch.Tensor]:
    cfg = OmegaConf.create({"seed": 0, "data": dict(_TINY_DATA_CFG)})
    torch.manual_seed(0)
    return generate_gp_batch(cfg, B=1, device="cpu", return_kernel_metadata=True)[0]


class _FakeICLModel(torch.nn.Module):
    """Stands in for CopulaTabICL: forward(batch) -> {"W", "s"}, ignoring the batch."""

    def __init__(self, n_test: int, rank: int) -> None:
        super().__init__()
        self.W = torch.randn(1, n_test, rank) * 0.3
        self.s = torch.randn(1, n_test)
        self._dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch: dict) -> dict:
        return {"W": self.W, "s": self.s}


def _assert_valid_correlation(R: torch.Tensor, n: int, atol: float = 1e-3) -> None:
    assert R.shape == (n, n)
    assert torch.allclose(R, R.T, atol=atol)
    assert torch.allclose(R.diagonal(), torch.ones(n), atol=1e-2)


def _contains_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_tensor(item) for item in value)
    return False


def test_pool_episode_payload_encodes_nested_metadata_tensors() -> None:
    """Pool payloads contain no tensors, including inside kernel_component_params."""
    episode: dict[str, Any] = {
        "x_norm_train": torch.tensor([[1.0]]),
        "kernel_component_params": [
            {"l": torch.tensor([0.5]), "nested": (torch.tensor([2.0]),)},
        ],
    }

    payload = _pool_encode_tensors(episode)

    assert not _contains_tensor(payload)
    assert isinstance(payload["x_norm_train"], _PoolTensor)
    assert isinstance(payload["kernel_component_params"][0]["l"], _PoolTensor)

    restored = _pool_decode_tensors(payload)
    assert _contains_tensor(restored)
    assert torch.equal(restored["x_norm_train"], episode["x_norm_train"])
    assert torch.equal(
        restored["kernel_component_params"][0]["nested"][0],
        episode["kernel_component_params"][0]["nested"][0],
    )


def test_parallel_prefit_accepts_nested_tensor_metadata(tiny_episode: dict[str, torch.Tensor], tmp_path: Path) -> None:
    """The spawned pool transports episodes with nested tensor metadata."""
    episode: dict[str, Any] = dict(tiny_episode)
    episode["kernel_component_params"] = [{"l": torch.tensor([0.5])}]
    fitted: dict[str, Any] = {}
    _prefit_baselines_parallel(
        pending=[("nested-metadata", 7, episode)],
        fit_kwargs={
            "icl_rank": 2,
            "n_steps_mle": 1,
            "lr_mle": 0.1,
            "n_steps_dkl": 1,
            "lr_dkl": 0.1,
            "n_steps_per_ep": 1,
            "patience_per_ep": 1,
            "oracle_mode": "prior",
            "n_restarts_mle": 1,
            "n_restarts_dkl": 1,
        },
        n_workers=1,
        cache_path=None,
        fingerprint={},
        fitted=fitted,
    )

    assert "nested-metadata" in fitted
    assert all(isinstance(R, torch.Tensor) for R in fitted["nested-metadata"]["R_dict"].values())


def test_eval_baselines_episode_runs_and_returns_valid_correlations(tiny_episode: dict[str, torch.Tensor]) -> None:
    """Every baseline fits (or falls back) on a tiny episode with finite NLLs and valid correlation matrices."""
    n_test = tiny_episode["x_norm_test"].shape[0]

    nlls, R_dict, y_space_nlls = eval_baselines_episode(
        ep=tiny_episode,
        icl_rank=2,
        n_steps_mle=3,
        lr_mle=0.1,
        n_steps_dkl=3,
        lr_dkl=0.1,
        n_steps_per_ep=3,
        patience_per_ep=2,
        device=torch.device("cpu"),
        oracle_mode="prior",
        n_restarts_mle=1,
    )

    expected_keys = {
        "independence",
        "gp_prior_rbf",
        "gp_mle_rbf",
        "gp_mle_ard_rbf",
        "gp_mle_matern32",
        "gp_mle_ard_matern32",
        "gp_mle_periodic",
        "gp_mle_ard_periodic",
        "gp_mle_rq",
        "gp_mle_ard_rq",
        "gp_mle_dot_product",
        "gp_mle_polynomial",
        "dkl_rbf",
        "dkl_matern32",
        "dkl_rq",
        "dkl_dot_product",
        "per_ep_transformer",
        "gp_evidence",
        "gp_laplace",
    }
    # y_space_nlls excludes the unfitted references.
    expected_y_keys = expected_keys - {"independence", "gp_prior_rbf"}
    assert expected_keys <= nlls.keys()
    assert expected_keys <= R_dict.keys()
    assert expected_y_keys <= y_space_nlls.keys()

    assert abs(nlls["independence"]) < 1e-3
    _assert_valid_correlation(R_dict["independence"], n_test)

    # Every method gives a finite NLL and a valid R.
    for method in expected_keys:
        assert torch.isfinite(torch.tensor(nlls[method])), f"{method} produced a non-finite NLL"
        _assert_valid_correlation(R_dict[method], n_test)
    for method in expected_y_keys:
        parts = y_space_nlls[method]
        assert set(parts.keys()) == {"total", "marginal", "copula"}
        for part_name, val in parts.items():
            assert torch.isfinite(torch.tensor(val)), f"{method}'s {part_name} Y-space NLL is non-finite"
        # total = marginal + copula exactly.
        assert parts["total"] == pytest.approx(parts["marginal"] + parts["copula"], abs=1e-3)
    # gp_evidence copies one gp_mle_* row; the mixture has a total only.
    gp_rows = {k: v for k, v in y_space_nlls.items() if k.startswith("gp_mle_")}
    for sel in ("gp_evidence", "gp_laplace"):
        assert y_space_nlls[sel] in gp_rows.values()
        assert math.isfinite(y_space_nlls[f"{sel}_mix"]["total"])
        assert math.isnan(y_space_nlls[f"{sel}_mix"]["copula"])


def test_eval_baselines_episode_posterior_constant_mean(tiny_episode: dict[str, torch.Tensor]) -> None:
    """The default eval setting (posterior, constant mean) fits every GP row with finite, consistent parts."""
    _, R_dict, y_space_nlls = eval_baselines_episode(
        ep=tiny_episode,
        icl_rank=2,
        n_steps_mle=3,
        lr_mle=0.1,
        n_steps_dkl=3,
        lr_dkl=0.1,
        n_steps_per_ep=3,
        patience_per_ep=2,
        device=torch.device("cpu"),
        oracle_mode="posterior",
        n_restarts_mle=1,
        gp_mean="constant",
    )
    n_test = tiny_episode["x_norm_test"].shape[0]
    for method in ("gp_mle_rbf", "gp_mle_ard_matern32", "dkl_rbf", "gp_evidence"):
        _assert_valid_correlation(R_dict[method], n_test)
        parts = y_space_nlls[method]
        assert all(math.isfinite(v) for v in parts.values()), method
        assert parts["total"] == pytest.approx(parts["marginal"] + parts["copula"], abs=1e-3)


def test_eval_icl_episode_scores_against_oracle(tiny_episode: dict[str, torch.Tensor]) -> None:
    n_test = tiny_episode["x_norm_test"].shape[0]
    fake_model = _FakeICLModel(n_test=n_test, rank=2)

    nlls, R_dict, R_oracle, y_space_nlls, icl_y_parts = _eval_icl_episode(
        ep=tiny_episode,
        icl_model=fake_model,
        device=torch.device("cpu"),
    )

    assert set(nlls.keys()) == {"icl", "oracle"}
    assert torch.isfinite(torch.tensor(nlls["icl"]))
    assert torch.isfinite(torch.tensor(nlls["oracle"]))
    _assert_valid_correlation(R_dict["icl"], n_test)
    # The z-space oracle is the known-theta posterior correlation, not the generator's prior R_star.
    assert R_oracle is not None
    R_post = gp_analytical_posterior(tiny_episode)["R_post"]
    assert torch.allclose(R_oracle, R_post)
    assert torch.equal(R_dict["oracle"], R_oracle)
    assert torch.equal(R_dict["oracle_prior"], tiny_episode["R_star"])
    assert nlls["oracle"] == pytest.approx(corr_nll_single(R_post, tiny_episode["z_test"]))
    # Without a marginal PIT there is no ICL Y-space NLL.
    assert set(icl_y_parts.keys()) == {"total", "marginal", "copula"}
    for val in icl_y_parts.values():
        assert torch.isnan(torch.tensor(val))
    # Oracle prior/posterior splits are available and consistent.
    for key in ("prior", "posterior"):
        parts = y_space_nlls[key]
        assert set(parts.keys()) == {"total", "marginal", "copula"}
        for val in parts.values():
            assert torch.isfinite(torch.tensor(val))
        assert parts["total"] == pytest.approx(parts["marginal"] + parts["copula"], abs=1e-3)


def test_eval_icl_episode_with_tabicl_pit_populates_total_nll(tiny_episode: dict[str, torch.Tensor]) -> None:
    """With a marginal PIT, icl_y_parts is finite and total = marginal + copula."""
    n_train = tiny_episode["x_norm_train"].shape[0]
    n_test = tiny_episode["x_norm_test"].shape[0]
    fake_model = _FakeICLModel(n_test=n_test, rank=2)

    z_test = torch.randn(n_test)
    tabicl_pit = {
        "z_train": torch.randn(n_train),
        "z_test": z_test,
        # Standard-normal log-density as a stand-in marginal.
        "log_pdf_test": -0.5 * (z_test**2 + math.log(2 * math.pi)),
    }

    _, _, _, _, icl_y_parts = _eval_icl_episode(
        ep=tiny_episode,
        icl_model=fake_model,
        device=torch.device("cpu"),
        marginal_pit=tabicl_pit,
    )

    assert set(icl_y_parts.keys()) == {"total", "marginal", "copula"}
    for val in icl_y_parts.values():
        assert torch.isfinite(torch.tensor(val))
    assert icl_y_parts["total"] == pytest.approx(
        icl_y_parts["marginal"] + icl_y_parts["copula"],
        abs=1e-3,
    )


def test_gp_oracle_posterior_total_nll_bayes_optimal(tiny_episode: dict[str, torch.Tensor]) -> None:
    """The per-point oracle rows keep posterior <= prior."""
    post = gp_analytical_posterior(tiny_episode)
    assert post["nll_post"] <= post["nll_prior"] + 1e-6


def _near_duplicate_rbf_task(alpha2: float) -> dict:
    """Deterministic RBF task with two near-duplicate test points with different y, so Sigma_post needs the eigenvalue repair for any alpha2."""
    zero = torch.zeros(1)
    x_train = torch.tensor([[-1.0], [0.0], [1.0]])
    x_test = torch.tensor([[0.50000], [0.50001], [-0.7]])  # first two are near-duplicates
    return {
        "kernel": "rbf",
        "l": torch.tensor([0.3]),
        "alpha2": torch.tensor([alpha2]),
        "nugget": torch.tensor([1e-4]),
        "period": zero,
        "rq_alpha": zero,
        "power": zero,
        "l_b": zero,
        "alpha2_b": zero,
        "period_b": zero,
        "rq_alpha_b": zero,
        "power_b": zero,
        "kernel_feature_indices": torch.tensor([0]),
        "x_norm_train": x_train,
        "x_norm_test": x_test,
        "y_train": torch.tensor([0.5, -0.3, 0.8]),
        "y_test": torch.tensor([1.0, -1.0, 0.5]),  # near-duplicates disagree by 2.0
        "mu_star": torch.zeros(3),
    }


def test_gp_analytical_posterior_eig_floor_scale_invariant() -> None:
    """The eigenvalue floor scales with Sigma_post, so a large-alpha2 repaired episode gets a sensible NLL.

    The near-duplicate test points leave Sigma_post an eigenvalue (~0.04) that
    is zero at its scale (~1e8): below eig_floor * scale, so the floor fires.
    """
    task = _near_duplicate_rbf_task(alpha2=1e8)
    post = gp_analytical_posterior(task)
    n = task["x_norm_test"].shape[0]

    assert post["min_eig"] < 1e-6 * post["Sigma_post"].double().diagonal().max().item()
    assert post["repaired"], "eigenvalue floor should have fired"
    # The scale-invariant floor gives ~7.8 nats/point here; 50 catches a regression.
    assert post["nll_post"] / n < 50.0


def test_gp_analytical_posterior_eig_floor_nugget_bound() -> None:
    """The eigenvalue floor is never below the nugget (small-scale Sigma_post, alpha2=1e-2).

    Two identical test points make Sigma_post's least eigenvalue the nugget in
    exact arithmetic, so the test sits on the floor. Whether rounding lands it
    just below (repaired) or just above (kept) depends on the float path (the
    kernels are float64 since the exact-posterior fix), so the test checks the
    setup reaches the floor and the post-repair bound, not whether repair fired.
    """
    task = _near_duplicate_rbf_task(alpha2=1e-2)
    task["x_norm_test"] = torch.tensor([[0.5], [0.5], [-0.7]])
    kernel_fn, nugget = _kernel_fn_from_task(task)
    x_train = task["x_norm_train"].double()
    L_ff = torch.linalg.cholesky(kernel_fn(x_train, x_train) + nugget * torch.eye(3, dtype=torch.float64))
    task["_L_ff"] = L_ff.float()
    task["_alpha"] = torch.cholesky_solve(task["y_train"].double().unsqueeze(-1), L_ff).squeeze(-1).float()
    post = gp_analytical_posterior(task)

    assert post["min_eig"] == pytest.approx(nugget, rel=1e-6), (
        "the duplicate test points should put the least eigenvalue on the nugget"
    )

    Sigma_post = post["Sigma_post"].double()
    repaired_min_eig = torch.linalg.eigvalsh(Sigma_post).min().item()
    assert repaired_min_eig >= 1e-4 - 1e-9, "post-repair eigenvalues must respect the nugget lower bound"


def test_baseline_cache_round_trip(tiny_episode: dict[str, torch.Tensor], tmp_path: Path) -> None:
    """save_baseline_cache / load_baseline_cache round-trip on a matching fingerprint and miss otherwise."""
    cache_path = str(tmp_path / "baseline_cache.pt")

    fingerprint = baseline_fingerprint(
        OmegaConf.create({"data": dict(_TINY_DATA_CFG)}),
        live_generate=True,
        dataset_dir=None,
        seed=0,
        icl_rank=2,
        oracle_mode="prior",
        n_steps_mle=3,
        lr_mle=0.1,
        n_restarts_mle=1,
        n_steps_dkl=3,
        lr_dkl=0.1,
        n_steps_per_ep=3,
        patience_per_ep=2,
    )

    nlls, R_dict, y_space_nlls = eval_baselines_episode(
        ep=tiny_episode,
        icl_rank=2,
        n_steps_mle=3,
        lr_mle=0.1,
        n_steps_dkl=3,
        lr_dkl=0.1,
        n_steps_per_ep=3,
        patience_per_ep=2,
        device=torch.device("cpu"),
        oracle_mode="prior",
        n_restarts_mle=1,
    )
    key = episode_cache_key(live_generate=True, dataset_dir=None, seed=0, ep_i=0)
    save_baseline_cache(
        cache_path,
        fingerprint,
        {key: {"nlls": nlls, "R_dict": R_dict, "y_nlls": y_space_nlls}},
    )

    reloaded = load_baseline_cache(cache_path, fingerprint)
    assert key in reloaded
    assert reloaded[key]["nlls"] == nlls
    # nan-aware: the BIC mixture row has no marginal/copula split.
    assert reloaded[key]["y_nlls"].keys() == y_space_nlls.keys()
    for method, parts in y_space_nlls.items():
        assert reloaded[key]["y_nlls"][method] == pytest.approx(parts, nan_ok=True)
    for method, R in R_dict.items():
        assert torch.equal(reloaded[key]["R_dict"][method], R)

    # A different fingerprint (e.g. changed n_steps_mle) must miss entirely.
    other_fingerprint = baseline_fingerprint(
        OmegaConf.create({"data": dict(_TINY_DATA_CFG)}),
        live_generate=True,
        dataset_dir=None,
        seed=0,
        icl_rank=2,
        oracle_mode="prior",
        n_steps_mle=99,
        lr_mle=0.1,
        n_restarts_mle=1,
        n_steps_dkl=3,
        lr_dkl=0.1,
        n_steps_per_ep=3,
        patience_per_ep=2,
    )
    assert load_baseline_cache(cache_path, other_fingerprint) == {}


def test_real_data_cache_ignores_generator_config_and_pit_marginal(tmp_path: Path) -> None:
    """An ERA5 entry is reused across data_cfg and PIT-marginal changes, not across fitting changes or for synthetic runs."""
    cache_path = str(tmp_path / "baseline_cache.pt")
    era5 = {"corpus_dir": "/corpus", "grid_size": 24, "n_context": 30, "standardize_y": True}
    # As written before dbcca6d: the PIT marginal recorded, under the generator defaults of the day.
    stored = {
        "algo_version": 4,
        "data_cfg": {"split_mode_probs": {"random": 1.0}},
        "icl_rank": 128,
        "n_steps_mle": 1000,
        "era5": {**era5, "pit_k_folds": 10, "pit_marginal": "tabicl", "pit_marginal_identity": {"amp": False}},
    }
    key = episode_cache_key(live_generate=False, dataset_dir=None, seed=42, ep_i=0, source="era5")
    save_baseline_entry(cache_path, stored, key, {"nlls": {}, "y_nlls": {}})

    current = {
        "algo_version": 4,
        "data_cfg": {"split_mode_probs": {"random": 0.25}},
        "icl_rank": 128,
        "n_steps_mle": 1000,
        "era5": dict(era5),
    }
    assert key in load_baseline_cache(cache_path, current)
    # A fitting setting or the episode geometry still invalidates the entry.
    assert load_baseline_cache(cache_path, {**current, "n_steps_mle": 999}) == {}
    assert load_baseline_cache(cache_path, {**current, "icl_rank": 32}) == {}
    assert load_baseline_cache(cache_path, {**current, "era5": {**era5, "grid_size": 16}}) == {}

    # Synthetic fingerprints still compare data_cfg: there it decides the episodes.
    synthetic = {key: value for key, value in stored.items() if key != "era5"}
    save_baseline_entry(cache_path, synthetic, "live:seed42:idx0", {"nlls": {}, "y_nlls": {}})
    synthetic_now = {key: value for key, value in current.items() if key != "era5"}
    assert "live:seed42:idx0" not in load_baseline_cache(cache_path, synthetic_now)


def test_failed_baseline_fit_still_yields_nan_parts_dict(
    tiny_episode: dict[str, torch.Tensor], monkeypatch: MonkeyPatch
) -> None:
    """A baseline whose fit raises records a {total, marginal, copula} NaN dict, not a bare float."""
    import eval.baselines.classical as classical

    real_fit = classical.fit_and_eval_gpytorch

    def fail_dkl_only(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        # Only DKL fits fail; GP-MLE still runs.
        if kwargs.get("feature_extractor_factory") is not None:
            raise RuntimeError("synthetic DKL failure")
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(classical, "fit_and_eval_gpytorch", fail_dkl_only)

    _, _, y_space_nlls = eval_baselines_episode(
        ep=tiny_episode,
        icl_rank=2,
        n_steps_mle=3,
        lr_mle=0.1,
        n_steps_dkl=3,
        lr_dkl=0.1,
        n_steps_per_ep=3,
        patience_per_ep=2,
        device=torch.device("cpu"),
        oracle_mode="prior",
        n_restarts_mle=1,
    )

    dkl_labels = [k for k in y_space_nlls if k.startswith("dkl_")]
    assert dkl_labels, "expected DKL baselines to be present in y_nlls"
    for label, parts in y_space_nlls.items():
        assert isinstance(parts, dict), f"{label} stored {type(parts).__name__}, not a dict"
        assert {"total", "marginal", "copula"} <= parts.keys(), label
    for label in dkl_labels:
        assert all(math.isnan(v) for v in y_space_nlls[label].values()), label


# The exact key set 42c0402's baseline_fingerprint produced. Live / ERA5 runs must keep it so the
# baseline caches written before the refactor (hours of fitting) stay valid.
_PRE_REFACTOR_FINGERPRINT_KEYS = {
    "algo_version",
    "data_cfg",
    "icl_rank",
    "live_generate",
    "dataset_dir",
    "seed",
    "oracle_mode",
    "n_steps_mle",
    "lr_mle",
    "n_restarts_mle",
    "n_steps_dkl",
    "lr_dkl",
    "n_restarts_dkl",
    "n_steps_per_ep",
    "patience_per_ep",
    "gp_val_select",
}


def _fingerprint(live_generate: bool, dataset_dir: str | None) -> dict:
    return baseline_fingerprint(
        OmegaConf.create({"data": dict(_TINY_DATA_CFG)}),
        live_generate=live_generate,
        dataset_dir=dataset_dir,
        seed=0,
        icl_rank=2,
        oracle_mode="prior",
        n_steps_mle=3,
        lr_mle=0.1,
        n_restarts_mle=1,
        n_steps_dkl=3,
        lr_dkl=0.1,
        n_steps_per_ep=3,
        patience_per_ep=2,
    )


def test_live_baseline_fingerprint_matches_pre_refactor_caches() -> None:
    fp = _fingerprint(live_generate=True, dataset_dir=None)
    assert set(fp) == _PRE_REFACTOR_FINGERPRINT_KEYS
    assert fp["algo_version"] == 4


def test_on_disk_baseline_fingerprint_tracks_dataset_content(tmp_path: Path) -> None:
    fp = _fingerprint(live_generate=False, dataset_dir=str(tmp_path))
    assert set(fp) == _PRE_REFACTOR_FINGERPRINT_KEYS | {"dataset_identity"}


def _eval_spec(tmp_path: Path, *overrides: str) -> EvalSpec:
    from eval.runners.eval_args import compose_eval_spec

    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"not loaded")
    return compose_eval_spec([f"ckpt={ckpt}", *overrides])


def test_ckpt_directory_is_pinned_to_its_latest_step(tmp_path: Path) -> None:
    """A run-directory ckpt must key caches on the step file it loads, not on the directory name."""
    from eval.runners.eval_args import compose_eval_spec

    run = tmp_path / "run"
    run.mkdir()
    (run / "step_0000010.pt").write_bytes(b"a")
    assert compose_eval_spec([f"ckpt={run}"]).ckpt == str(run / "step_0000010.pt")
    (run / "step_0000020.pt").write_bytes(b"b")
    assert compose_eval_spec([f"ckpt={run}"]).ckpt == str(run / "step_0000020.pt")


def _cache_fp(
    spec: EvalSpec,
    *,
    live_generate: bool = True,
    era5_geometry: dict | None = None,
    icl_rank: int = 2,
) -> dict:
    from eval.runners.eval_checkpoint import _baseline_cache_fingerprint

    return _baseline_cache_fingerprint(
        spec,
        OmegaConf.create({"data": dict(_TINY_DATA_CFG)}),
        live_generate=live_generate,
        dataset_dir=None,
        icl_rank=icl_rank,
        oracle_mode=spec.baselines.gp_predict,  # as run_evaluation passes it
        era5_geometry=era5_geometry,
        tabicl_pit_k_folds=5,
    )


def test_alternate_noncomposite_is_part_of_the_live_cache_identity(tmp_path: Path) -> None:
    # Since 2026-11-13 the default baselines (posterior, constant mean) differ from the old
    # caches' fits, so the default identity records gp_mean; the old settings keep the old key set.
    default = _cache_fp(_eval_spec(tmp_path))
    assert set(default) == _PRE_REFACTOR_FINGERPRINT_KEYS | {"gp_mean"}
    legacy = _cache_fp(_eval_spec(tmp_path, "baselines.gp_predict=prior", "baselines.gp_mean=zero"))
    assert set(legacy) == _PRE_REFACTOR_FINGERPRINT_KEYS
    assert legacy["oracle_mode"] == "prior" and default["oracle_mode"] == "posterior"
    assert _cache_fp(_eval_spec(tmp_path, "alternate_noncomposite=false")) != default


_ERA5_GEOMETRY = {
    "grid_size": 24,
    "n_context": 30,
    "box_deg_range": (5.0, 25.0),
    "vary_geometry": False,
    "grid_size_range": (8, 28),
    "n_context_frac_range": (0.05, 0.4),
    "max_months": None,
    "standardize_y": True,
}


def test_era5_cache_identity_ignores_the_pit_marginal(tmp_path: Path) -> None:
    """The cached fits see only the raw targets; z-space NLLs are rescored live, so neither the PIT
    marginal nor its precision is part of the baseline cache identity."""

    def era5_fp(*overrides: str) -> dict:
        spec = _eval_spec(tmp_path, "era5.enabled=true", *overrides)
        return _cache_fp(spec, live_generate=False, era5_geometry=_ERA5_GEOMETRY)["era5"]

    base = era5_fp()
    assert "pit_marginal_identity" not in base and "pit_k_folds" not in base and "pit_marginal" not in base
    assert era5_fp("marginal.tabicl_amp=false") == base


def test_cached_z_space_nlls_are_rescored_against_the_current_z_test() -> None:
    from eval.baselines.classical import corr_nll_single
    from eval.baselines.prefit import rescore_cached_nlls

    R = torch.tensor([[1.0, 0.6], [0.6, 1.0]])
    z_old, z_new = torch.tensor([0.1, -0.2]), torch.tensor([1.5, -1.0])
    cached = {"gp": corr_nll_single(R, z_old), "failed": float("nan")}
    out = rescore_cached_nlls(cached, {"gp": R, "failed": torch.eye(2)}, z_new)
    assert out["gp"] == pytest.approx(corr_nll_single(R, z_new))
    assert math.isnan(out["failed"])


def test_per_ep_rank_decouples_the_cache_from_the_copula_head(tmp_path: Path) -> None:
    assert _eval_spec(tmp_path).baselines.per_ep_rank is None  # follows the head, as before
    assert _eval_spec(tmp_path, "baselines.per_ep_rank=512").baselines.per_ep_rank == 512


def test_laplace_off_skips_its_rows_and_reuses_caches_without_them(tiny_episode: dict[str, torch.Tensor]) -> None:
    """baselines.laplace=false: no gp_laplace rows, and a cached entry lacking them is still valid."""
    from eval.baselines.classical import EXPECTED_BASELINE_KEYS, expected_baseline_keys
    from eval.baselines.prefit import _valid_cached_entry

    nlls, _, y_space_nlls = eval_baselines_episode(
        ep=tiny_episode,
        icl_rank=2,
        n_steps_mle=3,
        lr_mle=0.1,
        n_steps_dkl=3,
        lr_dkl=0.1,
        n_steps_per_ep=3,
        patience_per_ep=2,
        device=torch.device("cpu"),
        oracle_mode="posterior",
        gp_mean="constant",
        laplace=False,
    )
    assert "gp_laplace" not in nlls and "gp_laplace_mix" not in y_space_nlls
    entry = {"nlls": nlls, "y_nlls": y_space_nlls}
    assert _valid_cached_entry({"k": entry}, "k", 0, expected_baseline_keys(False)) is entry
    assert _valid_cached_entry({"k": entry}, "k", 0, expected_baseline_keys(True)) is None
    assert expected_baseline_keys(False) == EXPECTED_BASELINE_KEYS


def test_cached_fits_are_only_reused_for_the_same_episode(tiny_episode: dict[str, torch.Tensor]) -> None:
    """A cache key names an episode by seed and index; live generation differs across devices, so the
    entry's episode digest must match (entries without one, written earlier, are still accepted)."""
    from eval.baselines.classical import expected_baseline_keys
    from eval.baselines.prefit import _valid_cached_entry, episode_digest

    nlls = dict.fromkeys(expected_baseline_keys(False), 0.0)
    digest = episode_digest(tiny_episode)
    entry = {"nlls": nlls, "y_nlls": {}, "episode_digest": digest}
    keys = expected_baseline_keys(False)
    assert _valid_cached_entry({"k": entry}, "k", 0, keys, digest=digest) is entry
    other = {**tiny_episode, "y_test": tiny_episode["y_test"] + 0.1}
    assert episode_digest(other) != digest
    assert _valid_cached_entry({"k": entry}, "k", 0, keys, digest=episode_digest(other)) is None
    legacy = {"nlls": nlls, "y_nlls": {}}
    assert _valid_cached_entry({"k": legacy}, "k", 0, keys, digest=digest) is legacy
    # Float noise far below the rounding does not change the digest.
    assert episode_digest({**tiny_episode, "y_train": tiny_episode["y_train"] + 1e-7}) == digest


def test_baseline_cache_reuses_a_fit_across_devices_within_tolerance(tiny_episode: dict) -> None:
    """The same episode generated on another GPU (targets ~1e-6 apart, digest changed by rounding) reuses the
    stored fit; a different draw is refitted; an entry without stored targets keeps the digest rule."""
    from eval.baselines.classical import expected_baseline_keys
    from eval.baselines.prefit import _valid_cached_entry, episode_digest, episode_targets

    keys = expected_baseline_keys(False)
    nlls = dict.fromkeys(keys, 0.0)
    entry = {
        "nlls": nlls,
        "y_nlls": {},
        "episode_digest": "digest-on-another-gpu",
        "episode_targets": episode_targets(tiny_episode),
    }
    near = {**tiny_episode, "y_train": tiny_episode["y_train"] + 2e-6}
    assert _valid_cached_entry({"k": entry}, "k", 0, keys, digest=episode_digest(near), ep=near) is entry
    far = {**tiny_episode, "y_test": tiny_episode["y_test"] + 0.1}
    assert _valid_cached_entry({"k": entry}, "k", 0, keys, digest=episode_digest(far), ep=far) is None
    no_targets = {k: v for k, v in entry.items() if k != "episode_targets"}
    assert _valid_cached_entry({"k": no_targets}, "k", 0, keys, digest=episode_digest(near), ep=near) is None
