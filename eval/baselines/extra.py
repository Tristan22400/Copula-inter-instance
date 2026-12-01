"""Optional baselines added on top of the classical table, without touching its cache.

Two kinds, both switched on by eval_checkpoint settings:

    baselines.extra=[kriging_reml, warped_gp, tprocess, gp_bayes_is]
        Statistical baselines fitted per episode (eval/baselines/statistical.py) on the CPU
        pool. Each method has its OWN cache directory beside the classical one,
        <baselines.cache>.extra-<method>.d, with a fingerprint made of the episode's identity
        and that method's settings only. The classical shards are never read for these
        methods nor written, so turning a method on (or adding one later) refits nothing
        else, and EXPECTED_BASELINE_KEYS is unchanged.

    neural_process.ckpts=[<label>=<ckpt>, ...]
        Amortized TransformerNP checkpoints (copula_inter.neural_process), scored on the
        evaluation device; rows are named np_<label>. They depend on a checkpoint, like
        the icl row, so they enter the results-cache fingerprint, not a baseline cache.

Rows come back as eval_baselines_episode does: (copula NLL vs the shared z_test, R,
per-point Y-space parts in the episode's y units). Methods without a Gaussian copula
(tprocess, gp_bayes_is, the ar_spline and diag NPs) have no R and appear only in the
TOTAL tables. None of these rows enter the nested-CV best-of-baselines selection, so
best_baseline keeps its meaning across runs.
"""

from __future__ import annotations

import math
import os
import time
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from copula_inter.artifacts import artifact_identity
from copula_inter.baselines.gp_mle import _DEFAULT_PRIOR_CFG
from copula_inter.checkpoint_registry import resolve_np_checkpoint
from eval.baselines.classical import corr_nll_single, load_baseline_cache, save_baseline_entry
from eval.baselines.prefit import (
    _pool_decode_tensors,
    _pool_encode_tensors,
    _prefit_baselines_parallel,
    _valid_cached_entry,
    episode_digest,
    episode_targets,
)
from eval.baselines.statistical import STAT_METHODS, fit_statistical_baseline
from eval.results import NAN_PARTS

if TYPE_CHECKING:
    from copula_inter.neural_process.model import TransformerNP

__all__ = [
    "EXTRA_ALGO_VERSIONS",
    "EXTRA_LABELS",
    "STAT_METHODS",
    "extra_cache_path",
    "extra_episode_rows",
    "extra_fingerprint",
    "extra_row_label",
    "fit_extra_entry",
    "is_extra_key",
    "load_np_models",
    "np_episode_rows",
    "np_fingerprint",
    "prefit_extra_baselines",
]

# Per method: bump when its fit changes in a way its settings do not capture (refits that method only).
EXTRA_ALGO_VERSIONS = {"kriging_reml": 2, "warped_gp": 1, "tprocess": 1, "gp_bayes_is": 1}

EXTRA_LABELS = {
    "kriging_reml": "Universal kriging (REML; Matern/RBF picked on context)",
    "warped_gp": "Warped GP / trans-Gaussian kriging (sinh-arcsinh)",
    "tprocess": "Student-t process",
    "gp_bayes_is": "Bayesian GP (hyperparameter posterior, IS mixture)",
}

# Fingerprint keys that identify the episodes (not how the classical baselines were fitted).
_EPISODE_IDENTITY_KEYS = (
    "data_cfg",
    "live_generate",
    "dataset_dir",
    "dataset_identity",
    "seed",
    "alternate_noncomposite",
    "era5",
    "real",
)

# prior_cfg keys the statistical fits read (gp_mle's hyperprior constants).
_PRIOR_KEYS = frozenset(_DEFAULT_PRIOR_CFG)

_BaselineResults = tuple[dict[str, float], dict[str, Tensor], dict[str, dict[str, float]]]


def is_extra_key(key: str) -> bool:
    """Whether a row key belongs to an optional baseline of this module."""
    return key in EXTRA_LABELS or key.startswith("np_")


def extra_row_label(key: str) -> str:
    """Table label of an optional row."""
    if key in EXTRA_LABELS:
        return EXTRA_LABELS[key]
    if key.startswith("np_"):
        return f"Neural process: {key[3:]}"
    return key


def extra_cache_path(base_cache: str | None, method: str) -> str | None:
    """<base_cache>.extra-<method> (its shards in <...>.d/), or None when caching is off."""
    return None if base_cache is None else f"{base_cache}.extra-{method}"


def extra_fingerprint(base_fp: dict, method: str, settings: dict[str, Any]) -> dict:
    """The episode-identity part of the classical fingerprint, plus this method and its settings.

    The "era5" / "real" sub-dicts and "data_cfg" keep their names so that
    classical.fingerprints_match applies the same real-data rules.
    """
    fp = {k: base_fp[k] for k in _EPISODE_IDENTITY_KEYS if k in base_fp}
    fp["extra_method"] = method
    fp["extra_algo_version"] = EXTRA_ALGO_VERSIONS[method]
    fp["extra_settings"] = dict(settings)
    return fp


def fit_extra_entry(
    ep: dict, method: str, fit_seed: int, n_restarts: int, max_iter: int, prior_cfg: dict | None = None
) -> dict:
    """Fit one statistical method on one episode; a cache entry (failures recorded as NaN rows)."""
    t0 = time.time()
    try:
        res = fit_statistical_baseline(
            method,
            ep["x_norm_train"],
            ep["y_train"],
            ep["x_norm_test"],
            ep["y_test"],
            n_restarts=n_restarts,
            max_iter=max_iter,
            seed=fit_seed,
            prior_cfg=prior_cfg,
        )
    except Exception as exc:
        print(f"  [{method}] failed: {exc}")
        res = {"y_nll": NAN_PARTS.copy(), "info": {"error": str(exc)}}
    z_test = ep["z_test"].detach().cpu().double()
    nlls: dict[str, float] = {}
    R_dict: dict[str, Tensor] = {}
    if "R" in res:
        R = res["R"]
        R_dict[method] = R
        nlls[method] = corr_nll_single(R.double(), z_test)
    else:
        nlls[method] = float("nan")
    info = dict(res.get("info", {}))
    info["fit_seconds"] = time.time() - t0
    return {
        "nlls": nlls,
        "R_dict": R_dict,
        "y_nlls": {method: res["y_nll"]},
        "info": info,
        "episode_digest": episode_digest(ep),
        "episode_targets": episode_targets(ep),
    }


def _fit_extra_task(payload: tuple) -> tuple:
    """Pool worker (spawn): fit one method on one episode, one BLAS thread."""
    cache_key, ep, fit_seed, kwargs = payload
    import torch as _torch

    _torch.set_num_threads(1)
    ep = _pool_decode_tensors(ep)
    try:
        entry = fit_extra_entry(ep, fit_seed=fit_seed, **kwargs)
    except Exception as exc:  # pragma: no cover - defensive
        import traceback

        return cache_key, None, f"{exc}\n{traceback.format_exc()}"
    return cache_key, _pool_encode_tensors(entry), None


def prefit_extra_baselines(
    methods: list[str],
    episode_plan: list[Any],
    base_cache: str | None,
    base_fp: dict,
    n_restarts: int,
    max_iter: int,
    n_workers: int,
    refresh: bool = False,
    prior_cfg: dict | None = None,
) -> dict[str, dict[str, dict]]:
    """{method: {cache_key: entry}} for every planned episode: cached entries, then fits of the rest.

    episode_plan items expose cache_key, ep_i, ep and fit_seed (eval_inputs._PlannedEpisode).
    """
    out: dict[str, dict[str, dict]] = {}
    # The hyperprior constants enter explicitly: on real data the fingerprint comparison drops data_cfg.
    prior = {k: v for k, v in (prior_cfg or {}).items() if k in _PRIOR_KEYS}
    settings = {"n_restarts": n_restarts, "max_iter": max_iter, "prior": prior}
    for method in methods:
        if method not in STAT_METHODS:
            raise ValueError(f"unknown extra baseline {method!r}; expected one of {STAT_METHODS}")
        path = extra_cache_path(base_cache, method)
        fp = extra_fingerprint(base_fp, method, settings)
        entries = load_baseline_cache(path, fp) if (path is not None and not refresh) else {}
        fitted: dict[str, dict] = {}
        for p in episode_plan:
            entry = _valid_cached_entry(
                entries, p.cache_key, p.ep_i, frozenset({method}), digest=episode_digest(p.ep), ep=p.ep
            )
            if entry is not None:
                fitted[p.cache_key] = entry
        pending = [(p.cache_key, p.fit_seed, p.ep) for p in episode_plan if p.cache_key not in fitted]
        print(
            f"\nExtra baseline {method}: {len(fitted)} episode(s) reused from cache"
            + (f" ({path}.d)" if path else "")
            + f", {len(pending)} to fit"
        )
        kwargs = {"method": method, "n_restarts": n_restarts, "max_iter": max_iter, "prior_cfg": prior}
        if pending and n_workers > 1:
            _prefit_baselines_parallel(pending, kwargs, n_workers, path, fp, fitted, task=_fit_extra_task)
        else:
            prev = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                for key, fit_seed, ep in pending:
                    ep_cpu = {k: (v.detach().cpu() if isinstance(v, Tensor) else v) for k, v in ep.items()}
                    entry = fit_extra_entry(ep_cpu, method, fit_seed, n_restarts, max_iter, prior)
                    fitted[key] = entry
                    if path is not None:
                        save_baseline_entry(path, fp, key, entry)
            finally:
                torch.set_num_threads(prev)
        out[method] = fitted
    return out


def extra_episode_rows(extra_fitted: dict[str, dict[str, dict]], cache_key: str, ep: dict) -> _BaselineResults:
    """One episode's statistical rows; z-space NLLs rescored against this run's shared z_test."""
    nlls: dict[str, float] = {}
    R_dict: dict[str, Tensor] = {}
    y_nlls: dict[str, dict[str, float]] = {}
    z_test = ep["z_test"].detach().cpu()
    for method, entries in extra_fitted.items():
        entry = entries.get(cache_key)
        if entry is None:
            y_nlls[method] = NAN_PARTS.copy()
            continue
        y_nlls[method] = dict(entry["y_nlls"][method])
        R = entry["R_dict"].get(method)
        if R is not None and math.isfinite(entry["nlls"].get(method, float("nan"))):
            R_dict[method] = R
            nlls[method] = corr_nll_single(R.to(z_test.dtype), z_test)
    return nlls, R_dict, y_nlls


# --------------------------------------------------------------------------- neural processes


def _parse_np_token(token: str) -> tuple[str, str]:
    """ "label=ckpt" -> (label, ckpt); a bare ckpt gets the label of its run directory."""
    if "=" in token:
        label, ckpt = token.split("=", 1)
        return label.strip(), ckpt.strip()
    path = resolve_np_checkpoint(token)
    return os.path.basename(os.path.dirname(os.path.abspath(path))) or "np", token


def load_np_models(tokens: list[str], device: torch.device) -> dict[str, TransformerNP]:
    """{"np_<label>": model} for every neural_process.ckpts token."""
    from copula_inter.neural_process.checkpoint import load_np

    models: dict[str, TransformerNP] = {}
    for token in tokens:
        label, ckpt = _parse_np_token(token)
        path = resolve_np_checkpoint(ckpt)
        model = load_np(path, device)
        key = f"np_{label}"
        if key in models:
            raise ValueError(f"duplicate neural-process label {label!r}")
        models[key] = model
        print(f"  [neural_process] {key}: head={model.cfg.head} d_max={model.cfg.d_max} from {path}")
    return models


def np_fingerprint(tokens: list[str]) -> list[dict]:
    """Results-cache identity of the NP checkpoints (label and file identity)."""
    out = []
    for token in tokens:
        label, ckpt = _parse_np_token(token)
        out.append({"label": label, "identity": artifact_identity(os.path.abspath(resolve_np_checkpoint(ckpt)))})
    return out


@torch.no_grad()
def np_episode_rows(models: dict[str, TransformerNP], ep: dict, device: torch.device) -> _BaselineResults:
    """Score every NP on one episode (batch of one); per-point parts in the episode's y units."""
    from copula_inter.neural_process.model import np_log_prob

    nlls: dict[str, float] = {}
    R_dict: dict[str, Tensor] = {}
    y_nlls: dict[str, dict[str, float]] = {}
    xc = ep["x_norm_train"].to(device=device, dtype=torch.float32).unsqueeze(0)
    yc = ep["y_train"].to(device=device, dtype=torch.float32).unsqueeze(0)
    xq = ep["x_norm_test"].to(device=device, dtype=torch.float32).unsqueeze(0)
    yq = ep["y_test"].to(device=device, dtype=torch.float32).unsqueeze(0)
    mc = torch.ones_like(yc, dtype=torch.bool)
    mq = torch.ones_like(yq, dtype=torch.bool)
    z_test = ep["z_test"].detach().cpu()
    for key, model in models.items():
        if xc.shape[-1] > model.cfg.d_max:
            print(f"  [{key}] episode has {xc.shape[-1]} features > d_max={model.cfg.d_max}: extra columns dropped")
        try:
            lp = np_log_prob(model, xc, yc, mc, xq, yq, mq, marginal_split=True)
            n = float(lp["n"][0])
            tot = -float(lp["total"][0]) / n
            mar = -float(lp["marginal"][0]) / n
            y_nlls[key] = {"total": tot, "marginal": mar, "copula": tot - mar}
            if "R" in lp:
                R = lp["R"][0].double().cpu()
                R = 0.5 * (R + R.T) + 1e-6 * torch.eye(R.shape[0], dtype=R.dtype)
                R_dict[key] = R.float()
                nlls[key] = corr_nll_single(R.to(z_test.dtype), z_test)
        except Exception as exc:
            print(f"  [{key}] failed: {exc}")
            y_nlls[key] = NAN_PARTS.copy()
    return nlls, R_dict, y_nlls
