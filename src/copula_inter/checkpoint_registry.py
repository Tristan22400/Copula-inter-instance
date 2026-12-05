"""Checkpoint-family registry: paths, report labels and plot colours."""

from __future__ import annotations

import os
from typing import Any

from copula_inter.paths import CHECKPOINTS_DIR

_CHECKPOINTS_ROOT = str(CHECKPOINTS_DIR)

# name -> {dir, default_step, label, color}. dir is relative to checkpoints/;
# default_step is used when no "family:step" is given.
CHECKPOINT_FAMILIES: dict[str, dict[str, Any]] = {
    # Default copula. Nano backbone, rank 512, trained with P=32, N=256,
    # d_features=10 and the era5-run1 marginal. Its rank changes the baseline
    # fingerprint, so it needs its own baselines.cache.
    "copula-nano-finetune-marginal-float32": {
        "dir": "copula_nano/copula-finetune-marginal-float32",
        "default_step": 630000,
        "label": "Nano + marginal fine-tune, float32 (630k steps, rank 512)",
        "color": "#da8bc3",
    },
}

# Name of the default copula checkpoint family.
DEFAULT_COPULA_FAMILY = "copula-nano-finetune-marginal-float32"


def resolve_checkpoint(name_or_path: str) -> str:
    """Resolve a checkpoint token (a runner's ckpt / checkpoints setting) to a checkpoint file path.

    Accepts, in order:
      - a path (exists, or ends in .pt/.ckpt, or contains a separator) -> unchanged
      - "family" -> CHECKPOINT_FAMILIES[family]'s dir + default_step
      - "family:step" -> CHECKPOINT_FAMILIES[family]'s dir + explicit step
    """
    if os.path.exists(name_or_path) or name_or_path.endswith((".pt", ".ckpt")) or os.sep in name_or_path:
        return name_or_path
    family, _, step_str = name_or_path.partition(":")
    if family not in CHECKPOINT_FAMILIES:
        raise ValueError(
            f"Unknown checkpoint family '{family}' (not an existing path, not in "
            f"CHECKPOINT_FAMILIES: {sorted(CHECKPOINT_FAMILIES)})."
        )
    entry = CHECKPOINT_FAMILIES[family]
    step = int(step_str) if step_str else entry["default_step"]
    return os.path.join(_CHECKPOINTS_ROOT, entry["dir"], f"step_{step:07d}.pt")


def all_family_names() -> list[str]:
    """Every registered copula family name, in registry order."""
    return list(CHECKPOINT_FAMILIES)


# Marginal (Phase A) checkpoints: TabICL {"config", "state_dict"} files for
# pit.load_tabicl, kept separate from the copula families.
MARGINAL_FAMILIES: dict[str, dict] = {
    # Pretrained TabICL from the jingang/TabICL HF repo.
    "pretrained": {
        "hf_name": "tabicl-regressor-v2-20260212.ckpt",
        "label": "TabICL v2 pretrained (frozen baseline)",
    },
    # Default marginal (conf/model/copula_prod.yaml tabicl.ckpt, copula_nano tabicl.pit_ckpt).
    "era5-run1": {
        "dir": "marginal/ablations/marginal_finetune_era5_run1",
        "filename": "step_0177600_final.pt",
        "default_step": 177600,
        "label": "TabICL v2 fine-tune ERA5 run1 (step 177.6k final) — default",
    },
}

# Name of the default marginal (keep in sync with conf/model/*.yaml).
DEFAULT_MARGINAL_FAMILY = "era5-run1"


def resolve_marginal_checkpoint(name_or_path: str) -> str:
    """Resolve a marginal-checkpoint token for pit.load_tabicl.

    An existing path is returned as is; a MARGINAL_FAMILIES name maps to its HF
    filename or checkpoint file ("family:step" picks a step); anything else is
    returned unchanged (treated as an HF filename).
    """
    if os.path.exists(name_or_path):
        return name_or_path
    family, _, step_str = name_or_path.partition(":")
    entry = MARGINAL_FAMILIES.get(family)
    if entry is None:
        return name_or_path
    if "hf_name" in entry:
        return entry["hf_name"]
    if "filename" in entry and not step_str:
        return os.path.join(_CHECKPOINTS_ROOT, entry["dir"], entry["filename"])
    step = int(step_str) if step_str else entry["default_step"]
    return os.path.join(_CHECKPOINTS_ROOT, entry["dir"], f"step_{step:07d}.pt")


# Neural-process baselines (copula_inter.train_np): TransformerNP checkpoints scored by
# eval_checkpoint's neural_process.ckpts, kept separate from the copula and marginal families.
# name -> {dir, default_step, label, domain[, auto]}; dir is relative to checkpoints/.
# domain: the episodes the model is meant for ("synthetic" or "era5"); eval_checkpoint's
# neural_process.ckpts=[auto] scores every family of the run's domain whose "auto" is not False.
NP_FAMILIES: dict[str, dict[str, Any]] = {
    # GP prior generated live (conf/train_np.yaml), dim 256, depth 6, 200k steps, batch 32.
    "np-tnpd-gp": {
        "dir": "extra-baselines/np_diag_gp",
        "default_step": 200000,
        "label": "TNP-D (GP prior)",
        "domain": "synthetic",
    },
    "np-tnpa-gp": {
        "dir": "extra-baselines/np_ar_spline_gp",
        "default_step": 200000,
        "label": "TNP-A, spline flow (GP prior)",
        "domain": "synthetic",
    },
    "np-gnp-gp": {
        "dir": "extra-baselines/np_lowrank_gp",
        "default_step": 200000,
        "label": "GNP, low-rank (GP prior)",
        "domain": "synthetic",
    },
    "np-gcnp-gp": {
        "dir": "extra-baselines/np_gcnp_gp",
        "default_step": 200000,
        "label": "GCNP, spline (GP prior)",
        "domain": "synthetic",
    },
    # TNP-A at dim 384, depth 8, 300k steps.
    "np-tnpa-v2-gp": {
        "dir": "extra-baselines/np_ar_spline_gp_v2",
        "default_step": 300000,
        "label": "TNP-A v2, spline flow (GP prior)",
        "domain": "synthetic",
    },
    # Mixture-of-Gaussian-copulas heads on the GP prior: stopped at 70k / 60k of 200k steps.
    "np-gcnp-mix-gp": {
        "dir": "extra-baselines/np_gcnp_mix_gp",
        "default_step": 70000,
        "label": "GCNP mixture (GP prior, 70k steps)",
        "domain": "synthetic",
        "auto": False,
    },
    "np-gcnp-mixmeans-gp": {
        "dir": "extra-baselines/np_gcnp_mixmeans_gp",
        "default_step": 60000,
        "label": "GCNP mixture + means (GP prior, 60k steps)",
        "domain": "synthetic",
        "auto": False,
    },
    # SCM + GP residual shards (experiment=scm_residual), the copula model's training episodes, 200k steps.
    "np-gnp-scm": {
        "dir": "extra-baselines/np_lowrank_scm",
        "default_step": 200000,
        "label": "GNP, low-rank (SCM prior)",
        "domain": "synthetic",
    },
    "np-gcnp-scm": {
        "dir": "extra-baselines/np_gcnp_scm",
        "default_step": 200000,
        "label": "GCNP, spline (SCM prior)",
        "domain": "synthetic",
    },
    "np-gcnp-mix-scm": {
        "dir": "extra-baselines/np_gcnp_mix_scm",
        "default_step": 200000,
        "label": "GCNP mixture (SCM prior)",
        "domain": "synthetic",
    },
    "np-gcnp-mixmeans-scm": {
        "dir": "extra-baselines/np_gcnp_mixmeans_scm",
        "default_step": 200000,
        "label": "GCNP mixture + means (SCM prior)",
        "domain": "synthetic",
    },
    # The GP-prior models above, fine-tuned 10k steps on live ERA5 episodes (1990-2022 corpus).
    "np-tnpd-era5ft": {
        "dir": "extra-baselines/np_diag_era5ft",
        "default_step": 10000,
        "label": "TNP-D (ERA5 ft)",
        "domain": "era5",
    },
    "np-tnpa-era5ft": {
        "dir": "extra-baselines/np_ar_spline_era5ft",
        "default_step": 10000,
        "label": "TNP-A, spline flow (ERA5 ft)",
        "domain": "era5",
    },
    "np-gnp-era5ft": {
        "dir": "extra-baselines/np_lowrank_era5ft",
        "default_step": 10000,
        "label": "GNP (ERA5 ft)",
        "domain": "era5",
    },
    "np-gcnp-era5ft": {
        "dir": "extra-baselines/np_gcnp_era5ft",
        "default_step": 10000,
        "label": "GCNP (ERA5 ft)",
        "domain": "era5",
    },
}
NP_DOMAINS = ("synthetic", "era5")


def np_auto_families(domain: str) -> list[str]:
    """The NP_FAMILIES names neural_process.ckpts=[auto] scores on episodes of this domain."""
    if domain not in NP_DOMAINS:
        raise ValueError(f"Unknown NP domain {domain!r}; expected one of {NP_DOMAINS}")
    return [name for name, e in NP_FAMILIES.items() if e["domain"] == domain and e.get("auto", True)]


def resolve_np_checkpoint(name_or_path: str) -> str:
    """Resolve an NP checkpoint token: an existing path (or *.pt) unchanged, else "family[:step]" of NP_FAMILIES."""
    if os.path.exists(name_or_path) or name_or_path.endswith(".pt") or os.sep in name_or_path:
        return name_or_path
    family, _, step_str = name_or_path.partition(":")
    if family not in NP_FAMILIES:
        raise ValueError(f"Unknown NP checkpoint family '{family}' (NP_FAMILIES: {sorted(NP_FAMILIES)}).")
    entry = NP_FAMILIES[family]
    step = int(step_str) if step_str else entry["default_step"]
    return os.path.join(_CHECKPOINTS_ROOT, entry["dir"], f"step_{step:07d}.pt")
