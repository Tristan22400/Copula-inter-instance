"""Shared pytest fixtures for the inter-instance copula test suite."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
import torch
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from omegaconf import DictConfig

# pytest-xdist runs one worker per core; torch would give each worker one thread per core
# and oversubscribe the CPUs several times over (CI sets OMP_NUM_THREADS=1 for the same
# reason). The variable also reaches the subprocesses the end-to-end tests launch.
if os.environ.get("PYTEST_XDIST_WORKER"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

# Make src/ importable
_TESTS = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="session")
def small_model_cfg() -> DictConfig:
    """Minimal CopulaTabICL config: scratch (untrained) TabICL backbone.

    Sized for fast CPU forward passes in model structural tests, not for
    learning anything useful.
    """
    return OmegaConf.create(
        {
            "model": {
                "rank": 2,
                "unfreeze_backbone": True,
            },
            "tabicl": {
                "pretrained": False,
                "arch": {
                    "embed_dim": 16,
                    "col_num_blocks": 1,
                    "col_nhead": 2,
                    "col_num_inds": 8,
                    "row_num_blocks": 1,
                    "row_nhead": 2,
                    "row_num_cls": 2,
                    "icl_num_blocks": 1,
                    "icl_nhead": 2,
                    "ff_factor": 1,
                    "dropout": 0.0,
                },
            },
        }
    )


@pytest.fixture(scope="session")
def small_cfg() -> DictConfig:
    """Minimal Hydra-like config for fast CPU tests (no GPU required)."""
    return OmegaConf.create(
        {
            "model": {
                "d_model": 32,
                "n_heads": 4,
                "L_col": 1,
                "L_row": 1,
                "L_ICL": 2,
                "n_inducing": 16,
                "n_cls": 4,
                "rank": 2,
                "dropout": 0.0,
            },
            "data": {
                "d_features": 1,
                "P_min": 5,
                "P_max": 10,
                "N_min": 3,
                "N_max": 6,
                "n_tasks": 4,
                "l_min": 0.5,
                "l_max": 1.5,
                "alpha2_min": 0.5,
                "alpha2_max": 1.5,
                "noise_min": 0.05,
                "noise_max": 0.2,
                "raw_dir": "/tmp/test_gp_raw",
                "pit_dir": "/tmp/test_pit",
                "resume": False,
            },
        }
    )


def make_batch(B: int = 2, P: int = 10, N: int = 5, d_x: int = 1) -> dict:
    """Return a fully-valid padded batch (uniform P and N for simplicity)."""
    return {
        "x_train": torch.randn(B, P, d_x),
        "z_train": torch.randn(B, P),
        # Raw context targets: what the copula conditions on under the default model.y_train_input=replace.
        "y_train": 3.0 + 2.0 * torch.randn(B, P),
        "x_test": torch.randn(B, N, d_x),
        "z_test": torch.randn(B, N),
        "train_mask": torch.ones(B, P, dtype=torch.bool),
        "test_mask": torch.ones(B, N, dtype=torch.bool),
        "R_star": torch.eye(N).unsqueeze(0).expand(B, -1, -1).clone(),
        "n_train": torch.full((B,), P, dtype=torch.long),
        "n_test": torch.full((B,), N, dtype=torch.long),
    }
