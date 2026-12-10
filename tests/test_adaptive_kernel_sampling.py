"""Tests for weighted kernel-chain sampling (kernel_weights=None is uniform)."""

from __future__ import annotations

import random
from collections import Counter
from typing import TYPE_CHECKING, Any

import torch
from omegaconf import OmegaConf

from copula_inter.data.gp_kernels import _COMPOSABLE_KERNELS
from copula_inter.data.kernel_sampling import _sample_kernel_chain_structure, _weights_for_pool

if TYPE_CHECKING:
    from omegaconf import DictConfig


def _base_cfg(**data_overrides: Any) -> DictConfig:
    data = {
        "composite_num_kernels_min": 1,
        "composite_num_kernels_max": 1,  # pin m=1 so names==[single kernel], no chain noise
    }
    data.update(data_overrides)
    return OmegaConf.create({"data": data})


def test_sample_kernel_chain_none_reproduces_uniform_given_same_seed() -> None:
    cfg_a = _base_cfg()
    cfg_b = _base_cfg()
    random.seed(12345)
    names_a, ops_a, chain_a = _sample_kernel_chain_structure(cfg_a, kernel_weights=None)
    random.seed(12345)
    names_b, ops_b, chain_b = _sample_kernel_chain_structure(cfg_b, kernel_weights=None)
    assert (names_a, ops_a, chain_a) == (names_b, ops_b, chain_b)


def test_sample_kernel_chain_skewed_weights_shift_frequency() -> None:
    n = len(_COMPOSABLE_KERNELS)
    weights = torch.full((n,), 0.01, dtype=torch.float32)
    target = "matern52"
    weights[_COMPOSABLE_KERNELS.index(target)] = 1.0  # dominant weight
    cfg = _base_cfg()
    random.seed(0)
    counts: Counter[str] = Counter()
    for _ in range(500):
        names, _, _ = _sample_kernel_chain_structure(cfg, kernel_weights=weights)
        counts[names[0]] += 1
    # With m=1 the favoured family dominates.
    assert counts[target] > 400


def test_weights_for_pool_none_passthrough() -> None:
    assert _weights_for_pool(["rbf", "matern32"], None) is None


def test_weights_for_pool_renormalizes_over_subset() -> None:
    n = len(_COMPOSABLE_KERNELS)
    weights = torch.zeros(n, dtype=torch.float32)
    weights[_COMPOSABLE_KERNELS.index("rbf")] = 3.0
    weights[_COMPOSABLE_KERNELS.index("matern32")] = 1.0
    out = _weights_for_pool(["rbf", "matern32"], weights)
    assert out == [0.75, 0.25]
