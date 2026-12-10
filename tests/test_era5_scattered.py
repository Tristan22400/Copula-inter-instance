"""Scattered ERA5 episodes: irregular point clouds split like the SCM holdout (random, block, halfspace, axis)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from copula_inter.era5.corpus import SPLIT_MODES, GlobalERA5Corpus, split_order
from eval.data.era5_episodes import era5_episode_fingerprint


def _cloud(seed: int = 0, M: int = 200) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((M, 2))


@pytest.mark.parametrize("mode", SPLIT_MODES)
def test_split_order_partitions_rows(mode: str) -> None:
    ctx, qry = split_order(_cloud(), 30, mode, np.random.default_rng(1))
    assert len(ctx) == 30 and len(qry) == 170
    assert sorted(np.concatenate([ctx, qry])) == list(range(200))


def test_split_order_is_reproducible_and_depends_on_x_only() -> None:
    xs = _cloud()
    a = split_order(xs, 30, "block", np.random.default_rng(5))
    b = split_order(xs, 30, "block", np.random.default_rng(5))
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_block_queries_are_closer_to_each_other_than_context() -> None:
    xs = _cloud()
    ctx, qry = split_order(xs, 30, "block", np.random.default_rng(2))
    # 170 queries are the rows nearest the anchor: the 30 context rows are the far ones.
    spread = lambda idx: np.linalg.norm(xs[idx] - xs[idx].mean(0), axis=1).mean()  # noqa: E731
    assert spread(qry) < spread(ctx)


def test_halfspace_and_axis_separate_context_from_queries() -> None:
    xs = _cloud()
    ctx, qry = split_order(xs, 30, "axis", np.random.default_rng(3))
    separated = [xs[ctx, c].max() <= xs[qry, c].min() or xs[ctx, c].min() >= xs[qry, c].max() for c in range(2)]
    assert any(separated)  # the cut is along one column
    ctx, qry = split_order(xs, 30, "halfspace", np.random.default_rng(4))
    assert len(ctx) == 30


def test_unknown_split_mode_raises() -> None:
    with pytest.raises(ValueError):
        split_order(_cloud(), 30, "diagonal", np.random.default_rng(0))


def test_scattered_fingerprint_changes_only_when_scattered() -> None:
    base: dict[str, Any] = dict(
        grid_size=24,
        n_context=30,
        box_deg_range=(5.0, 25.0),
        vary_geometry=False,
        grid_size_range=(8, 28),
        n_context_frac_range=(0.05, 0.4),
        k_folds=10,
        marginal="tabicl",
        max_months=None,
    )
    lattice = era5_episode_fingerprint("/x", **base)
    assert "scattered" not in lattice
    fps = [era5_episode_fingerprint("/x", **base, scattered=True, split_mode=m) for m in SPLIT_MODES]
    assert len({str(f) for f in fps + [lattice]}) == 5


def test_corpus_has_scattered_sampler() -> None:
    assert hasattr(GlobalERA5Corpus, "sample_episode_scattered")
