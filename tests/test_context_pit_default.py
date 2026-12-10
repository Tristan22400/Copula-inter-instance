"""The context PIT of generated episodes is skipped exactly when the copula never reads z_train."""

from __future__ import annotations

import pytest
from omegaconf import DictConfig, OmegaConf

from copula_inter.data.live_dataset import _context_k_folds


def _cfg(source: str, mode: str, k: int = 5, context_pit: bool | None = None) -> DictConfig:
    data: dict = {"z_train_source": source, "z_train_tabicl_k_folds": k}
    if context_pit is not None:
        data["z_train_context_pit"] = context_pit
    cfg = OmegaConf.create({"data": data, "model": {"y_train_input": mode}})
    assert isinstance(cfg, DictConfig)
    return cfg


@pytest.mark.parametrize("source", ["tabpfn35_fast", "kumo_small", "kumo_large"])
def test_batched_backend_with_replace_skips_the_context_pit_by_default(source: str) -> None:
    assert _context_k_folds(_cfg(source, "replace")) == 0
    assert _context_k_folds(_cfg(source, "replace", context_pit=True)) == 5


@pytest.mark.parametrize("source,mode", [("kumo_large", "none"), ("kumo_large", "append"), ("tabicl", "replace")])
def test_other_settings_keep_the_k_fold_pit(source: str, mode: str) -> None:
    assert _context_k_folds(_cfg(source, mode)) == 5


def test_zero_folds_by_hand_is_refused_when_z_train_is_an_input() -> None:
    with pytest.raises(ValueError, match="y_train_input=replace"):
        _context_k_folds(_cfg("kumo_large", "none", k=0))
    assert _context_k_folds(_cfg("kumo_large", "replace", k=0)) == 0
