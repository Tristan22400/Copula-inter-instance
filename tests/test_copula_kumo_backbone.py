"""The Kumo Tabular backbone behind the Gaussian copula head (model.backbone=kumo_small)."""

from __future__ import annotations

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from copula_inter.config_path import compose_config, config_dir
from copula_inter.copula.backbones import KumoFeatureBackbone
from copula_inter.copula.model import build_copula_transformer

pytest.importorskip("sdm.models", reason="needs the structured-data-models package (uv extra kumo)")


def _cfg(pretrained: bool = False, unfreeze: bool = True, checkpoint: bool = False) -> DictConfig:
    cfg = OmegaConf.create(
        {
            "model": {
                "backbone": "kumo_small",
                "kumo_pretrained": pretrained,
                "rank": 8,
                "correlation_parametrization": "covnorm",
                "unfreeze_backbone": unfreeze,
                "kumo_checkpoint_activations": checkpoint,
            },
            "tabicl": {},
            "lora": {"enabled": False},
        }
    )
    assert isinstance(cfg, DictConfig)
    return cfg


@pytest.mark.parametrize("checkpoint", [False, True])
def test_kumo_backbone_feeds_the_copula_head(checkpoint: bool) -> None:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_copula_transformer(_cfg(checkpoint=checkpoint)).to(device)
    trunk = model.feature_extractor
    assert isinstance(trunk, KumoFeatureBackbone)
    assert model.feature_dim == 512 and model.backbone_name == "kumo_small"
    assert isinstance(trunk.core.icl_block.head, torch.nn.Identity)
    model.train()
    B, P, N, d = 2, 16, 6, 5
    batch = {
        "x_train": torch.randn(B, P, d, device=device),
        "x_test": torch.randn(B, N, d, device=device),
        "z_train": torch.randn(B, P, device=device),
    }
    out = model(batch)
    assert out["W"].shape == (B, N, 8) and out["s"].shape == (B, N)
    assert torch.isfinite(out["W"]).all() and torch.isfinite(out["s"]).all()
    (out["W"].square().sum() + out["s"].sum()).backward()
    assert model.copula_head.weight.grad is not None
    trunk_grads = [p.grad for p in model.feature_extractor.parameters() if p.grad is not None]
    assert trunk_grads and any(float(g.abs().sum()) > 0 for g in trunk_grads)


def test_frozen_kumo_backbone_trains_only_the_head() -> None:
    model = build_copula_transformer(_cfg(unfreeze=False))
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"copula_head.weight", "copula_head.bias"}


def test_kumo_preset_composes() -> None:
    cfg = compose_config(config_dir(__file__), "config", ["model=copula_kumo_small", "experiment=scm_residual"])
    assert cfg.model.backbone == "kumo_small" and cfg.model.kumo_pretrained
    assert cfg.tabicl.pit_ckpt is not None and cfg.data.scm_residual.enabled


def test_zero_as_missing_feeds_exact_zeros_as_nan_but_keeps_padding_columns() -> None:
    import torch.nn as nn

    from copula_inter.copula.backbones import KumoFeatureBackbone

    class _Icl(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Sequential(nn.Linear(4, 8))

    class _Core(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.icl_block = _Icl()
            self.seen: list[torch.Tensor] = []

        def forward(self, x: torch.Tensor, y: torch.Tensor, categorical_mask: torch.Tensor) -> torch.Tensor:
            self.seen.append(x)
            return torch.zeros(x.shape[0], x.shape[1] - y.shape[1], 4)

    core = _Core()
    X = torch.tensor([[[0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [3.0, 4.0, 0.0]]])  # column 2 is padding
    KumoFeatureBackbone(core, zero_as_missing=True)(X, torch.zeros(1, 2))
    seen = core.seen[0]
    assert seen[0, 0, 0].isnan() and seen[0, 1, 1].isnan()
    assert not seen[..., 2].isnan().any() and int(seen.isnan().sum()) == 2
    KumoFeatureBackbone(_Core(), zero_as_missing=False)  # default keeps zeros


def test_nano_preset_builds_a_narrow_from_scratch_kumo() -> None:
    cfg = compose_config(config_dir(__file__), "config", ["model=copula_nano"])
    assert cfg.model.backbone == "kumo_small" and not cfg.model.kumo_pretrained
    cfg.model.rank = 8
    cfg.model.num_components = 1
    model = build_copula_transformer(cfg)
    assert model.feature_dim == 128
    assert sum(p.numel() for p in model.parameters()) < 5_000_000
    B, P, N, d = 2, 16, 6, 5
    batch = {"x_train": torch.randn(B, P, d), "x_test": torch.randn(B, N, d), "z_train": torch.randn(B, P)}
    out = model({**batch, "y_train": torch.randn(B, P)})
    assert out["W"].shape == (B, N, 8) and torch.isfinite(out["W"]).all()


def test_kumo_arch_needs_random_init() -> None:
    cfg = _cfg(pretrained=True)
    cfg.model.kumo_arch = {"icl_channels": 128, "cell_channels": 32}
    with pytest.raises(ValueError, match="kumo_pretrained=false"):
        build_copula_transformer(cfg)
