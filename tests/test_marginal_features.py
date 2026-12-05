"""model.marginal_features: the frozen marginal's mean/log-spread as two extra backbone columns."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor, nn

from copula_inter.copula import model as mdl


class _FakeMarginal(nn.Module):
    """Quantiles mean(y_ctx) + x_q[0] + a symmetric grid of width 2 * exp(x_q[1]): known mean/spread."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.calls: list[tuple[int, int]] = []

    def forward(self, X: Tensor, y_train: Tensor, **_: Any) -> Tensor:
        P = y_train.shape[1]
        self.calls.append((P, X.shape[1] - P))
        x_q = X[:, P:]
        grid = torch.linspace(-1.0, 1.0, 5)
        centre = y_train.mean(dim=1, keepdim=True) + x_q[..., 0]
        return centre.unsqueeze(-1) + x_q[..., 1].exp().unsqueeze(-1) * grid


class _EchoBackbone(nn.Module):
    """Returns the query rows' inputs, so the test can read the columns the backbone saw."""

    def forward(self, x: Tensor, z: Tensor) -> Tensor:
        return x[:, z.shape[1] :]


def _batch(mask: Tensor | None = None) -> dict[str, Tensor]:
    gen = torch.Generator().manual_seed(3)
    batch = {
        "x_train": torch.randn(2, 6, 3, generator=gen),
        "y_train": 5.0 + 2.0 * torch.randn(2, 6, generator=gen),
        "z_train": torch.randn(2, 6, generator=gen),
        "x_test": torch.randn(2, 4, 3, generator=gen),
    }
    if mask is not None:
        batch["train_mask"] = mask
    return batch


def _expected(x: Tensor) -> Tensor:
    grid = torch.linspace(-1.0, 1.0, 5)
    spread = (x[..., 1].exp().unsqueeze(-1) * grid).std(dim=-1)
    return torch.stack([x[..., 0], spread.clamp(min=1e-3).log()], dim=-1)


def test_columns_are_the_marginal_mean_and_log_spread_on_standardized_targets() -> None:
    batch = _batch()
    f_train, f_test = mdl.marginal_feature_columns(_FakeMarginal(), batch)
    # Targets are z-scored per episode, so the context mean contributes 0 to the centre.
    torch.testing.assert_close(f_test, _expected(batch["x_test"]))
    torch.testing.assert_close(f_train, _expected(batch["x_train"]))


def test_padded_context_rows_are_excluded_and_zeroed() -> None:
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1] * 6], dtype=torch.bool)
    batch = _batch(mask)
    marginal = _FakeMarginal()
    f_train, f_test = mdl.marginal_feature_columns(marginal, batch)
    assert (3, 4) in marginal.calls and (3, 3) in marginal.calls  # episode 0 fitted on its 3 real rows
    assert torch.all(f_train[0, 3:] == 0)
    torch.testing.assert_close(f_test, _expected(batch["x_test"]))


def test_backbone_sees_two_extra_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mdl.copula_backbones, "strip_decoder", lambda _: 5)
    model = mdl.CopulaTabICL(_EchoBackbone(), 2, marginal_features=True)
    model.set_marginal(_FakeMarginal())
    seen: list[Tensor] = []
    model.copula_head.register_forward_hook(lambda _m, inp, _o: seen.append(inp[0]))
    batch = _batch()
    model(batch)
    assert seen[0].shape == (2, 4, 5)
    torch.testing.assert_close(seen[0][..., 3:], _expected(batch["x_test"]))
    # The frozen marginal is not part of the copula's parameters or checkpoint.
    assert set(model.state_dict()) == {"copula_head.weight", "copula_head.bias"}


def test_missing_targets_or_marginal_fail_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mdl.copula_backbones, "strip_decoder", lambda _: 5)
    model = mdl.CopulaTabICL(_EchoBackbone(), 2, marginal_features=True)
    with pytest.raises(RuntimeError, match="no marginal is attached"):
        model(_batch())
    model.set_marginal(_FakeMarginal())
    batch = _batch()
    del batch["y_train"]
    with pytest.raises(KeyError, match="y_train"):
        model(batch)


class _RecordBackbone(nn.Module):
    """Records the (x, z) the backbone receives and returns zeros as query-row features."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[Tensor, Tensor]] = []

    def forward(self, x: Tensor, z: Tensor) -> Tensor:
        self.seen.append((x, z))
        return x.new_zeros(x.shape[0], x.shape[1] - z.shape[1], 5)


def test_scaled_y_train_ignores_padded_rows() -> None:
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1] * 6], dtype=torch.bool)
    batch = _batch(mask)
    ys = mdl.scaled_y_train(batch)
    for b, n in ((0, 3), (1, 6)):
        y = batch["y_train"][b, :n]
        torch.testing.assert_close(ys[b, :n], (y - y.mean()) / y.std())
    assert torch.all(ys[0, 3:] == 0)


@pytest.mark.parametrize("mode", ["append", "replace"])
def test_y_train_input_modes(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setattr(mdl.copula_backbones, "strip_decoder", lambda _: 5)
    backbone = _RecordBackbone()
    model = mdl.CopulaTabICL(backbone, 2, y_train_input=mode)
    batch = _batch()
    model(batch)
    x, z = backbone.seen[0]
    ys = mdl.scaled_y_train(batch)
    if mode == "append":
        assert x.shape == (2, 10, 4)
        torch.testing.assert_close(x[:, :6, 3], ys)
        assert torch.all(x[:, 6:, 3] == 0)
        torch.testing.assert_close(z, batch["z_train"])
    else:
        assert x.shape == (2, 10, 3)
        torch.testing.assert_close(z, ys)


def test_y_train_input_rejects_unknown_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mdl.copula_backbones, "strip_decoder", lambda _: 5)
    with pytest.raises(ValueError, match="y_train_input"):
        mdl.CopulaTabICL(_RecordBackbone(), 2, y_train_input="both")


@pytest.mark.parametrize(("saved", "expected"), [(None, "none"), ("none", "none"), ("replace", "replace")])
def test_resume_keeps_the_checkpoints_y_train_input(tmp_path: Any, saved: str | None, expected: str) -> None:
    from omegaconf import OmegaConf

    from copula_inter.training.setup import prepare_training_inputs

    model_cfg: dict[str, Any] = {"rank": 2}
    if saved is not None:
        model_cfg["y_train_input"] = saved
    ckpt = tmp_path / "step_0000010.pt"
    torch.save({"cfg": OmegaConf.create({"model": model_cfg}), "step": 10}, ckpt)
    cfg = OmegaConf.create({"model": {"y_train_input": "replace"}, "training": {"resume_ckpt": str(ckpt)}})
    prepare_training_inputs(cfg)
    assert cfg.model.y_train_input == expected


def test_config_default_conditions_on_y_train() -> None:
    from omegaconf import OmegaConf

    from copula_inter.paths import REPO_ROOT

    assert OmegaConf.load(REPO_ROOT / "conf" / "config.yaml").model.y_train_input == "replace"
