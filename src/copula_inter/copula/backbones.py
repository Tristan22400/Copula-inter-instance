"""Copula backbone: build the trunk and strip its quantile decoder.

cfg.model.backbone selects the trunk: "tabicl" (TabICL v2, pretrained or from cfg.tabicl.arch)
or "kumo_small" (NVIDIA Kumo Tabular-S regressor from kumo_upstream/, pretrained unless
cfg.model.kumo_pretrained=false). Either maps (X (B, T, d), z_train (B, P)) to features of the
N = T - P test rows, the input of the decoder it replaces. This is independent of the
marginal used for the PIT.
"""

from __future__ import annotations

import functools
import os
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.utils.checkpoint
from omegaconf import DictConfig

from copula_inter.backend_registry import COPULA_BACKBONES
from tabicl._model.tabicl import TabICL

__all__ = [
    "KumoFeatureBackbone",
    "load_raw_backbone",
    "strip_decoder",
]


class KumoFeatureBackbone(nn.Module):
    """Kumo Tabular's regressor core without its quantile head.

    core is sdm's _KumoTabular: row embedding (interleaved column / row attention, Fourier cell
    embeddings), row projection and the ICL transformer, whose head
    (Linear(c, 2c), GELU, Linear(2c, 999)) is replaced by nn.Identity, so the output is the
    RMS-normed ICL state of each test row (feature_dim = c, 512 for the small model). Every
    column is numerical (the copula features are continuous).

    checkpoint_activations recomputes each KumoTabularTransformerBlock in the backward pass
    (torch.utils.checkpoint, non-reentrant), as Kumo's train.py does above its memory threshold:
    a 1,024-row, 100-column table holds ~1e5 cell tokens per encoder layer otherwise.
    """

    def __init__(
        self, core: Any, checkpoint_activations: bool = False, zero_as_missing: bool = False
    ) -> None:  # sdm's _KumoTabular
        super().__init__()
        self.zero_as_missing = zero_as_missing
        head = core.icl_block.head
        self.feature_dim = int(head[0].in_features)
        core.icl_block.head = nn.Identity()
        self.core: Any = core
        if checkpoint_activations:
            from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock

            for block in core.modules():
                if isinstance(block, KumoTabularTransformerBlock):
                    block.forward = functools.partial(_checkpointed, block.forward)

    def forward(self, X: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """(B, T, d) features and (B, P) context targets -> (B, T - P, feature_dim).

        zero_as_missing: a cell exactly 0 in a column that is not all 0 becomes NaN, so Kumo's
        cell embedding imputes it and adds its learned missingness vector. The Kumo-prior
        episodes store a missing cell as 0 (its context mean after standardization), and an
        observed continuous value is exactly 0 with probability 0; an all-0 column is padding.
        """
        if self.zero_as_missing:
            zero = X == 0
            X = X.masked_fill(zero & ~zero.all(dim=1, keepdim=True), float("nan"))
        categorical = torch.zeros(X.shape[0], X.shape[-1], dtype=torch.bool, device=X.device)
        out: torch.Tensor = self.core(x=X, y=y_train.to(X.dtype), categorical_mask=categorical)
        return out


def _checkpointed(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Run function under activation checkpointing while gradients are on."""
    if torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=False, **kwargs)
    return function(*args, **kwargs)


def _load_kumo(
    size: Literal["small", "medium", "large"],
    pretrained: bool,
    checkpoint_activations: bool = False,
    zero_as_missing: bool = False,
    arch: dict[str, Any] | None = None,
) -> KumoFeatureBackbone:
    """Kumo Tabular regressor of the given size (weights from HF nvidia/Kumo-Tabular when pretrained).

    arch overrides the size's network hyper-parameters (sdm MODEL_KWARGS keys, e.g. cell_channels,
    icl_channels, num_icl_layers) and builds a randomly initialised, narrower network; it needs
    pretrained=False because the released weights fix the shapes.
    """
    from sdm import Task
    from sdm.models import KumoTabular

    if arch:
        if pretrained:
            raise ValueError("model.kumo_arch overrides the network shape, so it needs model.kumo_pretrained=false")
        from sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular

        core: Any = _KumoTabular(num_classes=0, num_quantiles=999, **{**MODEL_KWARGS[size], **arch})
    else:
        model = KumoTabular(task=Task.regression, size=size, pretrained=pretrained)
        core = model.models[Task.regression]
    core.train()
    return KumoFeatureBackbone(core, checkpoint_activations=checkpoint_activations, zero_as_missing=zero_as_missing)


def _load_pretrained_tabicl(ckpt_name: str, recompute: bool = False) -> TabICL:
    # ckpt is a jingang/TabICL HF filename or a local .ckpt/.pt path.
    if os.path.isfile(ckpt_name):
        ckpt_path = ckpt_name
    else:
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(repo_id="jingang/TabICL", filename=ckpt_name)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Set recompute in the config before construction (nested modules copy it at init).
    ckpt_config = dict(ckpt["config"])
    if recompute:
        ckpt_config["recompute"] = True
    base = TabICL(**ckpt_config)
    base.load_state_dict(ckpt["state_dict"])
    return base


def _build_tabicl_scratch(cfg: DictConfig) -> TabICL:
    """Instantiate a randomly-initialised TabICL from cfg.tabicl.arch."""
    a = cfg.tabicl.get("arch", {})
    return TabICL(
        max_classes=int(a.get("max_classes", 0)),
        num_quantiles=int(a.get("num_quantiles", 999)),
        embed_dim=int(a.get("embed_dim", 128)),
        col_num_blocks=int(a.get("col_num_blocks", 3)),
        col_nhead=int(a.get("col_nhead", 8)),
        col_num_inds=int(a.get("col_num_inds", 128)),
        col_affine=bool(a.get("col_affine", False)),
        col_feature_group=a.get("col_feature_group", "same"),
        col_feature_group_size=int(a.get("col_feature_group_size", 3)),
        col_target_aware=bool(a.get("col_target_aware", True)),
        col_ssmax=a.get("col_ssmax", "qassmax-mlp-elementwise"),
        row_num_blocks=int(a.get("row_num_blocks", 3)),
        row_nhead=int(a.get("row_nhead", 8)),
        row_num_cls=int(a.get("row_num_cls", 4)),
        row_rope_base=float(a.get("row_rope_base", 100000)),
        row_rope_interleaved=bool(a.get("row_rope_interleaved", False)),
        icl_num_blocks=int(a.get("icl_num_blocks", 12)),
        icl_nhead=int(a.get("icl_nhead", 8)),
        icl_ssmax=a.get("icl_ssmax", "qassmax-mlp-elementwise"),
        ff_factor=int(a.get("ff_factor", 2)),
        dropout=float(a.get("dropout", 0.0)),
        activation=a.get("activation", "gelu"),
        norm_first=bool(a.get("norm_first", True)),
        bias_free_ln=bool(a.get("bias_free_ln", False)),
        recompute=bool(a.get("recompute", False)),
    )


def _kumo_arch(cfg: DictConfig) -> dict[str, Any] | None:
    """cfg.model.kumo_arch as a plain dict (None when absent or empty)."""
    from omegaconf import OmegaConf

    arch = cfg.model.get("kumo_arch", None)
    return dict(OmegaConf.to_container(arch, resolve=True)) if arch else None  # type: ignore[arg-type]


def load_raw_backbone(name: str, cfg: DictConfig) -> nn.Module:
    """Build the named backbone before decoder stripping, from cfg.tabicl.*."""
    if name == "tabicl":
        pretrained = bool(cfg.tabicl.get("pretrained", True))
        recompute = bool(cfg.tabicl.get("recompute", False))
        if pretrained:
            return _load_pretrained_tabicl(cfg.tabicl.ckpt, recompute=recompute)
        return _build_tabicl_scratch(cfg)
    if name == "kumo_small":
        return _load_kumo(
            "small",
            pretrained=bool(cfg.model.get("kumo_pretrained", True)),
            checkpoint_activations=bool(cfg.model.get("kumo_checkpoint_activations", False)),
            zero_as_missing=bool(cfg.model.get("kumo_zero_as_missing", False)),
            arch=_kumo_arch(cfg),
        )
    raise ValueError(f"Unknown copula backbone {name!r}; expected one of {list(COPULA_BACKBONES)}.")


def strip_decoder(module: Any) -> int:
    """Replace module.icl_predictor.decoder with nn.Identity and return feature_dim (the decoder's input size).

    A KumoFeatureBackbone strips its head at construction and only reports its feature_dim.
    """
    if isinstance(module, KumoFeatureBackbone):
        return module.feature_dim
    decoder = module.icl_predictor.decoder
    first_linear = decoder[0]  # nn.Sequential(Linear, GELU, Linear)
    in_features = first_linear.in_features
    module.icl_predictor.decoder = nn.Identity()
    return in_features
