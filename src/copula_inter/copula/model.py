"""CopulaTabICL: a tabular ICL backbone used as a feature extractor, plus a copula head.

The backbone (cfg.model.backbone: "tabicl") is built by
copula/backbones.py with its quantile decoder replaced by nn.Identity, so it
emits per-test-row features of size feature_dim. copula_head maps each row to
(w_i in R^r, s_i), and the default "covnorm" parametrization builds

    S = W W^T + diag(softplus(s))
    R = L^{-1/2} S L^{-1/2},               L = diag(diag(S))
    Sigma = G^{-1/2} (R + jitter I) G^{-1/2},  G = diag(diag(R + jitter I))

The other parametrizations ("cossim", "tanhnorm", "sparse_covnorm") live in
copula/correlation.py.

With model.marginal_features the backbone also sees, as two extra input columns, the
frozen marginal's predictive mean and log-spread at every row (marginal_feature_columns).
The copula's z-space dependence is largely the marginal's shared mean error, which the
backbone can then read off by comparing these with the context.

model.y_train_input gives the backbone the per-episode z-scored raw context target
(scaled_y_train): "append" adds it as one more input column (0 on query rows) next to
z_train; "replace" conditions on it instead of z_train, in the backbone and the gate.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import Tensor

from copula_inter.backend_registry import COPULA_BACKBONES
from copula_inter.copula import backbones as copula_backbones
from copula_inter.copula.correlation import (
    GaussianCopulaMixture,
    LowRankCorrelationFactor,
    cossim_correlation,
    sparse_covnorm_correlation,
    tanhnorm_correlation,
)

# Parametrizations whose copula_head emits W only (no s column).
_NO_SCALAR_COLUMN = {"tanhnorm"}

# Floor on the marginal's quantile spread before its log (standardized-y units).
_MIN_MARGINAL_SPREAD = 1e-3


def _quantile_summary(quantiles: Tensor) -> Tensor:
    """(..., Q) predictive quantiles -> (..., 2) [mean, log spread], both over the quantile grid."""
    mean = quantiles.mean(dim=-1)
    spread = quantiles.std(dim=-1).clamp(min=_MIN_MARGINAL_SPREAD)
    return torch.stack([mean, spread.log()], dim=-1)


@torch.no_grad()
def _episode_marginal_columns(marginal: Any, x_train: Tensor, y_train: Tensor, x_test: Tensor) -> tuple[Tensor, Tensor]:
    """Marginal summaries of one batch of equal-size episodes.

    x_train (B, P, d), y_train (B, P), x_test (B, N, d) -> (B, P, 2), (B, N, 2). Targets are
    z-scored per episode, as the PIT does. Query rows are predicted from the full context;
    context rows in-sample (one more forward, with the context as its own query set).
    """
    from copula_inter.marginal.pit import tabicl_forward  # local: pit.py imports the data package

    mean = y_train.mean(dim=1, keepdim=True)
    std = y_train.std(dim=1, keepdim=True).clamp(min=1e-8) if y_train.shape[1] > 1 else torch.ones_like(mean)
    y_scaled = ((y_train - mean) / std).float()
    x_train, x_test = x_train.float(), x_test.float()
    q_test = tabicl_forward(marginal, torch.cat([x_train, x_test], dim=1), y_scaled).to(x_train.device)
    q_train = tabicl_forward(marginal, torch.cat([x_train, x_train], dim=1), y_scaled).to(x_train.device)
    return _quantile_summary(q_train), _quantile_summary(q_test)


@torch.compiler.disable
def marginal_feature_columns(marginal: Any, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """(B, P, 2) and (B, N, 2) [mean, log spread] of the frozen marginal at the context and query rows.

    Needs batch["y_train"] (raw targets). Padded context rows (train_mask False) get zeros and
    are left out of each episode's fit.
    """
    if "y_train" not in batch:
        raise KeyError("model.marginal_features needs batch['y_train'] (the raw context targets)")
    x_train, x_test, y_train = batch["x_train"], batch["x_test"], batch["y_train"]
    mask = batch.get("train_mask")
    if mask is None or bool(mask.all()):
        return _episode_marginal_columns(marginal, x_train, y_train, x_test)
    B, P, _ = x_train.shape
    f_train = x_train.new_zeros(B, P, 2)
    f_test = x_train.new_zeros(B, x_test.shape[1], 2)
    for b in range(B):
        keep = mask[b].bool()
        ft, fq = _episode_marginal_columns(
            marginal, x_train[b : b + 1, keep], y_train[b : b + 1, keep], x_test[b : b + 1]
        )
        f_train[b, keep] = ft[0].to(f_train.dtype)
        f_test[b] = fq[0].to(f_test.dtype)
    return f_train, f_test


Y_TRAIN_INPUTS = ("none", "append", "replace")


def scaled_y_train(batch: dict[str, Tensor]) -> Tensor:
    """(B, P) raw context targets z-scored per episode over the real rows; padded rows are 0."""
    if "y_train" not in batch:
        raise KeyError("model.y_train_input needs batch['y_train'] (the raw context targets)")
    y = batch["y_train"].float()
    mask = batch.get("train_mask")
    valid = torch.ones_like(y, dtype=torch.bool) if mask is None else mask.bool()
    count = valid.sum(dim=1, keepdim=True)
    mean = y.masked_fill(~valid, 0).sum(dim=1, keepdim=True) / count.clamp_min(1)
    centered = (y - mean).masked_fill(~valid, 0)
    # Unbiased std as in the PIT (_episode_marginal_columns); 1 for a single-row context.
    var = centered.square().sum(dim=1, keepdim=True) / (count - 1).clamp_min(1)
    std = torch.where(count > 1, var.sqrt().clamp_min(1e-8), torch.ones_like(var))
    return centered / std


def _renormalize_to_unit_diagonal(M: Tensor) -> Tensor:
    """Rescale a symmetric PSD matrix to unit diagonal: M -> L^{-1/2} M L^{-1/2}, L = diag(diag(M))."""
    diag = M.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
    inv_sqrt = diag.rsqrt()
    return M * inv_sqrt.unsqueeze(-1) * inv_sqrt.unsqueeze(-2)


def _require_s(s: Optional[Tensor], parametrization: str) -> Tensor:
    if s is None:
        raise ValueError(f"parametrization={parametrization!r} requires `s`")
    return s


def low_rank_correlation(
    W: Tensor,
    s: Optional[Tensor] = None,
    test_mask: Optional[Tensor] = None,
    jitter: float = 1e-4,
    parametrization: str = "covnorm",
    lam: Optional[Tensor] = None,
) -> Tensor:
    """Build per-batch correlation matrices Sigma from raw copula-head outputs.

    Args:
        W: (B, N, r) low-rank factor.
        s: (B, N) per-row scalar: softplus(s) diagonal variance for
            "covnorm"/"sparse_covnorm", a sigmoid gate for "cossim", unused for
            "tanhnorm".
        test_mask: unused.
        jitter: added to the diagonal, then renormalized back to unit diagonal.
        parametrization: "covnorm", "cossim", "tanhnorm" or "sparse_covnorm".
        lam: (B,) or (1,) raw soft threshold, required for "sparse_covnorm".

    Returns:
        (B, N, N) symmetric positive-definite Sigma with unit diagonal.
    """
    B, N, _ = W.shape
    eye = torch.eye(N, device=W.device, dtype=W.dtype).expand(B, N, N)

    if parametrization == "covnorm":
        D = F.softplus(_require_s(s, parametrization))  # (B, N) > 0
        S = torch.matmul(W, W.transpose(-1, -2))  # (B, N, N)
        S = S + torch.diag_embed(D)
        diag = S.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
        inv_sqrt = diag.rsqrt()
        Sigma = S * inv_sqrt.unsqueeze(-1) * inv_sqrt.unsqueeze(-2)
        return _renormalize_to_unit_diagonal(Sigma + jitter * eye)
    elif parametrization == "cossim":
        factor = cossim_correlation(W, _require_s(s, parametrization))
    elif parametrization == "tanhnorm":
        factor = tanhnorm_correlation(W)
    elif parametrization == "sparse_covnorm":
        if lam is None:
            raise ValueError("parametrization='sparse_covnorm' requires `lam`")
        factor = sparse_covnorm_correlation(W, _require_s(s, parametrization), lam)
    else:
        raise ValueError(f"unknown correlation parametrization: {parametrization!r}")

    return _renormalize_to_unit_diagonal(factor.dense() + jitter * eye)


def low_rank_correlation_factor(
    W: Tensor,
    s: Optional[Tensor] = None,
    jitter: float = 1e-4,
    parametrization: str = "covnorm",
    lam: Optional[Tensor] = None,
) -> LowRankCorrelationFactor:
    """The same Sigma as low_rank_correlation, as a low-rank-plus-diagonal factor.

    With R = U U^T + diag(D) and G = ||U_i||^2 + D_i + jitter,
    Sigma = U' U'^T + diag(D') where U' = G^{-1/2} U and D' = (D + jitter) / G.
    The result's .dense() equals low_rank_correlation(...) up to rounding.
    """
    if parametrization == "covnorm":
        # Same diagonal as low_rank_correlation's covnorm branch (softplus(s), clamp 1e-12).
        D_raw = F.softplus(_require_s(s, parametrization))
        c = ((W * W).sum(-1) + D_raw).clamp_min(1e-12)
        U = W * c.rsqrt().unsqueeze(-1)
        D = D_raw / c
    else:
        if parametrization == "cossim":
            factor = cossim_correlation(W, _require_s(s, parametrization))
        elif parametrization == "tanhnorm":
            factor = tanhnorm_correlation(W)
        elif parametrization == "sparse_covnorm":
            if lam is None:
                raise ValueError("parametrization='sparse_covnorm' requires `lam`")
            factor = sparse_covnorm_correlation(W, _require_s(s, parametrization), lam)
        else:
            raise ValueError(f"unknown correlation parametrization: {parametrization!r}")
        U, D = factor.U, factor.D

    D = D + jitter
    gamma = ((U * U).sum(-1) + D).clamp_min(1e-12)
    return LowRankCorrelationFactor(U=U * gamma.rsqrt().unsqueeze(-1), D=D / gamma)


def build_copula(
    out: dict[str, Tensor],
    jitter: float = 1e-4,
    parametrization: str = "covnorm",
) -> GaussianCopulaMixture:
    """Build normalized factors for likelihood and trajectory sampling."""
    W, s, lam = out["W"], out.get("s"), out.get("lam")
    logits = out.get("mixture_logits")
    if logits is None:
        factor = low_rank_correlation_factor(W, s, jitter, parametrization, lam)
        return GaussianCopulaMixture(factor.U.unsqueeze(1), factor.D.unsqueeze(1), W.new_zeros((W.shape[0], 1)))

    b, k, n, rank = W.shape
    factor = low_rank_correlation_factor(
        W.flatten(0, 1),
        None if s is None else s.flatten(0, 1),
        jitter,
        parametrization,
        None if lam is None else lam.expand(b, k).reshape(-1),
    )
    means = out.get("mixture_means")
    if means is not None:
        # A shift shared by all components leaves the copula unchanged; center it out.
        means = means - (logits.softmax(dim=-1).unsqueeze(-1) * means).sum(dim=1, keepdim=True)
    return GaussianCopulaMixture(factor.U.reshape(b, k, n, rank), factor.D.reshape(b, k, n), logits, means)


def build_sigma(
    out: dict,
    cfg: DictConfig,
    jitter: float = 1e-4,
    test_mask: Optional[Tensor] = None,
) -> Tensor:
    """Dense correlation summary from a CopulaTabICL forward pass."""
    parametrization = cfg.model.get("correlation_parametrization", "covnorm")
    if "mixture_logits" in out:
        return build_copula(out, jitter, parametrization).correlation_summary()
    return low_rank_correlation(
        out["W"],
        out.get("s"),
        test_mask=test_mask,
        jitter=jitter,
        parametrization=parametrization,
        lam=out.get("lam"),
    )


class ContextMixtureGate(nn.Module):
    """A position-free context self-attention block and one readout seed per component."""

    def __init__(self, num_components: int, width: int = 32) -> None:
        super().__init__()
        self.feature_encoder = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.row_encoder = nn.Linear(width + 1, width)
        self.interaction = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True)
        self.seeds = nn.Parameter(torch.randn(num_components, width) * 0.1)
        self.readout = nn.MultiheadAttention(width, 4, batch_first=True)
        hidden = nn.Linear(width + 1, width)
        projection = nn.Linear(width, 1)
        self.logit_head = nn.Sequential(hidden, nn.SiLU(), projection)
        self.bias = nn.Parameter(torch.zeros(num_components))
        nn.init.normal_(projection.weight, std=0.01)
        nn.init.zeros_(projection.bias)

    def forward(self, x: Tensor, z: Tensor, mask: Tensor) -> Tensor:
        valid = mask.unsqueeze(-1)
        count = mask.sum(dim=1, keepdim=True)
        count_safe = count.clamp_min(1).unsqueeze(-1)
        # Re-standardize within the context to cancel upstream joint affine normalization.
        x = x.float().masked_fill(~valid, 0)
        centered = (x - x.sum(dim=1, keepdim=True) / count_safe).masked_fill(~valid, 0)
        var = centered.square().sum(dim=1, keepdim=True) / count_safe
        scale = torch.where(var > 0, var.clamp_min(torch.finfo(x.dtype).tiny).sqrt(), 1)
        x = (centered / scale).to(self.seeds.dtype)
        z = z.masked_fill(~mask, 0).to(x.dtype)
        pairs = torch.stack((x, z.unsqueeze(-1).expand_as(x)), dim=-1)
        features = self.feature_encoder(pairs).mean(dim=-2)
        rows = self.row_encoder(torch.cat((features, z.unsqueeze(-1)), dim=-1))

        # A fallback token is visible only to an episode with no valid context rows.
        rows = torch.cat((rows, rows.new_zeros((rows.shape[0], 1, rows.shape[-1]))), dim=1)
        padding = torch.cat((~mask, count > 0), dim=1)
        rows = self.interaction(rows, src_key_padding_mask=padding)
        seeds = self.seeds.unsqueeze(0).expand(rows.shape[0], -1, -1)
        summary, _ = self.readout(seeds, rows, rows, key_padding_mask=padding, need_weights=False)
        size = count.to(summary.dtype).log1p().unsqueeze(1).expand(-1, seeds.shape[1], -1)
        return self.logit_head(torch.cat((summary, size), dim=-1)).squeeze(-1) + self.bias


class CopulaTabICL(nn.Module):
    """Tabular ICL backbone without its quantile decoder, plus a copula head.

    feature_extractor maps a batch to (B, N_test, feature_dim) test-row features.
    copula_head projects them to (W, s), or to W alone for "tanhnorm".
    "sparse_covnorm" also learns one global soft threshold, sparse_lambda_raw.
    """

    def __init__(
        self,
        base: nn.Module,
        rank: int,
        correlation_parametrization: str = "covnorm",
        backbone_name: str = "tabicl",
        num_components: int = 1,
        mixture_weights: str = "global",
        sigma_jitter: float = 1e-4,
        mixture_means: bool = False,
        marginal_features: bool = False,
        y_train_input: str = "none",
        predict_mean: bool = False,
    ) -> None:
        super().__init__()
        self.marginal_features = marginal_features
        if y_train_input not in Y_TRAIN_INPUTS:
            raise ValueError(f"model.y_train_input must be one of {Y_TRAIN_INPUTS}")
        self.y_train_input = y_train_input
        # The frozen marginal is held outside the module tree (set_marginal): it is neither
        # trained nor saved with the copula, and the checkpoint's cfg names it.
        self.__dict__["_marginal"] = None
        if mixture_means and num_components < 2:
            raise ValueError("model.mixture_means needs model.num_components > 1 (one component has no mean)")
        if num_components < 1:
            raise ValueError("model.num_components must be positive")
        if predict_mean and num_components > 1:
            raise ValueError("model.predict_mean needs model.num_components == 1 (mixtures use model.mixture_means)")
        if mixture_weights not in {"global", "context"}:
            raise ValueError("model.mixture_weights must be global or context")
        self.num_components = num_components
        self.mixture_weights = mixture_weights
        self.sigma_jitter = sigma_jitter
        self.mixture_means = mixture_means
        # Discover the feature dimension, then replace the quantile decoder with Identity.
        in_features = copula_backbones.strip_decoder(base)

        # 2. Save the (now feature-only) backbone.
        self.feature_extractor = base
        self.backbone_name = backbone_name
        self.rank = rank
        self.feature_dim = in_features
        self.correlation_parametrization = correlation_parametrization

        # Copula head: r columns for W, plus one for s unless tanhnorm, plus a last column m
        # (the per-query z-space mean) when predict_mean.
        self.predict_mean = predict_mean
        head_out_dim = rank if correlation_parametrization in _NO_SCALAR_COLUMN else rank + 1
        # Optional last column: the component mean mu_k at each query point.
        self.mean_column = head_out_dim
        head_out_dim += int(mixture_means) + int(predict_mean)
        self.copula_head = nn.Linear(in_features, num_components * head_out_dim)
        nn.init.normal_(self.copula_head.weight, std=0.02)
        nn.init.zeros_(self.copula_head.bias)
        if predict_mean:
            # Start at the zero-mean model: m = 0 at step 0.
            nn.init.zeros_(self.copula_head.weight[-1])

        if num_components > 1:
            if mixture_weights == "context":
                self.context_gate = ContextMixtureGate(num_components)
            else:
                self.global_logits = nn.Parameter(torch.zeros(num_components))

        if correlation_parametrization == "sparse_covnorm":
            # softplus(-6) ~= 0.0025 starts the threshold near-inactive; at 0 the relu has no gradient.
            self.sparse_lambda_raw = nn.Parameter(torch.full((num_components,), -6.0))

    def set_marginal(self, marginal: Any) -> None:
        """Attach the frozen marginal whose summaries model.marginal_features feeds the backbone."""
        self.__dict__["_marginal"] = marginal

    def _marginal_on(self, device: torch.device) -> Any:
        marginal = self.__dict__["_marginal"]
        if marginal is None:
            raise RuntimeError("model.marginal_features is on but no marginal is attached (set_marginal)")
        if next(marginal.parameters()).device != device:
            marginal.to(device)
        return marginal

    def context_logits(self, batch: dict[str, Tensor]) -> Tensor | None:
        """Compute mixture logits once from the fixed, pre-PIT-aligned context."""
        if self.num_components == 1:
            return None
        x, z = batch.get("gate_x_train", batch["x_train"]), batch.get("gate_z_train", batch["z_train"])
        if self.y_train_input == "replace":
            z = scaled_y_train(batch).to(z.dtype)
        if self.mixture_weights == "global":
            return self.global_logits.expand(x.shape[0], -1)
        mask = batch.get("train_mask")
        if mask is None:
            mask = torch.ones_like(z, dtype=torch.bool)
        return self.context_gate(x, z, mask.bool())

    def forward(self, batch: dict[str, Tensor], *, mixture_logits: Tensor | None = None) -> dict[str, Tensor]:
        """Keep the legacy K=1 outputs. For K>1 insert a component axis and add logits.

        K=1 returns W: (B, N_max, r), plus s: (B, N_max) unless the parametrization is
        "tanhnorm", plus lam for "sparse_covnorm", plus m: (B, N_max) when predict_mean
        (z_test ~ N(m, R)).
        """
        x_train = batch["x_train"]  # (B, P_max, d_x)
        x_test = batch["x_test"]  # (B, N_max, d_x)
        z_train = batch["z_train"]  # (B, P_max) — Z-space context labels
        if self.marginal_features:
            f_train, f_test = marginal_feature_columns(self._marginal_on(x_train.device), batch)
            x_train = torch.cat([x_train, f_train.to(x_train.dtype)], dim=-1)  # (B, P_max, d_x + 2)
            x_test = torch.cat([x_test, f_test.to(x_test.dtype)], dim=-1)  # (B, N_max, d_x + 2)
        if self.y_train_input == "append":
            y_col = scaled_y_train(batch).to(x_train.dtype).unsqueeze(-1)
            x_train = torch.cat([x_train, y_col], dim=-1)
            x_test = torch.cat([x_test, x_test.new_zeros(*x_test.shape[:-1], 1)], dim=-1)
        elif self.y_train_input == "replace":
            z_train = scaled_y_train(batch).to(z_train.dtype)

        X = torch.cat([x_train, x_test], dim=1)  # (B, T, d_x)
        features = self.feature_extractor(X, z_train)  # (B, N_max, feature_dim)
        # Cast backbone features to the head's dtype (TabICL may return float16).
        features = features.to(dtype=self.copula_head.weight.dtype)
        head_out = self.copula_head(features)
        if self.num_components > 1:
            head_out = head_out.unflatten(-1, (self.num_components, -1)).transpose(1, 2)
            if mixture_logits is None:
                mixture_logits = self.context_logits(batch)
        W = head_out[..., : self.rank]  # (B, N_max, r)

        out = {"W": W}
        if mixture_logits is not None:
            out["mixture_logits"] = mixture_logits
        if self.correlation_parametrization not in _NO_SCALAR_COLUMN:
            out["s"] = head_out[..., self.rank]  # (B, N_max)
        if self.mixture_means:
            out["mixture_means"] = head_out[..., self.mean_column]  # (B, K, N_max)
        if self.predict_mean:
            out["m"] = head_out[..., self.mean_column]  # (B, N_max)
        if self.correlation_parametrization == "sparse_covnorm":
            out["lam"] = self.sparse_lambda_raw
        return out


def build_copula_transformer(cfg: DictConfig) -> CopulaTabICL:
    """Construct CopulaTabICL from cfg.

    Reads cfg.model.{backbone, rank, correlation_parametrization,
    unfreeze_backbone}, cfg.tabicl.{pretrained, ckpt, recompute, arch} and
    cfg.lora.{enabled, rank, alpha, target, stages}.
    """
    backbone_name = str(cfg.model.get("backbone", "tabicl"))
    if backbone_name not in COPULA_BACKBONES:
        raise ValueError(f"Unknown cfg.model.backbone={backbone_name!r}; expected one of {list(COPULA_BACKBONES)}.")
    base = copula_backbones.load_raw_backbone(backbone_name, cfg)

    model = CopulaTabICL(
        base=base,
        rank=int(cfg.model.rank),
        correlation_parametrization=str(cfg.model.get("correlation_parametrization", "covnorm")),
        backbone_name=backbone_name,
        num_components=int(cfg.model.get("num_components", 1)),
        mixture_weights=str(cfg.model.get("mixture_weights", "global")),
        sigma_jitter=float(cfg.model.get("sigma_jitter", 1e-4)),
        mixture_means=bool(cfg.model.get("mixture_means", False)),
        marginal_features=bool(cfg.model.get("marginal_features", False)),
        y_train_input=str(cfg.model.get("y_train_input", "none")),
        predict_mean=bool(cfg.model.get("predict_mean", False)),
    )
    if model.marginal_features:
        from copula_inter.marginal.pit import load_tabicl, resolve_pit_ckpt

        ckpt = cfg.model.get("marginal_features_ckpt") or resolve_pit_ckpt(cfg)
        if ckpt is None:
            raise ValueError("model.marginal_features needs model.marginal_features_ckpt or a TabICL PIT checkpoint")
        model.set_marginal(load_tabicl(str(ckpt), device="cpu"))
        print(f"[copula] marginal_features: backbone sees the mean/log-spread of the frozen marginal {ckpt}")

    lora_cfg = cfg.get("lora", {})
    if bool(lora_cfg.get("enabled", False)):
        from copula_inter.marginal.lora import apply_lora

        n = apply_lora(
            backbone=model.feature_extractor,
            rank=int(lora_cfg.get("rank", 8)),
            alpha=float(lora_cfg.get("alpha", 16.0)),
            target=str(lora_cfg.get("target", "qkvo")),
            stages=list(lora_cfg.get("stages", ["icl", "row", "col"])),
        )
        print(
            f"LoRA applied: {n} MultiheadAttention modules replaced "
            f"(rank={lora_cfg.get('rank', 8)}, alpha={lora_cfg.get('alpha', 16.0)}, "
            f"target={lora_cfg.get('target', 'qkvo')}, stages={list(lora_cfg.get('stages', ['icl', 'row', 'col']))})"
        )
        # copula_head is always trainable; backbone LoRA params set by apply_lora
        return model

    unfreeze = bool(cfg.model.get("unfreeze_backbone", True))
    if not unfreeze:
        for p in model.feature_extractor.parameters():
            p.requires_grad_(False)
    return model


def predict_copula_chunks(model: CopulaTabICL, batch: dict[str, Tensor], query_batch: int) -> GaussianCopulaMixture:
    """Assemble factors for a complete query event, with one gate evaluation."""
    if query_batch < 1:
        raise ValueError("query_batch must be positive")
    logits = model.context_logits(batch)
    factors = []
    for x_query in batch["x_test"].split(query_batch, dim=1):
        out = model({**batch, "x_test": x_query}, mixture_logits=logits)
        prediction = build_copula(
            {key: value.float() for key, value in out.items()}, model.sigma_jitter, model.correlation_parametrization
        )
        factors.append(prediction)
    means = [part.M for part in factors]
    return GaussianCopulaMixture(
        torch.cat([part.U for part in factors], dim=2),
        torch.cat([part.D for part in factors], dim=2),
        factors[0].logits,
        None if means[0] is None else torch.cat([m for m in means if m is not None], dim=2),
    )
