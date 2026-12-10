"""K-fold PIT driver for the batched marginal backends (tabpfn35_fast, kumo_small).

The backend supplies pit_fn:

    pit_fn(X_context: list of M (n_context, p_x) arrays,
           y_context: list of M (n_context,) arrays,
           X_query:   list of M (n_query, p_x) arrays,
           y_query:   list of M (n_query,) arrays) -> (u, log_pdf), each (M, n_query)

u = F(y_query) and log_pdf = log f(y_query) under the backend's full predictive
distribution, in y_context's units (finetune_adapters.backend_pit). No quantile
grid is involved, so z keeps its tails and the density is proper.

Both backends run all members of a call in one network forward. The driver
therefore stacks every (fold, episode) pair that shares the context and query
sizes into one call: at most two fold sizes exist (P = q K + r gives r folds of
q + 1 and K - r of q), so a K-fold PIT is <= 3 calls (2 fold groups + the test
pass) instead of K + 1, each split only to bound memory (max_cells).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from scipy.special import ndtri

__all__ = [
    "backend_pit_fn",
    "group_by_kept_columns",
    "run_context_pit_batched",
    "run_kfold_pit_batched",
    "take_columns",
]

PitFn = Callable[[list, list, list, list], tuple[np.ndarray, np.ndarray]]

# Members per call are capped so that members * rows * columns stays below this.
# Live generation runs 6 DataLoader workers per GPU, each with its own CUDA
# context, and the trainer leaves them ~1.6 GB each. Peak memory reserved by one
# worker call of 32 GP episodes (P=32, N=256) on an A5000:
#     cells     kumo_small          tabpfn35_fast
#     2**21     1.55 GiB, 0.62 s    2.68 GiB, 1.70 s   (OOM'd the trainer at 6 workers)
#     2**15     0.65 GiB, 0.70 s    1.21 GiB, 1.79 s
#     2**14     0.38 GiB, 0.87 s    0.86 GiB, 1.95 s
DEFAULT_MAX_CELLS = 1 << 15
TABPFN_MAX_CELLS = 1 << 14  # TabPFN's 5000-bin logits make each cell ~2x Kumo's


def backend_pit_fn(name: str, regressor: Any) -> PitFn:
    """pit_fn for a generic backend: finetune_adapters.backend_pit without gradients, as float64 numpy arrays."""
    from copula_inter.marginal.finetune_adapters import backend_pit

    def pit_fn(X_ctx: list, y_ctx: list, X_qry: list, y_qry: list) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            u, log_pdf = backend_pit(name, regressor, X_ctx, y_ctx, X_qry, y_qry)
        return u.double().cpu().numpy(), log_pdf.double().cpu().numpy()

    return pit_fn


def group_by_kept_columns(X_context: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Group a batch of contexts (B, n, C) by how many feature columns vary over their rows.

    Both libraries drop the columns that are constant over the context (a NaN
    column counts as constant) and keep the others in their order, so the
    network only sees the kept columns, compacted. Members that keep the same
    number of columns can therefore share a forward once each one's kept
    columns are gathered (take_columns), whichever columns those are; grouping
    by the exact pattern instead split batches with discrete features into
    hundreds of forwards. With a single context row every column is kept
    (sdm.processing.DropConstantColumns).

    Returns:
        [(member indices (G,), kept column indices (G, C'), ascending per row)],
        one entry per distinct kept-column count C'.
    """
    B, n, C = X_context.shape
    if n <= 1:
        keep = torch.ones(B, C, dtype=torch.bool, device=X_context.device)
    else:
        keep = (X_context != X_context[:, :1]).any(dim=1) & ~X_context.isnan().all(dim=1)
    counts = keep.sum(dim=1)
    groups = []
    for count in torch.unique(counts).tolist():
        members = torch.nonzero(counts == count).squeeze(1)
        cols = torch.nonzero(keep[members])[:, 1].reshape(len(members), count)  # row-major: ascending per member
        groups.append((members, cols))
    return groups


def take_columns(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """x (G, rows, C) restricted to each member's columns cols (G, C'): (G, rows, C')."""
    return x.gather(-1, cols.unsqueeze(1).expand(-1, x.shape[1], -1))


def _probit(u: np.ndarray, eps: float) -> np.ndarray:
    """Phi^{-1}(u) with u clipped to [eps, 1 - eps], as TabICL's PIT (pit._probit)."""
    return ndtri(np.clip(u, eps, 1.0 - eps))


def _chunked_pit(
    pit_fn: PitFn, X_ctx: list, y_ctx: list, X_qry: list, y_qry: list, max_cells: int
) -> tuple[np.ndarray, np.ndarray]:
    """pit_fn over M same-shape members, in chunks of at most max_cells members * rows * columns."""
    M = len(X_ctx)
    rows = X_ctx[0].shape[0] + X_qry[0].shape[0]
    cols = X_ctx[0].shape[1] + 1
    step = max(1, max_cells // (rows * cols))
    parts = [
        pit_fn(X_ctx[i : i + step], y_ctx[i : i + step], X_qry[i : i + step], y_qry[i : i + step])
        for i in range(0, M, step)
    ]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def run_context_pit_batched(
    pit_fn: PitFn,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    k_folds: int = 10,
    eps: float = 1e-6,
    seed: int = 0,
    max_cells: int | None = None,
) -> np.ndarray:
    """K-fold context z scores (B, P) from features (B, P, d) and scaled targets (B, P).

    Each held-out row uses the other folds of its own episode. Episode b's
    folds are default_rng(seed + b).permutation(P) % K. The returned probits
    clip probabilities to [eps, 1-eps]. The memory limit counts cells per call.
    """
    B, P, _p_x = X_train.shape
    K = min(int(k_folds), P)
    max_cells = DEFAULT_MAX_CELLS if max_cells is None else max_cells

    fold_ids = [np.random.default_rng(seed + b).permutation(P) % K for b in range(B)]
    # (fold k, episode b) members grouped by held-out size; the context size is P minus it.
    groups: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for k in range(K):
        for b in range(B):
            held = fold_ids[b] == k
            qry_idx, ctx_idx = np.where(held)[0], np.where(~held)[0]
            if qry_idx.size and ctx_idx.size:
                groups.setdefault(qry_idx.size, []).append((b, ctx_idx, qry_idx))

    z_train = np.empty((B, P), dtype=np.float32)
    for members in groups.values():
        u_held, _ = _chunked_pit(
            pit_fn,
            [X_train[b][ctx] for b, ctx, _ in members],
            [Y_train[b][ctx] for b, ctx, _ in members],
            [X_train[b][qry] for b, _, qry in members],
            [Y_train[b][qry] for b, _, qry in members],
            max_cells,
        )  # (members, fold size)
        for (b, _, qry), u in zip(members, u_held, strict=True):
            z_train[b, qry] = _probit(u, eps)
    return z_train


def run_kfold_pit_batched(
    pit_fn: PitFn,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    k_folds: int = 10,
    eps: float = 1e-6,
    seed: int = 0,
    max_cells: int | None = None,
) -> dict:
    """Batched context cross-fitting plus a full-context PIT for labeled query rows.

    Targets are scaled by the caller. Returns z_train (B, P), z_test (B, N)
    and log_pdf_test (B, N) in the scaled units. k_folds=0 skips the context
    cross-fitting (z_train = 0), one forward pass instead of k_folds + 1 passes.
    """
    max_cells = DEFAULT_MAX_CELLS if max_cells is None else max_cells
    if int(k_folds) <= 0:  # no context PIT: z_train is zeros (the caller's copula never reads it)
        z_train = np.zeros(X_train.shape[:2], dtype=np.float32)
    else:
        z_train = run_context_pit_batched(pit_fn, X_train, Y_train, k_folds, eps, seed, max_cells)
    u_test, log_pdf_test = _chunked_pit(pit_fn, list(X_train), list(Y_train), list(X_test), list(Y_test), max_cells)
    return {
        "z_train": z_train,
        "z_test": _probit(u_test, eps).astype(np.float32),
        "log_pdf_test": log_pdf_test.astype(np.float32),
    }
