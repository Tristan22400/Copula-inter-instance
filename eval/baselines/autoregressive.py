"""Joint predictive density from a marginal model alone, by the chain rule.

Reveal the test points one at a time, each prediction conditioned on the
context and the points already revealed:

    log p(y_1..y_N | ctx) = sum_i log p(y_s(i) | ctx, y_s(1)..y_s(i-1))

The model always sees the same P + N rows; only the context/query boundary
moves, so step 0 equals the one-shot PIT's log_pdf_test. Split as
marginal = one-shot NLL, total = chain NLL, copula = total - marginal.

conditioning="teacher_forcing" (default) appends the true y, giving an exact
joint log-density; "sample" appends a draw (ancestral sampling), which is not
a density of y_test. The total depends on the visit order (default: a seeded
random permutation per episode).

Cost. Context rows attend to each other in both TabICL and TabPFN, and their
preprocessing (feature and target z-norm, TabPFN's fingerprint salt) is taken
over the context, so revealing one point changes every context row's keys and
values: no KV cache carries over from one step to the next exactly. Under
teacher forcing, though, every step's context is known in advance, so the steps
are independent forwards. backend_teacher_forced_log_pdf therefore runs every
(episode, step) pair that has the same context size in one batched forward,
across episodes and steps, instead of N sequential forwards per episode.
"""

from __future__ import annotations

import time
import zlib
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np
import torch

from copula_inter.marginal.pit import tabicl_forward
from eval.configs.constants import AR_CONDITIONINGS, AR_ORDERS

if TYPE_CHECKING:
    from copula_inter.marginal.pit import TabICLLike

__all__ = [
    "autoregressive_log_pdf",
    "backend_autoregressive_log_pdf",
    "backend_teacher_forced_log_pdf",
    "ar_parts_from_log_pdf",
    "AR_MAX_CELLS",
    "AR_ORDERS",
    "AR_CONDITIONINGS",
]

# Members per batched chain forward are capped so that members * context rows * features stays
# below this. TabPFN-3.5 on an RTX A6000 (float32, d_x=6): throughput stops growing past about
# 16 members of 576 rows (~5.5e4 cells), and 128 members of 576 rows (4.4e5 cells) peak at 5.4 GiB.
AR_MAX_CELLS = 1 << 17

# One chain episode: x_train (P, d_x), y_train (P,), x_test (N, d_x), y_test (N,).
ChainEpisode = tuple[Any, Any, Any, Any]


def _orderings(
    B: int,
    N: int,
    order: str,
    seed: int,
    episode_indices: Optional[list[int]],
) -> torch.Tensor:
    """(B, N) visit orders, seeded per episode from zlib.crc32 of (seed, global index); "natural" is 0..N-1."""
    if order not in AR_ORDERS:
        raise ValueError(f"order must be one of {AR_ORDERS}, got {order!r}")
    if order == "natural":
        return torch.arange(N).unsqueeze(0).expand(B, N).contiguous()
    idxs = episode_indices if episode_indices is not None else list(range(B))
    rows = []
    for b in range(B):
        g = torch.Generator()
        g.manual_seed(zlib.crc32(f"ar-order:{seed}:{int(idxs[b])}".encode()) & 0x7FFFFFFF)
        rows.append(torch.randperm(N, generator=g))
    return torch.stack(rows)


@torch.no_grad()
def autoregressive_log_pdf(
    tabicl: TabICLLike,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    *,
    order: str = "random",
    conditioning: str = "teacher_forcing",
    max_context: Optional[int] = None,
    seed: int = 0,
    episode_indices: Optional[list[int]] = None,
    progress_every: int = 0,
) -> dict:
    """Chain-rule log-densities at every test point of B episodes sharing P and N.

    Args:
        tabicl: TabICL marginal module.
        x_train: (B, P, d_x).
        y_train: (B, P) raw targets.
        x_test: (B, N, d_x).
        y_test: (B, N) raw targets.
        order: "random" (seeded per episode) or "natural".
        conditioning: "teacher_forcing" or "sample".
        max_context: cap on context rows (the P context rows are always kept;
            the oldest revealed points are dropped first).
        seed: run seed, mixed with each episode's global index.
        episode_indices: global episode indices (default 0..B-1).
        progress_every: print progress every this many steps (0 = silent).

    Returns:
        dict with log_pdf (B, N) in raw nats in the episodes' own test order,
        order (B, N) the visit order, and appended (B, N) the values appended at
        each step (visit order, raw units).
    """
    if conditioning not in AR_CONDITIONINGS:
        raise ValueError(f"conditioning must be one of {AR_CONDITIONINGS}, got {conditioning!r}")
    B, P, d_x = x_train.shape
    N = x_test.shape[1]
    device, dtype = x_train.device, x_train.dtype

    # Scale y by the context's mean/std, fixed for the whole chain (as normalize_targets).
    mean = y_train.mean(dim=-1, keepdim=True)  # (B, 1)
    std = y_train.std(dim=-1, keepdim=True).clamp(min=1e-8)  # (B, 1)
    y_train_s = (y_train - mean) / std
    y_test_s = (y_test - mean) / std

    visit = _orderings(B, N, order, seed, episode_indices).to(device)  # (B, N)

    # Context buffer: the P context rows, then room for every revealed point.
    ctx_x = torch.empty(B, P + N, d_x, device=device, dtype=dtype)
    ctx_y = torch.empty(B, P + N, device=device, dtype=y_train_s.dtype)
    ctx_x[:, :P] = x_train
    ctx_y[:, :P] = y_train_s

    log_pdf_s = torch.empty(B, N, device=device, dtype=y_train_s.dtype)
    appended = torch.empty(B, N, device=device, dtype=y_train_s.dtype)
    bidx = torch.arange(B, device=device)

    for i in range(N):
        rem = visit[:, i:]  # (B, N-i)
        x_rem = x_test.gather(1, rem.unsqueeze(-1).expand(-1, -1, d_x))  # (B, N-i, d_x)

        lo = 0 if max_context is None else max(0, (P + i) - int(max_context))
        if lo > 0:
            # Keep the episode's own context, drop the oldest revealed points.
            ctx_keep_x = torch.cat([ctx_x[:, :P], ctx_x[:, P + lo : P + i]], dim=1)
            ctx_keep_y = torch.cat([ctx_y[:, :P], ctx_y[:, P + lo : P + i]], dim=1)
        else:
            ctx_keep_x, ctx_keep_y = ctx_x[:, : P + i], ctx_y[:, : P + i]

        X = torch.cat([ctx_keep_x, x_rem], dim=1)  # (B, n_ctx+N-i, d_x)
        logits = tabicl_forward(tabicl, X, ctx_keep_y)  # (B, N-i, Q)
        # TabICL may return its output on CPU; move it back.
        logits = logits.to(device)
        # Only the point revealed at this step is scored.
        dist = tabicl.quantile_dist(logits[:, 0, :])  # batch_shape (B,)

        tgt = visit[:, i]  # (B,)
        y_true = y_test_s[bidx, tgt]  # (B,)
        log_pdf_s[bidx, tgt] = dist.log_prob(y_true).to(log_pdf_s.dtype)

        if conditioning == "teacher_forcing":
            y_next = y_true
        else:
            # CPU generator per step, moved to the device.
            g = torch.Generator()
            g.manual_seed(zlib.crc32(f"ar-sample:{seed}:{i}".encode()) & 0x7FFFFFFF)
            u = torch.rand(B, generator=g, dtype=torch.float32).to(device)
            # TabICL's icdf reads the trailing axis as quantile levels: one level per row.
            y_next = dist.icdf(u.unsqueeze(-1)).squeeze(-1).to(ctx_y.dtype)

        ctx_x[:, P + i] = x_rem[:, 0, :]
        ctx_y[:, P + i] = y_next
        appended[:, i] = y_next

        if progress_every and (i + 1) % progress_every == 0:
            print(f"    [ar] step {i + 1}/{N}", flush=True)

    # Back to raw nats: log p_raw = log p_scaled - log(std).
    return {
        "log_pdf": log_pdf_s - std.log(),
        "order": visit,
        "appended": appended * std + mean,
    }


def _as_numpy(a: Any, dtype: type) -> np.ndarray:
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=dtype)


@torch.no_grad()
def backend_teacher_forced_log_pdf(
    name: str,
    regressor: Any,
    episodes: Sequence[ChainEpisode],
    *,
    order: str = "random",
    max_context: Optional[int] = None,
    seed: int = 0,
    episode_indices: Optional[Sequence[int]] = None,
    max_cells: int = AR_MAX_CELLS,
    progress_every_s: float = 0.0,
) -> list[dict[str, torch.Tensor]]:
    """The teacher-forced chain of a generic backend for many episodes, steps batched by context size.

    Step i of episode e scores y_test[s_e(i)] given context = the P_e context rows plus the
    revealed points s_e(lo..i-1) (lo > 0 only under max_context). With teacher forcing these
    contexts are fixed in advance, so every (e, i) is an independent backend_pit call with one
    query row; the calls whose contexts have the same size and feature count run as members of
    one forward (at most max_cells = members * rows * features each). The values are those of the
    one-step-at-a-time chain: only the batch an episode-step shares its forward with changes.

    Episodes may differ in P, N and d_x. Target scaling, visit orders (seeded by
    episode_indices, default 0..E-1) and units are those of backend_autoregressive_log_pdf.

    Returns:
        One dict per episode: log_pdf (N,) float64 raw nats in the episode's own test order, and
        order (N,) the visit order.
    """
    from copula_inter.marginal.finetune_adapters import backend_pit

    if order not in AR_ORDERS:
        raise ValueError(f"order must be one of {AR_ORDERS}, got {order!r}")
    if max_context is not None and int(max_context) < 1:
        raise ValueError(f"max_context must be positive, got {max_context}")
    idxs = list(episode_indices) if episode_indices is not None else list(range(len(episodes)))
    if len(idxs) != len(episodes):
        raise ValueError("episode_indices must name one global index per episode")

    # Per episode, in visit order: the context rows, the scaled targets and the log(std) shift.
    x_ctx, y_ctx, x_rev, y_rev, log_std, visits = [], [], [], [], [], []
    for (x_tr, y_tr, x_te, y_te), idx in zip(episodes, idxs):
        y_tr64 = _as_numpy(y_tr, np.float64)
        y_te64 = _as_numpy(y_te, np.float64)
        mean = y_tr64.mean()
        std = max(float(y_tr64.std(ddof=1)), 1e-8)  # torch.std's unbiased estimate, as the stepwise chain
        visit = _orderings(1, y_te64.shape[0], order, seed, [int(idx)])[0].numpy()
        x_ctx.append(_as_numpy(x_tr, np.float32))
        y_ctx.append(((y_tr64 - mean) / std).astype(np.float32))
        x_rev.append(_as_numpy(x_te, np.float32)[visit])
        y_rev.append(((y_te64 - mean) / std)[visit])
        log_std.append(float(np.log(std)))
        visits.append(visit)

    # (context size, d_x) -> [(episode, step, first kept revealed point)].
    groups: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for e, (x_c, x_r) in enumerate(zip(x_ctx, x_rev)):
        P, d_x = x_c.shape
        for i in range(x_r.shape[0]):
            lo = 0 if max_context is None else max(0, P + i - int(max_context))
            groups[(P + i - lo, d_x)].append((e, i, lo))

    log_pdf_s = [np.empty(v.shape[0]) for v in visits]
    n_jobs = sum(len(v) for v in groups.values())
    done, t0, last = 0, time.time(), time.time()
    for (n_ctx, d_x), jobs in sorted(groups.items()):
        members = max(1, int(max_cells) // ((n_ctx + 1) * max(d_x, 1)))
        for start in range(0, len(jobs), members):
            chunk = jobs[start : start + members]
            xc = [np.concatenate([x_ctx[e], x_rev[e][lo:i]]) for e, i, lo in chunk]
            yc = [np.concatenate([y_ctx[e], y_rev[e][lo:i].astype(np.float32)]) for e, i, lo in chunk]
            xq = [x_rev[e][i : i + 1] for e, i, _ in chunk]
            yq = [np.array([y_rev[e][i]], dtype=np.float32) for e, i, _ in chunk]
            _, lp = backend_pit(name, regressor, xc, yc, xq, yq)
            lp_np = lp[:, 0].double().cpu().numpy()
            for (e, i, _), v in zip(chunk, lp_np):
                log_pdf_s[e][i] = v
            done += len(chunk)
            if progress_every_s and time.time() - last >= progress_every_s:
                last = time.time()
                rate = done / (last - t0)
                print(
                    f"    [ar] {done}/{n_jobs} episode-steps, {rate:.0f}/s, "
                    f"ETA {(n_jobs - done) / max(rate, 1e-9) / 60:.1f} min",
                    flush=True,
                )

    out = []
    for e, visit in enumerate(visits):
        own = np.empty_like(log_pdf_s[e])
        own[visit] = log_pdf_s[e] - log_std[e]
        out.append({"log_pdf": torch.from_numpy(own), "order": torch.from_numpy(visit).long()})
    return out


@torch.no_grad()
def backend_autoregressive_log_pdf(
    name: str,
    regressor: Any,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    *,
    order: str = "random",
    conditioning: str = "teacher_forcing",
    max_context: Optional[int] = None,
    seed: int = 0,
    episode_indices: Optional[list[int]] = None,
) -> dict:
    """autoregressive_log_pdf for a generic backend (tabpfn35_fast, kumo_small) through backend_pit.

    The same chain, orders, target scaling, max_context and outputs as the TabICL version. These
    backends score each query row against the context only, so each step queries just the point it
    reveals; the first step therefore equals the one-shot PIT's log_pdf_test. Teacher forcing runs
    through backend_teacher_forced_log_pdf (steps batched by context size). Sampling ("sample")
    draws the revealed value by inverting the backend's quantile function at a uniform draw, one
    step at a time.
    """
    from copula_inter.marginal.finetune_adapters import _native_levels, backend_pit, backend_quantiles

    if conditioning not in AR_CONDITIONINGS:
        raise ValueError(f"conditioning must be one of {AR_CONDITIONINGS}, got {conditioning!r}")
    B, P, d_x = x_train.shape
    N = x_test.shape[1]
    if conditioning == "teacher_forcing":
        outs = backend_teacher_forced_log_pdf(
            name,
            regressor,
            [(x_train[b], y_train[b], x_test[b], y_test[b]) for b in range(B)],
            order=order,
            max_context=max_context,
            seed=seed,
            episode_indices=episode_indices,
        )
        visit_tf = torch.stack([o["order"] for o in outs])
        return {
            "log_pdf": torch.stack([o["log_pdf"] for o in outs]),
            "order": visit_tf,
            "appended": y_test.detach().double().cpu().gather(1, visit_tf),
        }
    mean = y_train.double().mean(dim=-1, keepdim=True).cpu()
    std = y_train.double().std(dim=-1, keepdim=True).clamp(min=1e-8).cpu()
    y_train_s = ((y_train.double().cpu() - mean) / std).numpy()
    y_test_s = ((y_test.double().cpu() - mean) / std).numpy()
    xq_all = x_test.detach().cpu().numpy()
    visit = _orderings(B, N, order, seed, episode_indices)  # (B, N), CPU
    ctx_x = np.empty((B, P + N, d_x), dtype=np.float32)
    ctx_y = np.empty((B, P + N), dtype=np.float32)
    ctx_x[:, :P] = x_train.detach().cpu().numpy()
    ctx_y[:, :P] = y_train_s
    log_pdf_s = torch.empty(B, N, dtype=torch.float64)
    appended = np.empty((B, N))
    levels = _native_levels(name)
    rows = np.arange(B)
    for i in range(N):
        tgt = visit[:, i].numpy()
        xq = [xq_all[b, tgt[b]][None] for b in range(B)]
        yq_true = y_test_s[rows, tgt]
        lo = 0 if max_context is None else max(0, (P + i) - int(max_context))
        xc = [np.concatenate([ctx_x[b, :P], ctx_x[b, P + lo : P + i]]) for b in range(B)]
        yc = [np.concatenate([ctx_y[b, :P], ctx_y[b, P + lo : P + i]]) for b in range(B)]
        _, lp = backend_pit(name, regressor, xc, yc, xq, [np.array([v], dtype=np.float32) for v in yq_true])
        log_pdf_s[torch.as_tensor(rows), torch.as_tensor(tgt)] = lp[:, 0].double().cpu()
        if conditioning == "teacher_forcing":
            y_next = yq_true
        else:
            g = np.random.default_rng(zlib.crc32(f"ar-sample:{seed}:{i}".encode()))
            u = g.random(B)
            q = backend_quantiles(name, regressor, xc, yc, xq, levels)[:, 0].double().cpu().numpy()  # (B, Q)
            y_next = np.array([np.interp(u[b], levels, q[b]) for b in range(B)])
        ctx_x[rows, P + i] = xq_all[rows, tgt]
        ctx_y[:, P + i] = y_next
        appended[:, i] = y_next
    return {
        "log_pdf": log_pdf_s - std.log(),
        "order": visit,
        "appended": torch.as_tensor(appended) * std + mean,
    }


def ar_parts_from_log_pdf(
    ar_log_pdf: torch.Tensor,
    marginal_log_pdf: torch.Tensor,
) -> dict[str, float]:
    """{total, marginal, copula} per point for one episode: marginal from the one-shot log_pdf_test, total from the chain, copula = total - marginal."""
    total = -float(ar_log_pdf.mean())
    marginal = -float(marginal_log_pdf.mean())
    return {"total": total, "marginal": marginal, "copula": total - marginal}
