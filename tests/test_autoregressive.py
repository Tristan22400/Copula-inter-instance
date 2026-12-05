"""Tests for eval/baselines/autoregressive.py and its place in eval_checkpoint's tables.

1. Step 0 reproduces the one-shot PIT's log_pdf_test.
2. Teacher forcing appends the true values in visit order.
3. conditioning="sample" appends draws, reproducibly for a seed.
4. Orderings are permutations seeded by global index; "natural" is identity.
5. max_context caps the context rows and keeps the P context points.
6. ar_parts_from_log_pdf: total = marginal + copula.
7. "autoregressive" is in _TOTAL_NLL_ORDER but not _METHOD_ORDER.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from copula_inter.data.era5_live_dataset import _pit_group
from eval.baselines.autoregressive import (
    _orderings,
    ar_parts_from_log_pdf,
    autoregressive_log_pdf,
)
from tests.test_pit_batched import RowIndependentFakeTabICL


class RecordingFakeTabICL(RowIndependentFakeTabICL):
    """RowIndependentFakeTabICL that records the shape of every table it is called with."""

    def __init__(self, q: int = 3) -> None:
        super().__init__(q)
        self.calls: list[tuple[int, int]] = []  # (n_context, n_query)

    def forward(
        self, X: torch.Tensor, y: torch.Tensor, **_kwargs: object
    ) -> torch.Tensor:  # accepts inference_config like TabICL
        self.calls.append((y.shape[1], X.shape[1] - y.shape[1]))
        return super().forward(X, y)


def _episodes(
    B: int = 2, P: int = 6, N: int = 5, d_x: int = 3, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(B, P, d_x, generator=g),
        torch.randn(B, P, generator=g) * 3.0 + 280.0,  # absolute-scale, like ERA5 Kelvin
        torch.randn(B, N, d_x, generator=g),
        torch.randn(B, N, generator=g) * 3.0 + 280.0,
    )


def test_ar_step0_matches_the_one_shot_marginal() -> None:
    torch.manual_seed(0)
    tabicl = RowIndependentFakeTabICL()
    x_tr, y_tr, x_te, y_te = _episodes()

    one_shot = _pit_group(x_tr, y_tr, x_te, y_te, tabicl, k_folds=3)
    assert one_shot is not None
    ar = autoregressive_log_pdf(
        tabicl,
        x_tr,
        y_tr,
        x_te,
        y_te,
        order="natural",
        conditioning="teacher_forcing",
        seed=0,
    )

    # Natural order visits test index 0 first.
    assert torch.allclose(ar["log_pdf"][:, 0], one_shot["log_pdf_test"][:, 0], atol=1e-5)
    # Later points differ from the one-shot values.
    assert not torch.allclose(ar["log_pdf"][:, 1:], one_shot["log_pdf_test"][:, 1:], atol=1e-5)


def test_teacher_forcing_appends_the_truth_in_visit_order() -> None:
    tabicl = RowIndependentFakeTabICL()
    x_tr, y_tr, x_te, y_te = _episodes(seed=1)

    ar = autoregressive_log_pdf(
        tabicl,
        x_tr,
        y_tr,
        x_te,
        y_te,
        order="random",
        conditioning="teacher_forcing",
        seed=7,
    )
    expected = y_te.gather(1, ar["order"])
    assert torch.allclose(ar["appended"], expected, atol=1e-4)


def test_sample_conditioning_departs_from_the_truth_but_is_reproducible() -> None:
    tabicl = QuantileFakeTabICL()  # defined below: real TabICL icdf semantics
    x_tr, y_tr, x_te, y_te = _episodes(seed=2)

    kw: dict[str, Any] = dict(order="natural", conditioning="sample", seed=11)
    a = autoregressive_log_pdf(tabicl, x_tr, y_tr, x_te, y_te, **kw)
    b = autoregressive_log_pdf(tabicl, x_tr, y_tr, x_te, y_te, **kw)

    assert torch.allclose(a["appended"], b["appended"], atol=0)
    assert torch.allclose(a["log_pdf"], b["log_pdf"], atol=0)
    assert not torch.allclose(a["appended"], y_te.gather(1, a["order"]), atol=1e-3)


def test_orderings_are_permutations_keyed_on_the_global_episode_index() -> None:
    B, N = 3, 9
    o = _orderings(B, N, "random", seed=5, episode_indices=[100, 101, 102])
    for b in range(B):
        assert sorted(o[b].tolist()) == list(range(N))
    # Same global indices -> same orders, whatever position they sit at.
    again = _orderings(B, N, "random", seed=5, episode_indices=[100, 101, 102])
    assert torch.equal(o, again)
    shifted = _orderings(2, N, "random", seed=5, episode_indices=[101, 102])
    assert torch.equal(shifted, o[1:])
    # A different global index gives a different order.
    assert not torch.equal(
        _orderings(1, N, "random", seed=5, episode_indices=[100])[0],
        _orderings(1, N, "random", seed=5, episode_indices=[999])[0],
    )
    assert torch.equal(
        _orderings(B, N, "natural", seed=5, episode_indices=None)[0],
        torch.arange(N),
    )


def test_unknown_order_and_conditioning_are_rejected() -> None:
    tabicl = RowIndependentFakeTabICL()
    x_tr, y_tr, x_te, y_te = _episodes(seed=3)
    with pytest.raises(ValueError, match="order must be one of"):
        autoregressive_log_pdf(tabicl, x_tr, y_tr, x_te, y_te, order="spiral")
    with pytest.raises(ValueError, match="conditioning must be one of"):
        autoregressive_log_pdf(tabicl, x_tr, y_tr, x_te, y_te, conditioning="beam")


def test_max_context_caps_the_table_and_keeps_the_episodes_own_context() -> None:
    P, N = 6, 5
    x_tr, y_tr, x_te, y_te = _episodes(B=1, P=P, N=N, seed=4)

    uncapped = RecordingFakeTabICL()
    autoregressive_log_pdf(uncapped, x_tr, y_tr, x_te, y_te, order="natural")
    assert [c[0] for c in uncapped.calls] == [P + i for i in range(N)]
    # Constant table: context + query is always P + N, every step.
    assert all(c[0] + c[1] == P + N for c in uncapped.calls)

    cap = P + 2
    capped = RecordingFakeTabICL()
    autoregressive_log_pdf(
        capped,
        x_tr,
        y_tr,
        x_te,
        y_te,
        order="natural",
        max_context=cap,
    )
    assert [c[0] for c in capped.calls] == [min(P + i, cap) for i in range(N)]
    assert max(c[0] for c in capped.calls) == cap


def test_ar_parts_split_is_exact_and_independence_is_copula_zero() -> None:
    ar = torch.tensor([-1.0, -2.0, -3.0])
    marg = torch.tensor([-1.5, -1.5, -1.5])

    parts = ar_parts_from_log_pdf(ar, marg)
    assert math.isclose(parts["total"], 2.0, rel_tol=1e-9)
    assert math.isclose(parts["marginal"], 1.5, rel_tol=1e-9)
    assert math.isclose(parts["copula"], parts["total"] - parts["marginal"], rel_tol=1e-9)

    same = ar_parts_from_log_pdf(marg, marg)
    assert math.isclose(same["copula"], 0.0, abs_tol=1e-12)


def test_autoregressive_is_a_total_table_row_only() -> None:
    from eval.runners.eval_tables import (
        _METHOD_ORDER,
        _TOTAL_NLL_ORDER,
        _TOTAL_RANK_ORDER,
    )

    assert "autoregressive" in dict(_TOTAL_NLL_ORDER)
    # No correlation matrix: not in the z-space table or best-baseline ranking.
    assert "autoregressive" not in dict(_METHOD_ORDER)
    # Y-space ranks include independence and the best GP, which are not z-space competitors.
    assert "independence_marginal" in dict(_TOTAL_RANK_ORDER)
    assert "best_gp_total" in dict(_TOTAL_RANK_ORDER)


def test_ar_note_warns_on_sampled_conditioning() -> None:
    from eval.runners.eval_tables import _NAN_PARTS, _ar_note

    rows = [{"autoregressive": {"total": 0.5, "marginal": 1.0, "copula": -0.5}}, {"autoregressive": _NAN_PARTS.copy()}]
    forced = _ar_note(rows, "random", "teacher_forcing", None)
    assert forced is not None
    assert "1/2 episodes" in forced and "WARNING" not in forced
    sampled = _ar_note(rows, "random", "sample", 64)
    assert sampled is not None
    assert "WARNING" in sampled and "max_context=64" in sampled
    assert _ar_note([{"autoregressive": _NAN_PARTS.copy()}], "random", "teacher_forcing", None) is None


class QuantileFakeTabICL(RowIndependentFakeTabICL):
    """Row-independent fake whose quantile_dist is TabICL's real QuantileDistribution, so icdf has
    TabICL's semantics: the trailing axis is the quantile *levels* (a (B,) input is B shared levels)."""

    def __init__(self, q: int = 31) -> None:
        super().__init__(q)
        from tabicl._model.quantile_dist import QuantileToDistribution

        self.to_dist = QuantileToDistribution(num_quantiles=q)

    def forward(self, X: torch.Tensor, y: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        loc = super().forward(X, y)[..., :1]  # (B, n, 1)
        return loc + torch.linspace(-2.0, 2.0, self.q)  # sorted quantile bank per row

    def quantile_dist(self, logits_flat: torch.Tensor) -> Any:  # noqa: ANN401 -- tabicl's QuantileDistribution
        return self.to_dist(logits_flat)


def test_sample_conditioning_runs_batched_with_tabicl_quantile_semantics() -> None:
    """era5.pit_batch=8 runs the chain on several episodes at once; icdf must get one level per row."""
    x_tr, y_tr, x_te, y_te = _episodes(B=4, seed=5)
    out = autoregressive_log_pdf(
        QuantileFakeTabICL(), x_tr, y_tr, x_te, y_te, order="natural", conditioning="sample", seed=3
    )
    assert out["appended"].shape == y_te.shape
    assert torch.isfinite(out["log_pdf"]).all()


def _context_dependent_pit(calls: list[list[int]]) -> Any:  # noqa: ANN401 -- backend_pit's signature
    """A fake backend_pit whose predictive depends on every context row (x and y), like TabPFN's."""
    import numpy as np

    def pit(name: str, reg: Any, xc: list, yc: list, xq: list, yq: list) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append([len(y) for y in yc])
        mu = [float(np.mean(y) + 0.3 * np.mean(x) * float(np.mean(q))) for x, y, q in zip(xc, yc, xq)]
        sd = [float(np.std(y) + 0.5) for y in yc]
        dist = torch.distributions.Normal(torch.tensor(mu)[:, None].double(), torch.tensor(sd)[:, None].double())
        y = torch.tensor(np.stack(yq), dtype=torch.float64)
        return dist.cdf(y), dist.log_prob(y)

    return pit


def _stepwise_reference(ep: tuple, visit: torch.Tensor, max_context: int | None, pit: Any) -> torch.Tensor:  # noqa: ANN401
    """The chain one step at a time with one episode per call: the definition the batched pass must reproduce."""
    x_tr, y_tr, x_te, y_te = (t.double() for t in ep)
    mean, std = y_tr.mean(), y_tr.std()
    ys_tr, ys_te = (y_tr - mean) / std, (y_te - mean) / std
    P, N = x_tr.shape[0], x_te.shape[0]
    out = torch.empty(N, dtype=torch.float64)
    for i in range(N):
        lo = 0 if max_context is None else max(0, P + i - max_context)
        seen = visit[lo:i]
        xc = torch.cat([x_tr, x_te[seen]]).float().numpy()
        yc = torch.cat([ys_tr, ys_te[seen]]).float().numpy()
        j = int(visit[i])
        _, lp = pit("x", None, [xc], [yc], [x_te[j : j + 1].float().numpy()], [ys_te[j : j + 1].float().numpy()])
        out[j] = lp[0, 0] - std.log()
    return out


@pytest.mark.parametrize("max_context", [None, 7])
@pytest.mark.parametrize("max_cells", [1, 10**6])
def test_batched_backend_chain_equals_the_stepwise_chain(
    monkeypatch: pytest.MonkeyPatch, max_context: int | None, max_cells: int
) -> None:
    """Episodes of different P, N and d_x; members batched by context size give the stepwise values."""
    import copula_inter.marginal.finetune_adapters as fa
    from eval.baselines.autoregressive import backend_teacher_forced_log_pdf

    calls: list[list[int]] = []
    monkeypatch.setattr(fa, "backend_pit", _context_dependent_pit(calls))
    shapes = [(4, 5, 2), (6, 3, 2), (5, 6, 3), (4, 5, 2)]
    eps: list[tuple[Any, Any, Any, Any]] = []
    for k, (P, N, d) in enumerate(shapes):
        x_tr, y_tr, x_te, y_te = _episodes(B=1, P=P, N=N, d_x=d, seed=10 + k)
        eps.append((x_tr[0], y_tr[0], x_te[0], y_te[0]))
    idxs = [3, 8, 11, 40]
    outs = backend_teacher_forced_log_pdf(
        "tabpfn35_fast",
        None,
        eps,
        order="random",
        max_context=max_context,
        seed=2,
        episode_indices=idxs,
        max_cells=max_cells,
    )
    ref_calls: list[list[int]] = []
    ref_pit = _context_dependent_pit(ref_calls)
    for ep, idx, o in zip(eps, idxs, outs):
        assert torch.equal(o["order"], _orderings(1, ep[3].shape[0], "random", 2, [idx])[0])
        want = _stepwise_reference(ep, o["order"], max_context, ref_pit)
        assert torch.allclose(o["log_pdf"], want, rtol=0, atol=1e-6)
    # Every call batches members of one context size; with room, one call per (size, d_x).
    assert all(len(set(c)) == 1 for c in calls)
    n_steps = sum(s[1] for s in shapes)
    assert sum(len(c) for c in calls) == n_steps
    if max_cells == 10**6:
        assert len(calls) < n_steps


def test_backend_chain_tensor_api_uses_the_batched_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """backend_autoregressive_log_pdf (teacher forcing) returns the batched pass's values and the true appended y."""
    import copula_inter.marginal.finetune_adapters as fa
    from eval.baselines.autoregressive import backend_autoregressive_log_pdf

    monkeypatch.setattr(fa, "backend_pit", _context_dependent_pit([]))
    x_tr, y_tr, x_te, y_te = _episodes(B=3, P=5, N=4, seed=21)
    out = backend_autoregressive_log_pdf("tabpfn35_fast", None, x_tr, y_tr, x_te, y_te, seed=4, max_context=6)
    ref_pit = _context_dependent_pit([])
    for b in range(3):
        want = _stepwise_reference((x_tr[b], y_tr[b], x_te[b], y_te[b]), out["order"][b], 6, ref_pit)
        assert torch.allclose(out["log_pdf"][b], want, rtol=0, atol=1e-6)
    assert torch.allclose(out["appended"], y_te.double().gather(1, out["order"]))


@pytest.mark.parametrize("backend", ["tabpfn35_fast", "kumo_small"])
def test_eval_spec_accepts_the_chain_for_generic_backends(backend: str) -> None:
    from eval.runners.eval_args import EvalSpec, validate_eval_spec

    spec = EvalSpec()
    spec.marginal.z_train_source = backend
    spec.autoregressive.enabled = True
    validate_eval_spec(spec)
    spec.marginal.z_train_source = "oracle"
    with pytest.raises(ValueError, match="needs a learned marginal"):
        validate_eval_spec(spec)
