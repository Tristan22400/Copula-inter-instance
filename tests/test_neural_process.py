"""Neural-process baselines: spline flow, likelihoods, padding, checkpoint round trip."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from copula_inter.neural_process.checkpoint import load_np, save_np_checkpoint
from copula_inter.neural_process.flows import rq_spline, spline_param_count
from copula_inter.neural_process.model import NP_HEADS, NPConfig, TransformerNP, _lowrank_gauss_logpdf, np_log_prob
from copula_inter.train_np import np_batch_loss, shuffle_targets


def _model(head: str, seed: int = 0) -> TransformerNP:
    torch.manual_seed(seed)
    return TransformerNP(NPConfig(head=head, d_max=8, dim=32, depth=2, n_heads=4, rank=4, n_bins=6)).double().eval()


def _episode(B: int = 2, P: int = 7, N: int = 5, d: int = 3, seed: int = 1) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "x_train": torch.randn(B, P, d, generator=g, dtype=torch.float64),
        "y_train": 3.0 + 2.0 * torch.randn(B, P, generator=g, dtype=torch.float64),
        "train_mask": torch.ones(B, P, dtype=torch.bool),
        "x_test": torch.randn(B, N, d, generator=g, dtype=torch.float64),
        "y_test": 3.0 + 2.0 * torch.randn(B, N, generator=g, dtype=torch.float64),
        "test_mask": torch.ones(B, N, dtype=torch.bool),
    }


def _lp(model: TransformerNP, ep: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return np_log_prob(
        model, ep["x_train"], ep["y_train"], ep["train_mask"], ep["x_test"], ep["y_test"], ep["test_mask"]
    )


def test_spline_inverse_and_logdet() -> None:
    torch.manual_seed(0)
    K = 7
    params = torch.randn(200, spline_param_count(K), dtype=torch.float64)
    x = 6.0 * torch.randn(200, dtype=torch.float64)  # some inputs fall in the identity tails
    y, ld = rq_spline(x, params, bound=3.0)
    x_back, ld_inv = rq_spline(y, params, bound=3.0, inverse=True)
    torch.testing.assert_close(x_back, x, atol=1e-8, rtol=0)
    torch.testing.assert_close(ld_inv, -ld, atol=1e-8, rtol=0)
    xr = x.clone().requires_grad_(True)
    yr, _ = rq_spline(xr, params, bound=3.0)
    (grad,) = torch.autograd.grad(yr.sum(), xr)
    torch.testing.assert_close(torch.log(grad), ld, atol=1e-8, rtol=0)


def test_lowrank_logpdf_matches_dense() -> None:
    torch.manual_seed(0)
    B, N, r = 3, 6, 2
    d = torch.rand(B, N, dtype=torch.float64) + 0.1
    L = torch.randn(B, N, r, dtype=torch.float64)
    res = torch.randn(B, N, dtype=torch.float64)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[1, 4:] = False
    got = _lowrank_gauss_logpdf(res, d, L, mask)
    for b in range(B):
        k = int(mask[b].sum())
        S = torch.diag(d[b, :k]) + L[b, :k] @ L[b, :k].T
        ref = torch.distributions.MultivariateNormal(torch.zeros(k, dtype=torch.float64), S).log_prob(res[b, :k])
        torch.testing.assert_close(got[b], ref)


@pytest.mark.parametrize("head", NP_HEADS)
def test_split_and_padding(head: str) -> None:
    model = _model(head)
    ep = _episode()
    lp = _lp(model, ep)
    torch.testing.assert_close(lp["marginal"] + lp["copula"], lp["total"])
    # Padding rows of context and queries do not change any episode's scores.
    pad = {k: v.clone() for k, v in ep.items()}
    for kx, ky, km in (("x_train", "y_train", "train_mask"), ("x_test", "y_test", "test_mask")):
        pad[kx] = torch.cat([pad[kx], 9.0 * torch.ones_like(pad[kx][:, :2])], 1)
        pad[ky] = torch.cat([pad[ky], 9.0 * torch.ones_like(pad[ky][:, :2])], 1)
        pad[km] = torch.cat([pad[km], torch.zeros_like(pad[km][:, :2])], 1)
    lp_pad = _lp(model, pad)
    for key in ("total", "marginal", "copula"):
        torch.testing.assert_close(lp_pad[key], lp[key])


@pytest.mark.parametrize("head", NP_HEADS)
def test_marginal_density_integrates_to_one(head: str) -> None:
    """One query: the predictive density of y integrates to 1 over a fine grid."""
    model = _model(head)
    ep = _episode(B=1, N=1)
    grid = torch.linspace(-40.0, 46.0, 20001, dtype=torch.float64)
    G = grid.numel()
    rep = {k: v.expand(G, *v.shape[1:]).clone() for k, v in ep.items()}
    rep["y_test"] = grid.unsqueeze(-1)
    lp = _lp(model, rep)["total"]
    mass = torch.trapezoid(lp.exp(), grid)
    assert abs(float(mass) - 1.0) < 1e-3


@pytest.mark.parametrize("head", ["lowrank", "gcnp"])
def test_correlation_has_unit_diagonal(head: str) -> None:
    model = _model(head)
    R = _lp(model, _episode())["R"]
    torch.testing.assert_close(torch.diagonal(R, dim1=-2, dim2=-1), torch.ones(R.shape[:2], dtype=R.dtype))


def test_ar_first_query_is_its_marginal() -> None:
    model = _model("ar_spline")
    ep = _episode(N=4)
    lp_full = _lp(model, ep)
    one = {**ep, "x_test": ep["x_test"][:, :1], "y_test": ep["y_test"][:, :1], "test_mask": ep["test_mask"][:, :1]}
    lp_one = _lp(model, one)
    torch.testing.assert_close(lp_one["total"], lp_one["marginal"])
    # The chain over 4 queries differs from the product of marginals.
    assert not torch.allclose(lp_full["total"], lp_full["marginal"])


def test_shuffle_keeps_padding_last() -> None:
    ep = _episode(B=3, N=6)
    ep["test_mask"][0, 4:] = False
    out = shuffle_targets(ep, torch.Generator().manual_seed(0))
    assert out["test_mask"][0].tolist() == [True] * 4 + [False] * 2
    assert sorted(out["y_test"][0, :4].tolist()) == sorted(ep["y_test"][0, :4].tolist())


@pytest.mark.parametrize("head", NP_HEADS)
def test_training_steps_reduce_loss(head: str) -> None:
    torch.manual_seed(0)
    model = TransformerNP(NPConfig(head=head, d_max=4, dim=32, depth=2, n_heads=4, rank=4, n_bins=6))
    ep = {k: (v.float() if v.is_floating_point() else v) for k, v in _episode(B=4, P=10, N=8, d=2).items()}
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = float(np_batch_loss(model, ep, amp=False)[0])
    for _ in range(60):
        loss, _ = np_batch_loss(model, ep, amp=False)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < first - 0.1
    assert math.isfinite(float(loss))


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    model = _model("gcnp").float()
    path = str(tmp_path / "np.pt")
    save_np_checkpoint(path, model, step=3)
    back = load_np(path)
    ep = {k: (v.float() if v.is_floating_point() else v) for k, v in _episode().items()}
    torch.testing.assert_close(_lp(back, ep)["total"], _lp(model.eval(), ep)["total"])


@pytest.mark.parametrize("head", NP_HEADS)
def test_log_prob_under_bf16_autocast(head: str) -> None:
    """The likelihood heads run in float32 under autocast (the low-rank Cholesky solve rejects bf16)."""
    model = _model(head).float()
    ep = {k: (v.float() if v.is_floating_point() else v) for k, v in _episode().items()}
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        lp = _lp(model, ep)
    assert lp["total"].dtype == torch.float32
    assert bool(torch.isfinite(lp["total"]).all())


def test_lowrank_logpdf_stable_for_tiny_noise() -> None:
    """A noise floor of 1e-6 with a large factor: finite in float32 inputs, and equal to the dense value."""
    torch.manual_seed(0)
    B, N, r = 2, 50, 8
    d = torch.full((B, N), 1e-6)
    L = 30.0 * torch.randn(B, N, r)
    res = (L @ torch.randn(B, r, 1)).squeeze(-1) + 1e-3 * torch.randn(B, N)
    mask = torch.ones(B, N, dtype=torch.bool)
    got = _lowrank_gauss_logpdf(res, d, L, mask)
    assert got.dtype == torch.float32 and bool(torch.isfinite(got).all())
    S = torch.diag_embed(d.double()) + L.double() @ L.double().transpose(1, 2)
    ref = torch.distributions.MultivariateNormal(torch.zeros(N, dtype=torch.float64), S).log_prob(res.double())
    torch.testing.assert_close(got.double(), ref, rtol=1e-4, atol=1e-2)


def _mix_model(means: bool, seed: int = 0) -> TransformerNP:
    torch.manual_seed(seed)
    cfg = NPConfig(head="gcnp_mix", d_max=8, dim=32, depth=2, n_heads=4, rank=4, n_bins=6, mixture_means=means)
    model = TransformerNP(cfg).double().eval()
    if means:  # spread the component means so the test exercises the mixture-CDF inversion
        last = model.head[-1]
        assert isinstance(last, torch.nn.Linear)
        with torch.no_grad():
            last.bias.add_(torch.randn_like(last.bias))
    return model


def test_mixture_copula_matches_dense() -> None:
    """Zero-mean gcnp_mix copula: log sum_k pi_k N(u; 0, R_k) - sum_i log phi(u_i), from dense R_k."""
    model = _mix_model(means=False)
    ep = _episode(B=2, N=5)
    lp = _lp(model, ep)
    out, h_c = model.encode_full(
        ep["x_train"],
        (ep["y_train"] - ep["y_train"].mean(1, keepdim=True)) / ep["y_train"].std(1, keepdim=True),
        ep["train_mask"],
        ep["x_test"],
    )
    cfg = model.cfg
    K, r = cfg.num_components, cfg.rank
    comp = out[..., 2 + spline_param_count(cfg.n_bins) :].reshape(2, 5, K, 1 + r)
    d = (torch.nn.functional.softplus(comp[..., 0]) + cfg.min_scale).square()
    L = comp[..., 1:] / math.sqrt(r)
    log_pi = model.mixture_logits(h_c, ep["train_mask"]).log_softmax(-1)
    torch.testing.assert_close(log_pi.exp(), lp["mixture_weights"])
    u = lp["z"]
    for b in range(2):
        comps = []
        for k in range(K):
            S = torch.diag(d[b, :, k]) + L[b, :, k] @ L[b, :, k].T
            sd = S.diagonal().rsqrt()
            R = S * sd[:, None] * sd[None, :]
            comps.append(
                log_pi[b, k] + torch.distributions.MultivariateNormal(torch.zeros(5, dtype=R.dtype), R).log_prob(u[b])
            )
        ref = torch.logsumexp(torch.stack(comps), 0) - torch.distributions.Normal(0.0, 1.0).log_prob(u[b]).sum()
        torch.testing.assert_close(lp["copula"][b], ref)


def test_mixture_with_means_split_padding_and_normalization() -> None:
    model = _mix_model(means=True)
    ep = _episode()
    lp = _lp(model, ep)
    torch.testing.assert_close(lp["marginal"] + lp["copula"], lp["total"])
    assert bool(torch.isfinite(lp["total"]).all())
    pad = {k: v.clone() for k, v in ep.items()}
    for kx, ky, km in (("x_train", "y_train", "train_mask"), ("x_test", "y_test", "test_mask")):
        pad[kx] = torch.cat([pad[kx], 9.0 * torch.ones_like(pad[kx][:, :2])], 1)
        pad[ky] = torch.cat([pad[ky], 9.0 * torch.ones_like(pad[ky][:, :2])], 1)
        pad[km] = torch.cat([pad[km], torch.zeros_like(pad[km][:, :2])], 1)
    lp_pad = _lp(model, pad)
    for key in ("total", "marginal", "copula"):
        torch.testing.assert_close(lp_pad[key], lp[key])
    # The copula of a single query is uniform, with or without component means.
    one = {**ep, "x_test": ep["x_test"][:, :1], "y_test": ep["y_test"][:, :1], "test_mask": ep["test_mask"][:, :1]}
    torch.testing.assert_close(_lp(model, one)["copula"], torch.zeros(2, dtype=torch.float64), atol=1e-8, rtol=0)


def test_mixture_needs_two_components() -> None:
    with pytest.raises(ValueError, match="num_components"):
        NPConfig(head="gcnp_mix", num_components=1)
