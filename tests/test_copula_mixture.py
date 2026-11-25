"""Episode-level likelihood, attention-gate invariance and trajectory sampling."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.special import ndtri
from torch import Tensor, nn

from copula_inter.copula import model as mdl
from copula_inter.copula.correlation import GaussianCopulaMixture, mixture_latent, mixture_normal_scores
from copula_inter.copula.loss import copula_log_density, y_space_nll
from inference.copula_inference import sample_trajectories


class _RowBackbone(nn.Module):
    def forward(self, x: Tensor, z: Tensor) -> Tensor:
        return x[:, z.shape[1] :]


def _model(monkeypatch: pytest.MonkeyPatch, k: int, weights: str) -> mdl.CopulaTabICL:
    monkeypatch.setattr(mdl.copula_backbones, "strip_decoder", lambda _: 4)
    return mdl.CopulaTabICL(_RowBackbone(), 2, num_components=k, mixture_weights=weights)


def _batch() -> dict[str, Tensor]:
    gen = torch.Generator().manual_seed(7)
    return {
        "x_train": torch.randn(2, 7, 4, generator=gen),
        "z_train": torch.randn(2, 7, generator=gen),
        "train_mask": torch.tensor([[1, 1, 0, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool),
        "x_test": torch.randn(2, 5, 4, generator=gen),
        "z_test": torch.randn(2, 5, generator=gen),
        "log_pdf_test": torch.randn(2, 5, generator=gen),
        "test_mask": torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool),
    }


def test_legacy_single_component(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mdl.copula_backbones, "strip_decoder", lambda _: 4)
    legacy = mdl.CopulaTabICL(_RowBackbone(), 2)
    model = _model(monkeypatch, 1, "context")
    assert set(legacy.state_dict()) == {"copula_head.weight", "copula_head.bias"}
    model.load_state_dict(legacy.state_dict(), strict=True)
    batch = _batch()
    out = model(batch)
    assert set(out) == {"W", "s"}
    projected = legacy.copula_head(batch["x_test"])
    torch.testing.assert_close(out["W"], projected[..., :2])
    torch.testing.assert_close(out["s"], projected[..., 2])
    factor = mdl.low_rank_correlation_factor(out["W"], out["s"])
    args = (batch["z_test"], batch["log_pdf_test"], batch["test_mask"])
    torch.testing.assert_close(y_space_nll(mdl.build_copula(out), *args), y_space_nll(factor, *args))


def test_mixture_nll_matches_dense_padded_reference() -> None:
    gen = torch.Generator().manual_seed(20)
    w = torch.randn(3, 2, 5, 2, generator=gen, dtype=torch.float64)
    s = torch.randn(3, 2, 5, generator=gen, dtype=torch.float64)
    logits = torch.randn(3, 2, generator=gen, dtype=torch.float64)
    z = torch.randn(3, 5, generator=gen, dtype=torch.float64)
    logf = torch.randn(3, 5, generator=gen, dtype=torch.float64)
    mask = torch.tensor([[1, 1, 0, 1, 0], [1, 0, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    prediction = mdl.build_copula({"W": w, "s": s, "mixture_logits": logits})
    padded = GaussianCopulaMixture(
        prediction.U.masked_fill(~mask[:, None, :, None], float("nan")),
        prediction.D.masked_fill(~mask[:, None, :], float("nan")),
        logits,
    )
    got = y_space_nll(padded, z.masked_fill(~mask, float("nan")), logf.masked_fill(~mask, float("nan")), mask)
    expected_copula = []
    expected_marginal = []
    for b in range(2):
        selected = mask[b]
        zb = z[b, selected]
        cov = mdl.low_rank_correlation(w[b, :, selected, :], s[b, :, selected])
        mvn = torch.distributions.MultivariateNormal(torch.zeros_like(zb), covariance_matrix=cov)
        standard_logp = torch.distributions.Normal(0.0, 1.0).log_prob(zb).sum()
        logc = (logits[b].log_softmax(-1) + mvn.log_prob(zb) - standard_logp).logsumexp(0)
        expected_copula.append(-logc / zb.numel())
        expected_marginal.append(-logf[b, selected].mean())
    torch.testing.assert_close(got["copula"], torch.stack(expected_copula).mean())
    torch.testing.assert_close(got["marginal"], torch.stack(expected_marginal).mean())
    torch.testing.assert_close(got["total"], got["copula"] + got["marginal"])


def test_context_attention_is_invariant_and_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(monkeypatch, 3, "context").eval()
    batch = _batch()
    with torch.no_grad():
        expected = mdl.build_copula(model(batch))
        order = torch.tensor([4, 0, 3, 6, 5, 2, 1])
        permuted = {**batch, **{key: batch[key][:, order] for key in ("x_train", "z_train", "train_mask")}}
        mask = permuted["train_mask"]
        permuted["x_train"] = (permuted["x_train"] * 3 + 2).masked_fill(~mask.unsqueeze(-1), float("nan"))
        permuted["z_train"] = permuted["z_train"].masked_fill(~mask, float("nan"))
        torch.testing.assert_close(model.context_logits(permuted), expected.logits)
        subset = model({**batch, "x_test": batch["x_test"][:, :2]})
        torch.testing.assert_close(subset["mixture_logits"], expected.logits)
        seen = []
        hook = model.context_gate.register_forward_hook(lambda *_: seen.append(True))
        try:
            chunked = mdl.predict_copula_chunks(model, batch, 2)
        finally:
            hook.remove()
        assert len(seen) == 1
        torch.testing.assert_close(chunked.logits, expected.logits)
        torch.testing.assert_close(chunked.U, expected.U)
        torch.testing.assert_close(chunked.D, expected.D)
        torch.testing.assert_close(
            copula_log_density(chunked, batch["z_test"], batch["test_mask"]),
            copula_log_density(expected, batch["z_test"], batch["test_mask"]),
        )


@pytest.mark.parametrize("weights", ["global", "context"])
def test_gradients_reach_gate_and_each_component(monkeypatch: pytest.MonkeyPatch, weights: str) -> None:
    torch.manual_seed(14)
    model = _model(monkeypatch, 3, weights)
    batch = _batch()
    out = model(batch)
    mix = mdl.build_copula(out)
    torch.testing.assert_close(mix.weights, torch.full_like(mix.weights, 1 / 3), atol=0.01, rtol=0)
    y_space_nll(mix, batch["z_test"], batch["log_pdf_test"], batch["test_mask"])["total"].backward()
    grad = model.copula_head.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert (grad.reshape(3, -1).norm(dim=1) > 0).all()
    gate = model.context_gate.seeds if weights == "context" else model.global_logits
    assert gate.grad is not None and torch.isfinite(gate.grad).all() and gate.grad.norm() > 0


def test_trajectory_sampling_keeps_one_component() -> None:
    rho = 0.8
    u = rho**0.5 * torch.tensor([[[[1.0], [1.0]], [[1.0], [-1.0]]]])
    mix = GaussianCopulaMixture(u, torch.full((1, 2, 2), 1 - rho), torch.zeros(1, 2))
    torch.testing.assert_close(mix.correlation_summary()[0], torch.eye(2))
    probs = np.linspace(0.00001, 0.99999, 4096)
    paths, _ = sample_trajectories(np.tile(ndtri(probs), (2, 1)), probs, mix, 20_000, rng=np.random.default_rng(4))
    assert abs(np.corrcoef(paths.T)[0, 1]) < 0.03
    assert np.mean(np.prod(paths**2, axis=1)) == pytest.approx(1 + 2 * rho**2, abs=0.18)


def _mean_mixture(seed: int, b: int = 2, k: int = 3, n: int = 5, scale: float = 1.5) -> GaussianCopulaMixture:
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(b, k, n, 2, generator=gen, dtype=torch.float64)
    s = torch.randn(b, k, n, generator=gen, dtype=torch.float64)
    logits = torch.randn(b, k, generator=gen, dtype=torch.float64)
    means = scale * torch.randn(b, k, n, generator=gen, dtype=torch.float64)
    return mdl.build_copula({"W": w, "s": s, "mixture_logits": logits, "mixture_means": means})


def test_mixture_latent_inverts_marginal_cdf_into_the_tails() -> None:
    mix = _mean_mixture(1)
    assert mix.M is not None
    z = torch.tensor([[-30.0, -8.0, 0.0, 3.0, 9.0], [-1.0, 1e-9, 0.5, 20.0, -0.2]], dtype=torch.float64)
    t = mixture_latent(z, mix.M, mix.logits)
    torch.testing.assert_close(mixture_normal_scores(t, mix.M, mix.logits), z, atol=1e-8, rtol=1e-9)
    # Away from the tails, compare F_i(t_i) with Phi(z_i) directly.
    cdf = (mix.weights[..., None] * torch.special.ndtr(t[:, None] - mix.M)).sum(1)
    inner = z.abs() < 5
    torch.testing.assert_close(cdf[inner], torch.special.ndtr(z)[inner], atol=1e-12, rtol=0)


def test_mixture_mean_density_matches_dense_reference() -> None:
    mix = _mean_mixture(2)
    assert mix.M is not None
    gen = torch.Generator().manual_seed(3)
    z = torch.randn(2, 5, generator=gen, dtype=torch.float64)
    mask = torch.tensor([[1, 1, 0, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.bool)
    got = copula_log_density(mix, z.masked_fill(~mask, float("nan")), mask)
    for b in range(2):
        keep = mask[b]
        sub = mix.select(episodes=slice(b, b + 1), queries=keep)
        assert sub.M is not None
        t = mixture_latent(z[b : b + 1, keep], sub.M, sub.logits)[0]
        log_w = sub.logits[0].log_softmax(-1)
        joint = torch.stack(
            [
                torch.distributions.MultivariateNormal(sub.M[0, j], sub.component(j).dense()[0]).log_prob(t)
                for j in range(3)
            ]
        )
        normal = torch.distributions.Normal(sub.M[0], 1.0)
        marginal = (log_w[:, None] + normal.log_prob(t)).logsumexp(0).sum()
        torch.testing.assert_close(got[b], (log_w + joint).logsumexp(0) - marginal)


def test_zero_means_reduce_to_zero_mean_mixture() -> None:
    mix = _mean_mixture(4, scale=0.0)
    plain = GaussianCopulaMixture(mix.U, mix.D, mix.logits)
    z = torch.randn(2, 5, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    mask = torch.ones_like(z, dtype=torch.bool)
    torch.testing.assert_close(copula_log_density(mix, z, mask), copula_log_density(plain, z, mask))


def test_mixture_mean_implicit_gradient() -> None:
    base = _mean_mixture(6, b=1, k=2, n=3)
    assert base.M is not None
    z = torch.tensor([[-1.3, 0.2, 2.1]], dtype=torch.float64)
    mask = torch.ones_like(z, dtype=torch.bool)

    def f(means: Tensor, logits: Tensor) -> Tensor:
        return copula_log_density(GaussianCopulaMixture(base.U, base.D, logits, means), z, mask)

    inputs = (base.M.clone().requires_grad_(), base.logits.clone().requires_grad_())
    assert torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-6)


def test_mean_mixture_samples_have_standard_normal_scores() -> None:
    mix = _mean_mixture(7, b=1, k=2, n=3, scale=3.0)
    draws = mix.sample(40_000, torch.Generator().manual_seed(8))[:, 0]
    assert draws.mean(0).abs().max() < 0.03
    assert (draws.std(0) - 1).abs().max() < 0.03
    # Bimodal latent means produce a non-Gaussian dependence, but uniform PIT margins.
    u = torch.special.ndtr(draws)
    assert ((u < 0.1).double().mean(0) - 0.1).abs().max() < 0.01


def test_model_emits_means_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mdl.copula_backbones, "strip_decoder", lambda _: 4)
    model = mdl.CopulaTabICL(_RowBackbone(), 2, num_components=3, mixture_weights="global", mixture_means=True)
    batch = _batch()
    out = model(batch)
    assert out["mixture_means"].shape == (2, 3, 5)
    mix = mdl.build_copula(out)
    assert mix.M is not None
    torch.testing.assert_close((mix.weights[..., None] * mix.M).sum(1), torch.zeros(2, 5), atol=1e-6, rtol=0)
    chunked = mdl.predict_copula_chunks(model, batch, 2)
    assert chunked.M is not None
    torch.testing.assert_close(chunked.M, mix.M)
    y_space_nll(mix, batch["z_test"], batch["log_pdf_test"], batch["test_mask"])["total"].backward()
    grad = model.copula_head.weight.grad
    assert grad is not None and grad.reshape(3, 4, -1)[:, -1].norm() > 0
    with pytest.raises(ValueError, match="mixture_means"):
        mdl.CopulaTabICL(_RowBackbone(), 2, num_components=1, mixture_means=True)
