"""Model vs oracle variogram of the query correlation on synthetic 2-D spatial episodes.

gamma(d) = 1 - R_ij binned by query-pair distance d (half the expected squared difference of
unit-variance samples). The oracle R is the exact noisy-GP posterior correlation given the
context; the model R is the checkpoint's forward pass on the exact GP LOO z_train.
Needs no U/D decomposition (not identifiable when rank >= N).

Usage: python -m debug.variogram_check ckpt=<path> [n_seeds=6] [out=<json>]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch

from copula_inter.config_path import compose_config, config_dir
from copula_inter.copula.model import build_copula
from eval.spatial.diagnostics import _exact_gp_loo_z_train, sample_simple_kernel_covariance
from inference.copula_inference import load_copula_model

GRID = 20
KERNELS = ("rbf", "matern32", "rational_quadratic")
NOISE_FRACS = (0.01, 0.1)
N_CONTEXT = (30, 150)
EDGES = np.array([0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 3.0])  # distance in units of the grid extent


def _corr(S: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.clip(np.diag(S), 1e-12, None))
    return S / s[:, None] / s[None, :]


def _binned(R: np.ndarray, dist: np.ndarray) -> list[float]:
    iu = np.triu_indices(len(R), 1)
    d, g = dist[iu], 1.0 - R[iu]
    return [
        float(g[(d >= lo) & (d < hi)].mean()) if ((d >= lo) & (d < hi)).any() else float("nan")
        for lo, hi in zip(EDGES[:-1], EDGES[1:])
    ]


def main(argv: list[str]) -> None:
    kv = dict(a.split("=", 1) for a in argv)
    ckpt, n_seeds = kv["ckpt"], int(kv.get("n_seeds", 6))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_copula_model(ckpt, device=device)
    cfg = compose_config(config_dir(__file__), "config")
    axis = np.linspace(-1000.0, 1000.0, GRID)
    xg, yg = np.meshgrid(axis, axis)
    coords = np.column_stack([xg.ravel(), yg.ravel()])
    D = len(coords)
    xn = (coords - coords.mean(0)) / coords.std(0)  # model features (joint z-score of the full grid)
    dist = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1)) / 2000.0
    results = []
    for kernel in KERNELS:
        for nf in NOISE_FRACS:
            for P in N_CONTEXT:
                acc: dict[str, list[list[float]]] = {"model": [], "oracle": []}
                for seed in range(n_seeds):
                    K, _ = sample_simple_kernel_covariance(cfg, coords, kernel, seed)
                    K = K / np.mean(np.diag(K))
                    noise = nf
                    Ky = K + noise * np.eye(D)
                    rng = np.random.default_rng(seed)
                    y = np.linalg.cholesky(Ky + 1e-9 * np.eye(D)) @ rng.standard_normal(D)
                    ctx = rng.choice(D, P, replace=False)
                    qry = np.setdiff1d(np.arange(D), ctx)
                    Kff, Ksf = Ky[np.ix_(ctx, ctx)], K[np.ix_(qry, ctx)]
                    Spost = Ky[np.ix_(qry, qry)] - Ksf @ np.linalg.solve(Kff, Ksf.T)
                    R_or = _corr(0.5 * (Spost + Spost.T))
                    z = _exact_gp_loo_z_train(Kff, y[ctx])
                    batch = {
                        "x_train": torch.as_tensor(xn[ctx], dtype=torch.float32, device=device)[None],
                        "x_test": torch.as_tensor(xn[qry], dtype=torch.float32, device=device)[None],
                        "z_train": torch.as_tensor(z, dtype=torch.float32, device=device)[None],
                        "y_train": torch.as_tensor(y[ctx], dtype=torch.float32, device=device)[None],
                        "train_mask": torch.ones(1, P, dtype=torch.bool, device=device),
                    }
                    with torch.no_grad():
                        out = model(batch)
                        mix = build_copula(out, model.sigma_jitter)
                    R_m = mix.correlation_summary()[0].cpu().numpy()
                    dq = dist[np.ix_(qry, qry)]
                    acc["model"].append(_binned(R_m, dq))
                    acc["oracle"].append(_binned(R_or, dq))
                row = {"kernel": kernel, "noise_frac": nf, "P": P}
                row["gamma_model"] = np.nanmean(acc["model"], 0).round(3).tolist()
                row["gamma_oracle"] = np.nanmean(acc["oracle"], 0).round(3).tolist()
                results.append(row)
                print(json.dumps(row), flush=True)
    if "out" in kv:
        with open(kv["out"], "w") as fh:
            json.dump({"ckpt": ckpt, "edges": EDGES.tolist(), "rows": results}, fh)


if __name__ == "__main__":
    main(sys.argv[1:])
