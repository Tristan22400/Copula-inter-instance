"""Probe sdm's Kumo prior: output format, speed, NaN / categorical share."""

import sys
import time

import torch
from sdm import Task

from copula_inter.data.kumo_prior import make_prior

prior = make_prior(
    Task.regression,
    structured_missingness_prob=0.0,
    mcar_missingness_prob=0.0,
    near_empty_missingness_prob=0.0,
    latent_driver_missingness_prob=0.0,
)
n_ok = n = 0
t0 = time.time()
for i in range(int(sys.argv[1])):
    n += 1
    out = prior.sample(1024, schema=prior.schema_sampler.sample(num_columns=int(sys.argv[2])))
    if out is None:
        continue
    X, y = out
    n_ok += 1
    if i < 2:
        print(type(X), X.shape, y.shape, X.column_names if hasattr(X, "column_names") else "")
        print("stypes", {k: v for k, v in list(X.stypes.items())[:6]})
        print(
            "num",
            X.numerical.shape,
            X.numerical.dtype,
            "cat",
            X.categorical.code.shape,
            "y",
            y.numerical.shape,
            y.numerical.dtype,
        )
        print("nan", torch.isnan(X.numerical).float().mean().item(), torch.isnan(y.numerical).float().mean().item())
print(f"{n_ok}/{n} ok, {(time.time() - t0) / n:.2f}s per draw")
