"""Scratch: tail episodes of a row vs a reference row in an extra-baselines dump (extra-baselines task)."""

import json
import sys

import numpy as np

path, row, ref = sys.argv[1], sys.argv[2], sys.argv[3]
eps = json.load(open(path))["episodes"]
v = np.array([e["total_nlls"].get(row, {}).get("total", np.nan) for e in eps])
r = np.array([e["total_nlls"].get(ref, {}).get("total", np.nan) for e in eps])
d = v - r
ok = np.isfinite(d)
print(
    f"{row} - {ref}: median {np.median(d[ok]):+.3f}, mean {d[ok].mean():+.3f}, n={ok.sum()}, nan={(~np.isfinite(v)).sum()}"
)
for q in (0.5, 0.9, 0.99):
    print(f"  q{q}: {np.quantile(d[ok], q):+.3f}")
idx = np.argsort(-np.where(ok, d, -np.inf))[:6]
for i in idx:
    print(
        f"  ep {eps[i]['ep_i']}: {row}={v[i]:.2f} {ref}={r[i]:.2f} n_test={eps[i].get('n_test')} kernel={eps[i].get('kernel')}"
    )
