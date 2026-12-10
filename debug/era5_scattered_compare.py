"""Compare ICL vs the best baselines on lattice vs scattered ERA5 episodes (first 400 episodes each), total Y-space NLL."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

R = "eval/results/"
SRC = {"lattice": R + "era5/era5_g24_nano-finetune-marginal-630k_500ep_partial.json"}
for m in ("random", "block", "halfspace", "axis"):
    SRC[m] = R + f"era5_scattered/{m}_results.json"
COLS = [
    "icl",
    "independence_marginal",
    "gp_mle_matern32",
    "gp_mle_ard_matern32",
    "gp_evidence_mix",
    "gp_laplace_mix",
    "np_gnp-era5ft",
    "np_gcnp-era5ft",
]


def load(path: str) -> list[dict[str, Any]]:
    eps = json.load(open(path))["episodes"]
    return [eps[i] for i in sorted(eps, key=int)[:400]]


def total(eps: list[dict[str, Any]], key: str, field: str = "total") -> np.ndarray:
    out = []
    for ep in eps:
        v = ep["total_nlls"].get(key)
        out.append(float(v[field]) if isinstance(v, dict) and v.get(field) is not None else math.nan)
    return np.array(out)


def paired(a: np.ndarray, b: np.ndarray) -> str:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 2:
        return "n/a"
    d = (a - b)[ok]
    return f"{d.mean():+.3f}+-{d.std(ddof=1) / math.sqrt(ok.sum()):.3f} win={100 * (d < 0).mean():.0f}% n={ok.sum()}"


def main() -> None:
    D = {k: load(p) for k, p in SRC.items()}
    print("== total Y-space NLL, mean over finite episodes (nats/point, lower is better)")
    print(f"{'set':10s}" + "".join(f"{c[:14]:>15s}" for c in COLS))
    for k, eps in D.items():
        cells = [np.nanmean(total(eps, c)) if np.isfinite(total(eps, c)).any() else math.nan for c in COLS]
        print(f"{k:10s}" + "".join(f"{v:15.3f}" for v in cells))
    print("\n== ICL copula term (total - independence total), mean: how many nats the copula saves")
    for k, eps in D.items():
        g = total(eps, "icl") - total(eps, "independence_marginal")
        print(f"{k:10s} {np.nanmean(g):+.3f} +- {np.nanstd(g, ddof=1) / math.sqrt(np.isfinite(g).sum()):.3f}")
    print("\n== paired ICL - baseline on total NLL (negative = ICL better): mean +- SE, ICL win rate")
    for k, eps in D.items():
        a = total(eps, "icl")
        print(k)
        for b in COLS[1:]:
            print(f"   vs {b:24s} {paired(a, total(eps, b))}")
    print("\n== best single baseline per set (mean total NLL, finite episodes >=390)")
    for k, eps in D.items():
        best = sorted((np.nanmean(total(eps, c)), c) for c in COLS[2:] if np.isfinite(total(eps, c)).sum() >= 390)[0]
        print(
            f"{k:10s} {best[1]:22s} {best[0]:.3f}   ICL {np.nanmean(total(eps, 'icl')):.3f}   indep {np.nanmean(total(eps, 'independence_marginal')):.3f}"
        )


if __name__ == "__main__":
    main()
