"""Summarize the extra-baselines eval dumps: total Y-space NLL per row and paired gaps to the GP rows.

Usage: python debug/xb_summary.py [protocol ...]   (default: every eval/results/extra-baselines/* dump)
Reads <main>/eval/results/extra-baselines/<protocol>/episodes.json (output.dump_episodes).
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

MAIN = os.environ.get("COPULA_MAIN", "/srv/storage/thoth1@storage4.grenoble.grid5000.fr/trmartin/copula-inter")
ROOT = os.path.join(MAIN, "eval/results/extra-baselines")
ROWS = [
    "icl",
    "independence_marginal",
    "gp_evidence",
    "gp_laplace",
    "gp_laplace_mix",
    "gp_withmean_matern32",
    "best_gp_total",
    "kriging_reml",
    "warped_gp",
    "tprocess",
    "gp_bayes_is",
]
REFS = ("gp_laplace", "gp_evidence")


def _rows(eps: list[dict]) -> list[str]:
    np_rows = sorted({k for e in eps for k in e["total_nlls"] if k.startswith("np_")})
    oracle = [
        k
        for k in ("oracle_posterior",)
        if any(math.isfinite(e["total_nlls"].get(k, {}).get("total", math.nan)) for e in eps)
    ]
    return ROWS + np_rows + oracle


def summarize(protocol: str) -> None:
    path = os.path.join(ROOT, protocol, "episodes.json")
    partial = os.path.join(ROOT, protocol, "results.json")
    if os.path.exists(path):
        eps = json.load(open(path))["episodes"]
    elif os.path.exists(partial):  # interim: the scored-results cache
        eps = list(json.load(open(partial))["episodes"].values())
        protocol += " (partial)"
    else:
        print(f"{protocol}: nothing scored yet")
        return
    print(f"\n=== {protocol}: {len(eps)} episodes — total NLL per query point (nats), lower is better")
    print(f"{'row':<26}{'mean':>9}{'sem':>8}{'n':>6}" + "".join(f"{'Δ vs ' + r:>18}" for r in REFS))
    for row in _rows(eps):
        vals = np.array([e["total_nlls"].get(row, {}).get("total", math.nan) for e in eps], dtype=float)
        ok = np.isfinite(vals)
        if not ok.any():
            continue
        line = f"{row:<26}{vals[ok].mean():>9.4f}{vals[ok].std(ddof=1) / math.sqrt(ok.sum()):>8.4f}{int(ok.sum()):>6d}"
        for ref in REFS:
            r = np.array([e["total_nlls"].get(ref, {}).get("total", math.nan) for e in eps], dtype=float)
            both = ok & np.isfinite(r)
            d = vals[both] - r[both]
            line += (
                f"{d.mean():>+10.4f}±{d.std(ddof=1) / math.sqrt(max(1, int(both.sum()))):<7.4f}"
                if both.sum() > 1
                else f"{'':>18}"
            )
        print(line)


if __name__ == "__main__":
    protos = sys.argv[1:] or sorted(d for d in os.listdir(ROOT) if not d.startswith("smoke"))
    for p in protos:
        summarize(p)
