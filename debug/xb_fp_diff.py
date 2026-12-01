"""Scratch: print how the current baseline fingerprint differs from a cached shard's (extra-baselines task).

Usage: python debug/xb_fp_diff.py <eval_checkpoint overrides...>
"""

import os
import sys

import torch

import eval.baselines.classical as classical
import eval.runners.eval_checkpoint as ec


def _diff(a: object, b: object, path: str = "") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                print(f"  only current: {path}{k} = {b[k]!r}")
            elif k not in b:
                print(f"  only stored:  {path}{k} = {a[k]!r}")
            else:
                _diff(a[k], b[k], f"{path}{k}.")
    elif a != b:
        print(f"  differs: {path[:-1]}: stored={a!r} current={b!r}")


orig = classical.load_baseline_cache


def spy(path: str, fingerprint: dict) -> dict:
    d = f"{path}.d"
    shard = sorted(os.listdir(d))[0]
    stored = torch.load(os.path.join(d, shard), map_location="cpu", weights_only=False)["fingerprint"]
    print("FINGERPRINT DIFF (stored vs current):")
    _diff(stored, fingerprint)
    raise SystemExit(0)


ec.load_baseline_cache = spy
sys.argv = ["eval_checkpoint", *sys.argv[1:]]
ec.main()
