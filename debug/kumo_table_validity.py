"""Fraction of Kumo-prior tables accepted by _draw_kumo_table, by feature count d."""

import sys

import torch

from copula_inter.data.scm_prior import _draw_kumo_table

torch.manual_seed(0)
n = int(sys.argv[1])
for d in (1, 2, 3, 5, 10, 30, 60, 100):
    ok = 0
    for _ in range(n):
        ok += int(_draw_kumo_table(1024, d)[2])
    print(f"d={d:3d}: valid tables {ok}/{n}", flush=True)
