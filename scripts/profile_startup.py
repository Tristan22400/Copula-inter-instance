"""Time the phases of copula_inter.train's startup (everything before the first optimiser step).

    python scripts/profile_startup.py <the same Hydra overrides as the training run>

Wraps the setup functions with wall-clock timers, runs train.main up to build_model_and_optimizer, prints a table
and exits. Nothing is trained and no checkpoint is written.
"""

from __future__ import annotations

import functools
import os
import runpy
import sys
import time

import copula_inter.training.setup as setup

TIMES: list[tuple[str, float]] = []
WRAP = [
    "build_data_loaders",
    "build_fixed_live_val_batches",
    "build_live_train_loader",
    "build_validation_probes",
    "_build_synthetic_kernel_batches",
    "_build_posterior_probe_batches",
    "_build_size_grid_batches",
    "_build_analytic_val_z",
    "_build_tabicl_val_z",
    "_build_tabicl_kernel_fit_z",
    "_compute_tabicl_z_train_gap",
    "_generic_marginal_probes",
    "_build_era5_val_batches",
    "_build_era5_viz_batch",
    "load_tabicl",
]


def timed(name: str, fn):  # type: ignore[no-untyped-def]
    @functools.wraps(fn)
    def inner(*args, **kwargs):  # type: ignore[no-untyped-def]
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            TIMES.append((name, dt))
            print(f"[startup] {name}: {dt:.1f} s", flush=True)

    return inner


ACC: dict[str, list[float]] = {}


def accumulated(name: str, fn):  # type: ignore[no-untyped-def]
    @functools.wraps(fn)
    def inner(*args, **kwargs):  # type: ignore[no-untyped-def]
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            acc = ACC.setdefault(name, [0.0, 0.0])
            acc[0] += time.perf_counter() - t0
            acc[1] += 1

    return inner


def stop(*args, **kwargs):  # type: ignore[no-untyped-def]
    print("\n[startup] cumulative (calls, seconds):", flush=True)
    for name, (sec, calls) in ACC.items():
        print(f"[startup]   {name:36s} {int(calls):6d} calls {sec:8.1f} s", flush=True)
    print("\n[startup] phase table (inclusive, a phase may contain others):", flush=True)
    for name, dt in TIMES:
        print(f"[startup]   {name:36s} {dt:8.1f} s", flush=True)
    sys.stdout.flush()
    os._exit(0)


def main() -> None:
    for name in WRAP:
        if hasattr(setup, name):
            setattr(setup, name, timed(name, getattr(setup, name)))
    import copula_inter.data.gp_episodes as gp_episodes
    import copula_inter.marginal.kumo_marginal as kumo_marginal

    kumo_marginal.kumo_run_pit_batched = accumulated(
        "kumo PIT (kumo_run_pit_batched)", kumo_marginal.kumo_run_pit_batched
    )
    import copula_inter.data.live_dataset as live_dataset
    import copula_inter.training.probe_batches as probe_batches

    for mod in (gp_episodes, live_dataset, probe_batches):
        for fn_name in ("generate_fixed_gp_batch", "generate_gp_batch"):
            if hasattr(mod, fn_name):
                setattr(mod, fn_name, accumulated(f"{fn_name} (inclusive)", getattr(mod, fn_name)))
    setup.build_model_and_optimizer = stop
    sys.argv = ["copula_inter.train", *sys.argv[1:]]
    runpy.run_module("copula_inter.train", run_name="__main__")


# DataLoader workers are spawned: they re-import this file as __main__, which must not start a second run.
if __name__ == "__main__":
    main()
