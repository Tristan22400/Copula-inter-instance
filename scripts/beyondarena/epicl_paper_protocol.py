"""EpICL (third_party/EpICL) on the exported BeyondArena splits, under the paper's protocol (arXiv 2612.04473, 4.1).

    python scripts/beyondarena/epicl_paper_protocol.py model=epicl n_estimators=1 "datasets=[<name>,...]"

Repeat 0 of the official splits; context = the training fold (at most `ctx_cap` rows, a seeded subset, 20K as in the
paper); the test fold is cut into blocks of at most `block` queries, each scored jointly against the same context.
Labels are standardised with the context mean and std, so NLLs are in nats per query of a standardised label.
inputs=arrays (default): the exported arrays (ordinal codes, z-scored), the same as the copula runs of joint.sh.
inputs=tables: the tables of export_epicl_inputs.py, i.e. what TabArena's pipeline gives every model (categoricals
kept, semantic text embeddings on, the task's group columns), which is what the paper feeds EpICL.
chunk=1: latent draws conditioned one at a time (epicl.model.CHUNK, 4 by default), so that the exact conditioning of
EpICL-Lat runs on a 20K-row context in 24-48 GB; the same draws and the same law, only the grouping differs.
Writes <out>/<dataset>.json (per split: per-block joint and marginal NLL); a rerun skips finished splits.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party/EpICL/src"))
from epicl import EpICLRegressor, KumoEpiRegressor  # noqa: E402

CLASSES = {"epicl": EpICLRegressor, "kumo-epi": KumoEpiRegressor}


def blocks(n: int, size: int, order: np.ndarray) -> list[np.ndarray]:
    return [order[s : s + size] for s in range(0, n, size) if len(order[s : s + size]) >= 2]


def main() -> None:
    cfg = OmegaConf.merge(
        OmegaConf.create(
            dict(
                model="epicl",
                size="large",
                latent=False,
                n_estimators=1,
                block=1000,
                ctx_cap=20000,
                repeat=0,
                seed=42,
                data_dir=str(REPO / "data/beyondarena"),
                out="",
                datasets=[],
                weights=None,
                inputs="arrays",
                tables_dir=str(REPO / "data/beyondarena_tables"),
                chunk=None,
            )
        ),
        OmegaConf.from_cli(sys.argv[1:]),
    )
    assert cfg.inputs in ("arrays", "tables"), cfg.inputs
    if cfg.chunk:
        import epicl.model as epicl_model

        epicl_model.CHUNK = int(cfg.chunk)
    tag = "" if cfg.inputs == "arrays" else "-tables"
    out = Path(
        cfg.out
        or REPO
        / f"results/beyondarena/epicl/paper-protocol/{cfg.model}{'-lat' if cfg.latent else ''}-{cfg.size}-e{cfg.n_estimators}{tag}"
    )
    out.mkdir(parents=True, exist_ok=True)
    for ds in cfg.datasets:
        path = out / f"{ds}.json"
        blob: dict[str, Any] = (
            json.loads(path.read_text()) if path.exists() else {"settings": OmegaConf.to_container(cfg), "splits": {}}
        )
        meta = json.loads((Path(cfg.data_dir) / ds / "meta.json").read_text())
        for r, f in meta["splits"]:
            key = f"r{r}_f{f}"
            if r != cfg.repeat or key in blob["splits"]:
                continue
            if cfg.inputs == "arrays":
                d = np.load(Path(cfg.data_dir) / ds / f"{key}.npz")
                X_tr, y_tr, X_te, y_te = (
                    d["X_tr"],
                    d["y_tr"].astype(np.float64),
                    d["X_te"],
                    d["y_te"].astype(np.float64),
                )
            else:
                import pandas as pd

                tdir = Path(cfg.tables_dir) / ds
                d = np.load(tdir / f"{key}.npz")
                X_tr, X_te = (
                    pd.read_parquet(tdir / f"{key}_train.parquet"),
                    pd.read_parquet(tdir / f"{key}_test.parquet"),
                )
                y_tr, y_te = d["y_tr"].astype(np.float64), d["y_te"].astype(np.float64)
            rng = np.random.default_rng([cfg.seed, r, f])
            if len(y_tr) > cfg.ctx_cap:
                keep = np.sort(rng.choice(len(y_tr), cfg.ctx_cap, replace=False))
                X_tr, y_tr = (X_tr.iloc[keep] if cfg.inputs == "tables" else X_tr[keep]), y_tr[keep]
            order = (
                np.argsort(d["t_te"], kind="stable") if meta["task_type"] == "temporal" else rng.permutation(len(y_te))
            )
            t0 = time.time()
            kw = dict(size=cfg.size, latent=cfg.latent, n_estimators=cfg.n_estimators, weights=cfg.weights)
            model = CLASSES[cfg.model](**kw).fit(X_tr, y_tr)
            logs = float(np.log(np.std(y_tr) or 1.0))
            rows = []
            for b in blocks(len(y_te), cfg.block, order):
                xb = X_te.iloc[b] if cfg.inputs == "tables" else X_te[b]
                jl = model.joint_logpdf(xb, y_te[b])
                ml = float(np.sum(model.predict_logpdf(xb, y_te[b])))
                rows.append(dict(n=len(b), joint_nll=-jl / len(b) - logs, marg_nll=-ml / len(b) - logs))
            n = sum(x["n"] for x in rows)
            blob["splits"][key] = dict(
                n_ctx=len(y_tr),
                n_test=n,
                n_blocks=len(rows),
                seconds=time.time() - t0,
                joint_nll=sum(x["joint_nll"] * x["n"] for x in rows) / n,
                marg_nll=sum(x["marg_nll"] * x["n"] for x in rows) / n,
                blocks=rows,
            )
            s = blob["splits"][key]
            print(
                f"{ds} {key}: joint {s['joint_nll']:.3f} marg {s['marg_nll']:.3f} ({s['n_blocks']} blocks, {s['seconds']:.0f}s)",
                flush=True,
            )
            path.write_text(json.dumps(blob, indent=1))


if __name__ == "__main__":
    main()
