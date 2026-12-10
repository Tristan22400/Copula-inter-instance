"""Copy a sharded dataset with a uniform random context/query split of every episode.

An episode of a dataset generated with data.split_mode_probs other than all-random has its P + N
rows ordered so that the last N are the queries of a block, half-space or axis split. This pools
the P + N rows of each episode (x_norm, y), draws a uniform random permutation and keeps the same
P and N, so the new context and queries are exchangeable draws of the same table (the prior of
Kumo Tabular / TabICLv2 splits that way). Tables, shapes and shard layout are unchanged.

Only the tables carry over. The analytic z_train / z_test / log_pdf_test and the oracle mu_star /
sigma_star belong to the old query rows: they are written as placeholders (z = 0, log_pdf = 0,
mu_star = 0, sigma_star = 1), so the new dataset has no oracle, and a PIT overlay must supply the z
(python -m copula_inter.repit_dataset on <resplit_out_dir>/pit, training.pit_overlay=<name>).

Usage (scripts/resplit_dataset.sh runs the workers):
    python -m copula_inter.resplit_dataset data.repit_source_dir=<ds>/pit data.resplit_out_dir=<new ds> \\
        worker_id=0 num_workers=8
"""

from __future__ import annotations

import json
import os
from typing import Any

import hydra
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from copula_inter.artifacts import atomic_json_save, atomic_torch_save, canonical_digest, file_digest
from copula_inter.config_path import config_dir
from copula_inter.data.manifest import shard_count_path, stat_identity

__all__ = ["main", "resplit_episode"]

_SEED_STRIDE = 1_000_003


def resplit_episode(ep: dict[str, Any], generator: torch.Generator) -> dict[str, torch.Tensor]:
    """The episode with its P + N rows pooled and cut again uniformly at random (same P, N)."""
    p, n = int(ep["x_norm_train"].shape[0]), int(ep["x_norm_test"].shape[0])
    x = torch.cat([ep["x_norm_train"], ep["x_norm_test"]]).float()
    y = torch.cat([ep["y_train"], ep["y_test"]]).float()
    order = torch.randperm(p + n, generator=generator)
    tr, te = order[:p], order[p:]
    return {
        "x_norm_train": x[tr].clone(),
        "x_norm_test": x[te].clone(),
        "y_train": y[tr].clone(),
        "y_test": y[te].clone(),
        "z_train": torch.zeros(p),
        "z_test": torch.zeros(n),
        "log_pdf_test": torch.zeros(n),
        "mu_star": torch.zeros(n),
        "sigma_star": torch.ones(n),
        "n_train": torch.tensor(p),
        "n_test": torch.tensor(n),
    }


def _count(path: str) -> int | None:
    sidecar = shard_count_path(path)
    if not (os.path.isfile(path) and sidecar.is_file()):
        return None
    with sidecar.open(encoding="utf-8") as source:
        return int(json.load(source)["count"])


def _write_identity(source_dir: str, out_pit: str) -> None:
    """manifest.json of the copy: the source spec with an all-random split, a new digest."""
    with open(os.path.join(source_dir, "manifest.json"), encoding="utf-8") as source:
        manifest = json.load(source)
    spec = json.loads(json.dumps(manifest["spec"]))
    spec["data"].pop("split_mode_probs", None)
    spec["data"]["resplit_from_digest"] = manifest["digest"]
    path = os.path.join(out_pit, "manifest.json")
    if not os.path.isfile(path):
        atomic_json_save({"schema": manifest["schema"], "spec": spec, "digest": canonical_digest(spec)}, path)


def _write_meta(source_dir: str, out_pit: str) -> None:
    """meta.pt of the contiguous prefix of finished shards (the loader reads only that)."""
    meta = torch.load(os.path.join(source_dir, "meta.pt"), weights_only=True)
    size = int(meta["shard_size"])
    total, shard = 0, 0
    while (count := _count(os.path.join(out_pit, f"shard_{shard:06d}.pt"))) is not None:
        total += count
        shard += 1
    with open(os.path.join(out_pit, "manifest.json"), encoding="utf-8") as source:
        digest = json.load(source)["digest"]
    atomic_torch_save(
        {"n_total": total, "shard_size": size, "manifest_digest": digest}, os.path.join(out_pit, "meta.pt")
    )
    print(f"meta.pt: {shard} contiguous shards, {total} episodes")


@hydra.main(config_path=config_dir(__file__), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    source_dir = cfg.data.get("repit_source_dir", None)
    out_root = cfg.data.get("resplit_out_dir", None)
    if not source_dir or not out_root:
        raise ValueError("data.repit_source_dir (the pit/ to copy) and data.resplit_out_dir must be set.")
    source_dir, out_pit = str(source_dir), os.path.join(str(out_root), "pit")
    os.makedirs(out_pit, exist_ok=True)
    worker_id, num_workers = int(cfg.worker_id), int(cfg.num_workers)
    if not (0 <= worker_id < num_workers):
        raise ValueError(f"worker_id={worker_id} must be in [0, num_workers={num_workers})")
    _write_identity(source_dir, out_pit)
    ends = [
        int(name[6:-3]) + 1 for name in os.listdir(source_dir) if name.startswith("shard_") and name.endswith(".pt")
    ]
    n_shards = max(ends, default=0)
    max_shards = cfg.data.get("resplit_max_shards", None)
    if max_shards is not None:
        n_shards = min(n_shards, int(max_shards))
    seed = int(cfg.seed) if cfg.get("seed", None) is not None else 0
    for shard_idx in tqdm(range(worker_id, n_shards, num_workers), desc=f"resplit[w{worker_id}]", unit="shard"):
        name = f"shard_{shard_idx:06d}.pt"
        src, dst = os.path.join(source_dir, name), os.path.join(out_pit, name)
        expected = _count(src)
        if expected is None or _count(dst) == expected:
            continue
        episodes = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
        generator = torch.Generator().manual_seed(seed + shard_idx * _SEED_STRIDE)
        out = [resplit_episode(ep, generator) for ep in episodes]
        atomic_torch_save(out, dst)
        atomic_json_save({"count": len(out), "sha256": file_digest(dst), **stat_identity(dst)}, shard_count_path(dst))
    if worker_id == 0:
        _write_meta(source_dir, out_pit)
    print(f"Done. Worker {worker_id}/{num_workers}.")


if __name__ == "__main__":
    main()
