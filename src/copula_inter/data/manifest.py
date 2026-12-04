"""Identity and shard indexing for generated PIT datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from omegaconf import OmegaConf

from copula_inter.artifacts import artifact_identity, canonical_digest, file_digest, mkstemp_like_open
from copula_inter.backend_registry import TABICL_Z_TRAIN_SOURCES
from copula_inter.backend_registry import z_train_source as z_train_source_of
from copula_inter.config_path import config_dict
from copula_inter.data.scm_prior import ScmResidualSettings

if TYPE_CHECKING:
    from omegaconf import DictConfig

SCHEMA = 1


def generation_spec(cfg: DictConfig, marginal_checkpoint: str | None) -> dict:
    data = config_dict(cfg.data)
    # generate_chunk_size only sets how many episodes share one GPU call (memory), not the prior.
    for output_key in ("resume", "dataset_dir", "pit_dir", "generate_chunk_size"):
        data.pop(output_key, None)
    # n_tasks is a target, not an identity: shard i depends only on (spec, i) (seed + i), so a
    # dataset grows by rerunning with a larger n_tasks (ensure_manifest accepts the manifests
    # written while n_tasks was part of the spec).
    data.pop("n_tasks", None)
    # A disabled SCM residual prior changes no byte, so it stays out of the identity: datasets
    # generated before the key existed keep their digest, and enabling it changes the digest.
    # store_r_star=true (the default) is the historical format, so it stays out too.
    if data.get("store_r_star", True) is True:
        data.pop("store_r_star", None)
    # No posterior oracle saved (false) is the historical format.
    if not data.get("store_posterior_oracle", False):
        data.pop("store_posterior_oracle", None)
    # Every query row kept (null) is the historical format.
    if data.get("query_rows") is None:
        data.pop("query_rows", None)
    # The re-PIT source (copula_inter.repit_dataset) never shapes generated episodes.
    data.pop("repit_source_dir", None)
    data.pop("repit_max_shards", None)
    data.pop("repit_overlay", None)
    # The all-random split is the historical prior: it stays out of the identity too.
    split = data.get("split_mode_probs")
    if split is None or all(float(v or 0.0) == 0.0 for k, v in dict(split).items() if k != "random"):
        data.pop("split_mode_probs", None)
    scm = data.get("scm_residual")
    if isinstance(scm, dict):
        if scm.get("enabled", False):
            scm.setdefault("min_query_mse_gain", ScmResidualSettings.min_query_mse_gain)
            scm.setdefault("min_copula_information", ScmResidualSettings.min_copula_information)
        else:
            data.pop("scm_residual")
    return {
        "schema": SCHEMA,
        "seed": OmegaConf.select(cfg, "seed"),
        "data": data,
        "tabicl": (
            config_dict(cfg.tabicl) if z_train_source_of(cfg) in TABICL_Z_TRAIN_SOURCES and "tabicl" in cfg else None
        ),
        "marginal": artifact_identity(marginal_checkpoint),
    }


def stat_identity(path: str | os.PathLike[str]) -> dict[str, int]:
    """The stat fields a shard sidecar records; a same-path replacement changes ctime/inode."""
    st = os.stat(path)
    return {"size": st.st_size, "ctime_ns": st.st_ctime_ns, "mtime_ns": st.st_mtime_ns, "inode": st.st_ino}


def _stat_token(path: Path) -> str:
    st = stat_identity(path)
    return f"stat:{st['size']}:{st['mtime_ns']}:{st['ctime_ns']}:{st['inode']}"


def _matches_without_n_tasks(existing: dict, spec: dict) -> bool:
    """Whether a manifest written while data.n_tasks was part of the spec has this spec otherwise."""
    old = existing.get("spec")
    if existing.get("schema") != SCHEMA or not isinstance(old, dict) or not isinstance(old.get("data"), dict):
        return False
    data = {key: value for key, value in old["data"].items() if key != "n_tasks"}
    return {**old, "data": data} == spec


def ensure_manifest(directory: str | os.PathLike[str], spec: dict) -> dict:
    """Create once across workers; refuse to reinterpret existing shards.

    A manifest that differs only by data.n_tasks (written before n_tasks left the identity) is
    returned unchanged, so its digest -- recorded in meta.pt and in PIT overlays -- stays valid.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    candidate = {"schema": SCHEMA, "spec": spec, "digest": canonical_digest(spec)}
    if not path.exists():
        if any(root.glob("shard_*.pt")):
            raise ValueError(f"{root} has shards but no manifest; use a new dataset directory")
        fd, temporary = mkstemp_like_open(prefix=".manifest.", dir=root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(candidate, out, sort_keys=True)
            try:
                os.link(temporary, path)  # atomic create without replacing another worker's manifest
            except FileExistsError:
                pass
        finally:
            os.unlink(temporary)
    with path.open(encoding="utf-8") as source:
        existing = json.load(source)
    # Only schema/spec/digest are the identity; other top-level keys (e.g. "notes") are free text.
    if {key: existing.get(key) for key in candidate} != candidate:
        if _matches_without_n_tasks(existing, spec):
            return existing
        raise ValueError(
            f"dataset identity mismatch in {root}: existing={existing.get('digest')}, "
            f"requested={candidate['digest']}. Use a new directory."
        )
    return candidate


def shard_count_path(shard_path: str | os.PathLike[str]) -> Path:
    return Path(shard_path).with_suffix(".count.json")


def verified_shard_digest(
    shard_path: str | os.PathLike[str],
    *,
    require_match: bool = False,
) -> tuple[int, str]:
    """Trust write-time digest only while size and ctime match its sidecar."""
    path = Path(shard_path)
    sidecar = shard_count_path(path)
    if not sidecar.is_file():
        raise ValueError(f"cannot resume incomplete shard {path}: count sidecar missing")
    saved = json.loads(sidecar.read_text())
    count = saved["count"]
    digest = saved.get("sha256")
    if not digest or any(saved.get(key) != value for key, value in stat_identity(path).items()):
        actual = file_digest(path)
        if require_match and digest and actual != digest:
            raise ValueError(f"shard content differs from its sidecar: {path}")
        digest = actual
    return count, digest


def contiguous_shard_counts(directory: str | os.PathLike[str], shard_size: int, start: int = 0) -> list[int]:
    """Episode counts of the finished shards from index start up to the first gap.

    Episode i lives in shard i // shard_size, so a partial shard (fewer than shard_size
    episodes) ends the prefix too: shards after it are left out until it is regenerated full.
    """
    root = Path(directory)
    counts = []
    idx = start
    while True:
        shard = root / f"shard_{idx:06d}.pt"
        sidecar = shard_count_path(shard)
        if not shard.is_file() or not sidecar.is_file():
            break
        with sidecar.open(encoding="utf-8") as source:
            count = json.load(source)["count"]
        if not isinstance(count, int) or count <= 0 or count > shard_size:
            raise ValueError(f"invalid episode count for {shard}: {count!r}")
        counts.append(count)
        if count != shard_size:
            break
        idx += 1
    return counts


def dataset_identity(directory: str | os.PathLike[str]) -> dict:
    """Content identity for caches; reuse verified write-time shard digests."""
    root = Path(directory)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    shards = []
    for path in sorted(root.glob("shard_*.pt")):
        if shard_count_path(path).is_file():
            shards.append((path.name, verified_shard_digest(path)[1]))
        else:
            # Pre-refactor shards have no digest sidecar. Hashing every one on every eval run is
            # prohibitive for large datasets, so identify them by the same stat fields the sidecar
            # check trusts (a same-path replacement changes ctime/inode even if mtime is reset).
            shards.append((path.name, _stat_token(path)))
    legacy = [(p.name, _stat_token(p)) for p in sorted(root.glob("task_*.pt"))]
    meta = root / "meta.pt"
    return {
        "manifest": manifest,
        "meta": torch.load(meta, map_location="cpu", weights_only=True) if meta.is_file() else None,
        "shards_sha256": canonical_digest(shards + legacy),
    }
