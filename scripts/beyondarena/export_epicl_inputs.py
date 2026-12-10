"""Export the BeyondArena tables as the official pipeline hands them to a model (runs in the tabarena venv).

    python scripts/beyondarena/export_epicl_inputs.py "datasets=[<name>,...]" [out_dir=data/beyondarena_tables]

export_splits.py writes ordinal-coded z-scored arrays for the copulas, with semantic text features off and without
the task's group columns. EpICL takes tables as they are (categoricals, missing values), and the paper feeds it what
TabArena gives every model: `TabArenaModelAgnosticPreprocessing` built by tabarena's own `build_feature_generator`
with the task's group_on / group_labels / group_time_on and the semantic text features ON (text columns become
sentence-embedding columns, computed here on the fly; needs the encoder weights from the HF hub).

Per dataset and per repeat-0 split writes <out_dir>/<dataset>/r0_f<fold>_{train,test}.parquet (the processed
feature frames, categorical dtypes kept) and r0_f<fold>.npz (y_tr, y_te, g_tr, g_te, t_tr, t_te: full training
fold, no subsampling). A rerun skips finished splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
DEFAULTS = {"datasets": [], "out_dir": str(REPO / "data/beyondarena_tables"), "repeat": 0, "subset": ["core2k"]}


def main() -> None:
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULTS), OmegaConf.from_cli())
    from export_splits import _time_values  # noqa: PLC0415  (same directory)
    from tabarena.benchmark.preprocessing import TabArenaModelAgnosticPreprocessing
    from tabarena.benchmark.preprocessing.pipeline import build_feature_generator
    from tabarena.benchmark.task.user_task import UserTask
    from tabarena.contexts import BeyondArenaContext

    ctx = BeyondArenaContext()
    filters: dict = {"problem_types": ["regression"], "subset": list(cfg.subset)}
    if cfg.datasets:
        filters["dataset_names"] = list(cfg.datasets)
    tmc = ctx._official_task_metadata_collection().subset_tasks(**filters).materialize()
    for ttm in tmc.tasks:
        name = ttm.tabarena_task_name
        ddir = Path(cfg.out_dir) / name
        ddir.mkdir(parents=True, exist_ok=True)
        task = UserTask.from_task_id_str(ttm.task_id_str).load()
        group_on, time_on = ttm.group_on, ttm.time_on
        splits = sorted(
            (int(s.repeat), int(s.fold)) for s in ttm.splits_metadata.values() if int(s.repeat) == cfg.repeat
        )
        for repeat, fold in splits:
            stem = ddir / f"r{repeat}_f{fold}"
            if stem.with_suffix(".npz").exists():
                continue
            X_tr, y_tr, X_te, y_te = task.get_train_test_split(fold=fold, repeat=repeat)
            g_cols = [group_on] if isinstance(group_on, str) else list(group_on or [])
            if g_cols:
                keys = X_tr[g_cols].astype("string").agg("|".join, axis=1)
                keys_te = X_te[g_cols].astype("string").agg("|".join, axis=1)
                uniq = {k: i for i, k in enumerate(sorted(set(keys) | set(keys_te)))}
                g_tr, g_te = keys.map(uniq).to_numpy(np.int64), keys_te.map(uniq).to_numpy(np.int64)
            else:
                g_tr, g_te = np.full(len(X_tr), -1, np.int64), np.full(len(X_te), -1, np.int64)
            t_tr = _time_values(X_tr[time_on]) if time_on else np.full(len(X_tr), np.nan)
            t_te = _time_values(X_te[time_on]) if time_on else np.full(len(X_te), np.nan)
            fg = build_feature_generator(
                TabArenaModelAgnosticPreprocessing,
                {},
                group_cols=group_on,
                group_labels=ttm.group_labels,
                group_time_on=getattr(ttm, "group_time_on", None),
            )
            P_tr = fg.fit_transform(X_tr, y_tr)
            P_te = fg.transform(X_te)
            P_tr.reset_index(drop=True).to_parquet(f"{stem}_train.parquet")
            P_te.reset_index(drop=True).to_parquet(f"{stem}_test.parquet")
            np.savez_compressed(
                f"{stem}.npz",
                y_tr=y_tr.to_numpy(np.float64),
                y_te=y_te.to_numpy(np.float64),
                g_tr=g_tr,
                g_te=g_te,
                t_tr=t_tr,
                t_te=t_te,
            )
            print(
                f"{name} r{repeat}_f{fold}: train {P_tr.shape} test {P_te.shape} (raw {X_tr.shape[1]} cols)", flush=True
            )
        (ddir / "meta.json").write_text(
            json.dumps(
                dict(dataset=name, task_type=ttm.task_type, group_on=group_on, time_on=time_on, splits=splits),
                indent=1,
                default=str,
            )
        )


if __name__ == "__main__":
    main()
