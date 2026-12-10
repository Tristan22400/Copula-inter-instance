"""Compare training runs from wandb: full NLL = marginal + copula, against independence and the oracle limit.

Usage:
    python -m eval.runners.wandb_report filter=_PN_ since=2026-11-09
    python -m eval.runners.wandb_report ids=[splmz6y3,0jkldstb] out=report.json

Runs are labelled by the basename of training.ckpt_dir. All values are nats per test point, read at
the last logged validation step:
    full          val/y_nll_total         learned marginal + copula, on the marginal's own z
    marginal      val/y_nll_marginal      the same run's full NLL under independence (copula = 0)
    copula        val/y_nll_copula        full - marginal: < 0 helps, > 0 is worse than independence
    oracle full   val/y_nll_oracle_posterior  the oracle limit: exact GP posterior NLL
    gap           full - oracle full         what is left to the oracle limit
Only runs older than the removal of the analytic-z diagnostics also have
    copula exact  oracle_diag/copula_nll      copula NLL on analytic z (exact marginal): the GP correlation only
    headroom      oracle_diag/copula_headroom the oracle copula gain: oracle copula = -headroom, oracle marginal =
                                              oracle full - oracle copula, and the excess of each part over them
Those columns are left out (NaN in the records) for runs without them. Full NLLs are comparable only
between runs scored on the same validation set (same oracle full), and the marginal part only between runs
whose marginal setup (listed at the end) differs as intended. For runs trained on on-disk data the oracle
limit is measured on a separate 32-episode probe, not on the validation episodes, so their gap is indicative.
The size grid (runs trained with baselines.size_grid_enabled=true) gives the exact-z copula NLL per
(P, N) cell as size_fit/<cell>/gap_nll - headroom; independence is 0 and the oracle is -headroom.
"""

from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from eval.runners.hydra_cli import hydra_entry

VAL_KEYS: dict[str, str] = {
    "full": "val/y_nll_total",
    "marginal": "val/y_nll_marginal",
    "copula": "val/y_nll_copula",
    "copula_exact": "oracle_diag/copula_nll",
    "oracle_full": "val/y_nll_oracle_posterior",
    "headroom": "oracle_diag/copula_headroom",
}
_CELL_HEADROOM = re.compile(r"^val/size_fit/P(\d+)_N(\d+)/copula_headroom$")


def gap_key(P: int, N: int) -> str:
    return f"val/size_fit/P{P}_N{N}/gap_nll"


@dataclass
class RunData:
    """What wandb holds for one run: identity, validation history rows, size-grid headroom and history rows."""

    label: str
    run_id: str
    state: str
    marginal_setup: str
    val_rows: list[dict[str, float]]
    headroom: dict[tuple[int, int], float] = field(default_factory=dict)
    grid_rows: list[dict[str, float]] = field(default_factory=list)


def _finite(x: object) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def decompose(row: dict[str, float]) -> dict[str, float]:
    """One validation row split into marginal + copula, the gap to the oracle limit, and (old runs) the oracle split.

    Every field the row lacks is NaN: copula_exact, headroom and what derives from them
    (oracle_copula, oracle_marginal, excess_marginal, excess_copula) for runs without oracle_diag/* keys,
    oracle_full and the gap for runs without an oracle limit.
    """
    out = {name: float(row.get(key, math.nan)) for name, key in VAL_KEYS.items()}
    out["step"] = float(row.get("_step", math.nan))
    out["oracle_copula"] = -out["headroom"]
    out["oracle_marginal"] = out["oracle_full"] - out["oracle_copula"]
    out["gap_oracle"] = out["full"] - out["oracle_full"]
    out["excess"] = out["gap_oracle"]
    out["excess_marginal"] = out["marginal"] - out["oracle_marginal"]
    out["excess_copula"] = out["copula"] - out["oracle_copula"]
    return out


def best_row(rows: list[dict[str, float]], key: str) -> dict[str, float] | None:
    """The row with the lowest finite value of key, or None."""
    scored = [r for r in rows if _finite(r.get(key))]
    return min(scored, key=lambda r: r[key]) if scored else None


def _mean_by_P(values: dict[tuple[int, int], float]) -> dict[int, float]:
    Ps = sorted({P for P, _ in values})
    return {P: sum(v for (p, _), v in values.items() if p == P) / sum(1 for p, _ in values if p == P) for P in Ps}


def _mean_by_N(values: dict[tuple[int, int], float]) -> dict[int, float]:
    return _mean_by_P({(N, P): v for (P, N), v in values.items()})


def grid_copula(row: dict[str, float], headroom: dict[tuple[int, int], float]) -> dict[str, Any]:
    """Exact-z copula NLL per cell, its per-P, per-N and grid means, and the same for the oracle (-headroom)."""
    cells = {
        pn: float(row[gap_key(*pn)]) - H for pn, H in headroom.items() if _finite(row.get(gap_key(*pn))) and _finite(H)
    }
    if not cells:
        return {}
    oracle = {pn: -headroom[pn] for pn in cells}
    mean = sum(cells.values()) / len(cells)
    oracle_mean = sum(oracle.values()) / len(oracle)
    return {
        "step": float(row.get("_step", math.nan)),
        "cells": {f"P{P}_N{N}": v for (P, N), v in cells.items()},
        "oracle_cells": {f"P{P}_N{N}": v for (P, N), v in oracle.items()},
        "per_P": _mean_by_P(cells),
        "oracle_per_P": _mean_by_P(oracle),
        "per_N": _mean_by_N(cells),
        "oracle_per_N": _mean_by_N(oracle),
        "mean": mean,
        "oracle_mean": oracle_mean,
        "captured": mean / oracle_mean if oracle_mean < 0 else math.nan,
    }


def summarize_run(run: RunData) -> dict[str, Any] | None:
    """The JSON-able record of one run, or None when it has no validation row yet."""
    rows = [r for r in run.val_rows if _finite(r.get(VAL_KEYS["full"]))]
    if not rows:
        return None
    best_full = best_row(rows, VAL_KEYS["full"])
    best_exact = best_row(rows, VAL_KEYS["copula_exact"])
    grid_rows = [g for g in run.grid_rows if any(_finite(v) for k, v in g.items() if k != "_step")]
    return {
        "label": run.label,
        "run_id": run.run_id,
        "state": run.state,
        "marginal_setup": run.marginal_setup,
        "last": decompose(rows[-1]),
        "best_full": decompose(best_full) if best_full else None,
        "best_copula_exact": decompose(best_exact) if best_exact else None,
        "grid_first": grid_copula(grid_rows[0], run.headroom) if grid_rows else {},
        "grid_last": grid_copula(grid_rows[-1], run.headroom) if grid_rows else {},
    }


def _fmt(x: object, spec: str = "+.4f") -> str:
    return format(x, spec) if _finite(x) else "—"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def _sort_value(record: dict[str, Any], sort_by: str) -> float:
    if sort_by == "grid":
        value = record["grid_last"].get("mean", math.nan)
    else:
        value = record["last"].get(sort_by, math.nan)
    return value if _finite(value) else math.inf


def _any_finite(records: list[dict[str, Any]], key: str) -> bool:
    return any(_finite(r["last"].get(key)) for r in records)


def _oracle_header(o: dict[str, float]) -> str:
    if _finite(o["oracle_copula"]):
        return (
            f"## Validation set with oracle full {_fmt(o['oracle_full'])} = marginal {_fmt(o['oracle_marginal'])} "
            f"+ copula {_fmt(o['oracle_copula'])}\n"
        )
    if _finite(o["oracle_full"]):
        return f"## Validation set with oracle limit {_fmt(o['oracle_full'])}\n"
    return "## Runs without an oracle limit\n"


def render(records: list[dict[str, Any]]) -> str:
    """Markdown: one decomposition table per validation set, the best steps, the size grid, the marginal setups.

    Columns that need oracle_diag/* keys (oracle split, copula exact z) appear only when some run has them.
    """
    out: list[str] = []
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(_fmt(r["last"]["oracle_full"]), []).append(r)
    for group in groups.values():
        out.append(_oracle_header(group[0]["last"]))
        with_split = _any_finite(group, "excess_copula")
        with_exact = _any_finite(group, "copula_exact")
        headers = ["run", "state", "step", "marginal (= indep.)", "+ copula", "**full**", "gap to oracle"]
        if with_split:
            headers.append("excess: marg. + cop.")
        if with_exact:
            headers.append("copula exact z")
        rows = []
        for r in group:
            last = r["last"]
            row = [
                r["label"],
                r["state"],
                str(int(last["step"])),
                _fmt(last["marginal"]),
                _fmt(last["copula"]),
                f"**{_fmt(last['full'])}**",
                _fmt(last["gap_oracle"]),
            ]
            if with_split:
                row.append(f"{_fmt(last['excess_marginal'])} {_fmt(last['excess_copula'])}")
            if with_exact:
                row.append(_fmt(last["copula_exact"]))
            rows.append(row)
        out.append(markdown_table(headers, rows) + "\n")

    def _at(rec: dict[str, Any] | None, key: str) -> str:
        return f"{_fmt(rec[key])} @ {int(rec['step'])}" if rec else "—"

    out.append("## Best validation step\n")
    with_exact = _any_finite(records, "copula_exact")
    headers = ["run", "best full"] + (["best copula exact z", "last copula exact z"] if with_exact else [])
    rows = []
    for r in records:
        row = [r["label"], _at(r["best_full"], "full")]
        if with_exact:
            row += [_at(r["best_copula_exact"], "copula_exact"), _fmt(r["last"]["copula_exact"])]
        rows.append(row)
    out.append(markdown_table(headers, rows) + "\n")
    gridded = [r for r in records if r["grid_last"]]
    if gridded:
        ref = gridded[0]["grid_last"]
        Ps = sorted(ref["per_P"])
        out.append("## Size grid: copula NLL on exact z, mean over N (independence = 0, oracle = -headroom)\n")
        rows = [
            ["**oracle**", ""] + [_fmt(ref["oracle_per_P"][P]) for P in Ps] + [_fmt(ref["oracle_mean"]), "100%", ""]
        ]
        for r in gridded:
            g0, g1 = r["grid_first"], r["grid_last"]
            rows.append(
                [r["label"], str(int(g1["step"]))]
                + [_fmt(g1["per_P"].get(P)) for P in Ps]
                + [_fmt(g1["mean"]), _fmt(g1["captured"], ".1%"), f"{_fmt(g0.get('mean'))} @ {int(g0['step'])}"]
            )
        out.append(
            markdown_table(["run", "step"] + [f"P{P}" for P in Ps] + ["grid mean", "captured", "first logged"], rows)
            + "\n"
        )
        Ns = sorted(ref["per_N"])
        out.append("## Size grid by query size: copula NLL on exact z, mean over P\n")
        rows = [["**oracle**", ""] + [_fmt(ref["oracle_per_N"][N]) for N in Ns]]
        rows += [
            [r["label"], str(int(r["grid_last"]["step"]))] + [_fmt(r["grid_last"]["per_N"].get(N)) for N in Ns]
            for r in gridded
        ]
        out.append(markdown_table(["run", "step"] + [f"N{N}" for N in Ns], rows) + "\n")
    out.append("## Marginal setup\n")
    out.extend(f"- {r['label']} ({r['run_id']}, {r['state']}): {r['marginal_setup']}" for r in records)
    return "\n".join(out)


# ---- wandb access ---------------------------------------------------------------------------------


def _get(config: dict[str, Any], dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _base(path: Any) -> str:
    return os.path.basename(str(path).rstrip("/")) if path else "-"


def marginal_setup(config: dict[str, Any]) -> str:
    """The settings that decide the run's marginal and starting point, in one line."""
    source = _get(config, "data.z_train_source") or "tabicl"
    parts = [f"z_train_source={source}"]
    if source == "tabicl":
        parts.append(f"pit_ckpt={_base(_get(config, 'tabicl.pit_ckpt'))}")
    else:
        parts.append(f"marginal_ckpt={_base(_get(config, 'data.z_train_marginal_ckpt'))}")
    parts.append(f"P=[{_get(config, 'data.P_min')},{_get(config, 'data.P_max')}]")
    parts.append(f"N=[{_get(config, 'data.N_min')},{_get(config, 'data.N_max')}]")
    resume = _get(config, "training.resume_ckpt")
    if resume:
        parts.append(f"resumed from {_base(os.path.dirname(str(resume)))}/{_base(resume)}")
    return ", ".join(parts)


def run_label(run: Any) -> str:
    """The basename of the run's training.ckpt_dir, else its wandb name."""
    ckpt_dir = _get(dict(run.config), "training.ckpt_dir")
    return _base(ckpt_dir) if ckpt_dir else str(run.name)


_REQUIRED_VAL = ("full", "marginal", "copula")


def _val_rows(run: Any) -> list[dict[str, float]]:
    """The run's validation rows keyed by VAL_KEYS values, merged by step.

    scan_history(keys=...) only returns rows that have every key, so a run that lacks an optional key
    (copula_exact, headroom, oracle_full) would otherwise lose all its rows. Each optional key is read
    on its own and merged into the full/marginal/copula rows by step.
    """

    def read(keys: list[str]) -> list[dict[str, float]]:
        return [{k: v for k, v in row.items() if v is not None} for row in run.scan_history(keys=[*keys, "_step"])]

    by_step: dict[Any, dict[str, float]] = {}
    for row in read([VAL_KEYS[name] for name in _REQUIRED_VAL]):
        by_step.setdefault(row["_step"], {}).update(row)
    for name, key in VAL_KEYS.items():
        if name in _REQUIRED_VAL:
            continue
        for row in read([key]):
            if row["_step"] in by_step:
                by_step[row["_step"]].update(row)
    return [by_step[step] for step in sorted(by_step)]


def fetch_run(run: Any) -> RunData:
    """Read one wandb.apis.public.Run into RunData."""
    config = dict(run.config)
    label = run_label(run)
    val_rows = _val_rows(run)
    headroom: dict[tuple[int, int], float] = {}
    for key, value in run.summary.items():
        m = _CELL_HEADROOM.match(key)
        if m and _finite(value):
            headroom[(int(m.group(1)), int(m.group(2)))] = float(value)
    grid_rows: list[dict[str, float]] = []
    if headroom:
        keys = [gap_key(*pn) for pn in sorted(headroom)] + ["_step"]
        grid_rows = [{k: v for k, v in row.items() if v is not None} for row in run.scan_history(keys=keys)]
    return RunData(label, run.id, run.state, marginal_setup(config), val_rows, headroom, grid_rows)


@dataclass
class WandbReportSpec:
    """Compare training runs from wandb on full NLL (marginal + copula), the oracle limit and the size grid."""

    # entity/project to read.
    project: str = "iliass-lasri-team/copula-inter-instance"
    # Run ids to read; when set, filter/since/states/max_runs are ignored.
    ids: list[str] = field(default_factory=list)
    # Regex searched in each run's label (basename of training.ckpt_dir, else the run name).
    filter: str | None = None
    # Only runs created on or after this date (YYYY-MM-DD).
    since: str | None = None
    # Keep runs in these wandb states (running, finished, crashed, failed, killed); empty keeps all.
    states: list[str] = field(default_factory=lambda: ["running", "finished"])
    # Newest runs to scan before filtering.
    max_runs: int = 200
    # Sort key: a decomposition field (full, marginal, copula, gap_oracle, plus copula_exact and the
    # excess_* fields for runs that have them) or grid. Runs lacking the field sort last.
    sort_by: str = "full"
    # Also write the per-run records as JSON here.
    out: str | None = None


def validate_spec(spec: WandbReportSpec) -> None:
    if spec.filter is not None:
        re.compile(spec.filter)
    if spec.since is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", spec.since):
        raise ValueError(f"since={spec.since!r} is not YYYY-MM-DD")


def run(spec: WandbReportSpec) -> None:
    import wandb

    api = wandb.Api()
    if spec.ids:
        runs = [api.run(f"{spec.project}/{rid}") for rid in spec.ids]
    else:
        filters = {"created_at": {"$gte": f"{spec.since}T00:00:00"}} if spec.since else None
        runs = []
        for i, r in enumerate(api.runs(spec.project, filters=filters, order="-created_at")):
            if i >= spec.max_runs:
                break
            if spec.states and r.state not in spec.states:
                continue
            if spec.filter is not None and not re.search(spec.filter, run_label(r)):
                continue
            runs.append(r)
    with ThreadPoolExecutor(max_workers=8) as pool:  # history reads are network-bound
        data = list(pool.map(fetch_run, runs))
    records = [rec for rec in (summarize_run(d) for d in data) if rec is not None]
    records.sort(key=lambda rec: _sort_value(rec, spec.sort_by))
    print(render(records) if records else "No run with a validation row matched.")
    if spec.out:
        with open(spec.out, "w") as fh:
            json.dump(records, fh, indent=1, default=str)
        print(f"\nwrote {len(records)} records to {spec.out}")


main = hydra_entry("wandb_report", WandbReportSpec, run, validate=validate_spec)

if __name__ == "__main__":
    main()
