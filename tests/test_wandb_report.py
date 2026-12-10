"""eval.runners.wandb_report: the NLL decomposition, the size-grid copula and the rendering, on fake runs (no network)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from eval.runners.wandb_report import (
    VAL_KEYS,
    RunData,
    _sort_value,
    decompose,
    fetch_run,
    gap_key,
    grid_copula,
    marginal_setup,
    render,
    summarize_run,
)


def _val_row(step: int, full: float, marginal: float, copula_exact: float) -> dict[str, float]:
    return {
        "_step": step,
        VAL_KEYS["full"]: full,
        VAL_KEYS["marginal"]: marginal,
        VAL_KEYS["copula"]: full - marginal,
        VAL_KEYS["copula_exact"]: copula_exact,
        VAL_KEYS["oracle_full"]: -0.014,
        VAL_KEYS["headroom"]: 0.104,
    }


HEADROOM = {(10, 100): 0.5, (10, 1000): 0.8, (100, 100): 0.04, (100, 1000): 0.35}


def _grid_row(step: int, copula: dict[tuple[int, int], float]) -> dict[str, float]:
    """A size-grid row whose cells hold the given exact-z copula NLL (gap = copula + headroom)."""
    return {"_step": step, **{gap_key(*pn): c + HEADROOM[pn] for pn, c in copula.items()}}


def _run(label: str, full: float, setup: str = "z_train_source=tabicl") -> RunData:
    return RunData(
        label=label,
        run_id=label.lower(),
        state="finished",
        marginal_setup=setup,
        val_rows=[
            _val_row(0, 6.0, 0.8, 5.9),
            _val_row(5000, full - 0.01, 0.8, -0.004),
            _val_row(10000, full, 0.8, -0.003),
        ],
        headroom=HEADROOM,
        grid_rows=[
            _grid_row(0, dict.fromkeys(HEADROOM, 5.0)),
            _grid_row(10000, {(10, 100): -0.03, (10, 1000): -0.14, (100, 100): 0.005, (100, 1000): -0.03}),
        ],
    )


def test_decompose_splits_run_and_oracle_into_marginal_plus_copula() -> None:
    d = decompose(_val_row(7, full=0.768, marginal=0.785, copula_exact=-0.003))
    assert d["step"] == 7
    assert d["copula"] == pytest.approx(-0.017)
    assert d["oracle_copula"] == pytest.approx(-0.104)
    assert d["oracle_marginal"] == pytest.approx(0.090)
    assert d["excess"] == pytest.approx(d["excess_marginal"] + d["excess_copula"])
    assert d["excess_marginal"] == pytest.approx(0.785 - 0.090)


def test_grid_copula_is_gap_minus_headroom_with_per_P_and_oracle_means() -> None:
    g = grid_copula(_grid_row(3, {(10, 100): -0.03, (10, 1000): -0.14, (100, 100): 0.0, (100, 1000): -0.03}), HEADROOM)
    assert g["cells"]["P10_N1000"] == pytest.approx(-0.14)
    assert g["per_P"][10] == pytest.approx(-0.085)
    assert g["oracle_per_P"][100] == pytest.approx(-(0.04 + 0.35) / 2)
    assert g["mean"] == pytest.approx(-0.05)
    assert g["oracle_mean"] == pytest.approx(-(0.5 + 0.8 + 0.04 + 0.35) / 4)
    assert g["captured"] == pytest.approx(g["mean"] / g["oracle_mean"])
    assert g["per_N"][1000] == pytest.approx(-0.085)
    assert g["oracle_per_N"][100] == pytest.approx(-(0.5 + 0.04) / 2)
    assert g["oracle_cells"]["P100_N1000"] == pytest.approx(-0.35)
    assert grid_copula({"_step": 1}, HEADROOM) == {}


def test_summarize_run_reports_last_best_and_grid_endpoints() -> None:
    rec = summarize_run(_run("A", 0.70))
    assert rec is not None
    assert rec["last"]["step"] == 10000
    assert rec["best_full"]["step"] == 5000
    assert rec["best_copula_exact"]["step"] == 5000
    assert rec["grid_first"]["mean"] == pytest.approx(5.0)
    assert rec["grid_last"]["step"] == 10000
    empty = RunData("B", "b", "running", "", val_rows=[{"_step": 0}])
    assert summarize_run(empty) is None


def test_render_groups_by_validation_set_and_lists_marginal_setups() -> None:
    records = [r for r in (summarize_run(_run("A", 0.70)), summarize_run(_run("B", 0.65, "x"))) if r]
    text = render(records)
    assert text.count("## Validation set") == 1
    assert "**+0.7000**" in text and "**+0.6500**" in text
    assert "## Size grid" in text and "**oracle**" in text
    assert "## Size grid by query size" in text
    assert "- B (b, finished): x" in text


def test_marginal_setup_names_the_marginal_and_the_resume_point() -> None:
    cfg = {
        "data": {"z_train_source": "kumo_small", "z_train_marginal_ckpt": "a/b/step_1.pt", "P_min": 10, "P_max": 1000},
        "training": {"resume_ckpt": "x/F_nano_kumo_A/step_1000000.pt"},
    }
    s = marginal_setup(cfg)
    assert "marginal_ckpt=step_1.pt" in s and "P=[10,1000]" in s
    assert "resumed from F_nano_kumo_A/step_1000000.pt" in s
    assert "pit_ckpt=ckpt.pt" in marginal_setup({"tabicl": {"pit_ckpt": "c/ckpt.pt"}})
    assert math.isnan(decompose({})["full"])


OLD_ONLY = (VAL_KEYS["copula_exact"], VAL_KEYS["headroom"])


def _new_run(label: str, full: float, oracle_full: float | None = -0.014) -> RunData:
    """A run logged after the analytic-z diagnostics were removed: no copula_exact, no headroom."""
    rows = []
    for step, f in ((0, 6.0), (10000, full)):
        row = {k: v for k, v in _val_row(step, f, 0.8, 0.0).items() if k not in OLD_ONLY}
        if oracle_full is None:
            row.pop(VAL_KEYS["oracle_full"])
        rows.append(row)
    return RunData(
        label,
        label.lower(),
        "finished",
        "z_train_source=tabicl",
        val_rows=rows,
        headroom=HEADROOM,
        grid_rows=[_grid_row(10000, dict.fromkeys(HEADROOM, -0.01))],
    )


def test_decompose_of_a_new_run_row_has_nan_for_the_old_only_fields_and_a_gap_to_oracle() -> None:
    d = decompose({k: v for k, v in _val_row(3, 0.5, 0.6, 0.0).items() if k not in OLD_ONLY})
    assert d["gap_oracle"] == pytest.approx(0.5 + 0.014)
    for key in ("copula_exact", "headroom", "oracle_copula", "oracle_marginal", "excess_marginal", "excess_copula"):
        assert math.isnan(d[key]), key
    full = decompose(_val_row(3, 0.5, 0.6, 0.0))  # old run: everything finite
    assert all(math.isfinite(v) for v in full.values())
    assert full["gap_oracle"] == pytest.approx(full["excess"])


def test_new_run_summary_and_render_omit_the_old_only_columns() -> None:
    rec = summarize_run(_new_run("N", 0.7))
    assert rec is not None
    assert rec["best_copula_exact"] is None
    text = render([rec])
    assert "gap to oracle" in text and "+0.7140" in text  # 0.7 - (-0.014)
    assert "copula exact z" not in text and "excess: marg." not in text
    assert "## Validation set with oracle limit -0.0140" in text
    assert "## Size grid" in text  # the grid still comes from the summary headroom keys


def test_old_and_new_runs_render_together_and_old_columns_stay_available() -> None:
    old, new = summarize_run(_run("OLD", 0.70)), summarize_run(_new_run("NEW", 0.65))
    assert old is not None and new is not None
    text = render([old, new])
    assert "copula exact z" in text and "excess: marg." in text
    assert "NEW" in text and "OLD" in text


def test_run_without_an_oracle_limit_renders_without_a_gap() -> None:
    rec = summarize_run(_new_run("X", 0.7, oracle_full=None))
    assert rec is not None
    text = render([rec])
    assert "## Runs without an oracle limit" in text


def test_sort_on_a_missing_field_puts_the_run_last_without_raising() -> None:
    old, new = summarize_run(_run("OLD", 0.70)), summarize_run(_new_run("NEW", 0.65))
    assert old is not None and new is not None
    assert math.isfinite(_sort_value(old, "copula_exact"))
    assert _sort_value(new, "copula_exact") == math.inf
    assert _sort_value(new, "excess_copula") == math.inf
    assert _sort_value(new, "no_such_field") == math.inf
    assert _sort_value(new, "gap_oracle") == pytest.approx(0.664)
    no_grid = {**new, "grid_last": {}}
    assert _sort_value(no_grid, "grid") == math.inf
    ordered = sorted([old, new], key=lambda r: _sort_value(r, "copula_exact"))
    assert [r["label"] for r in ordered] == ["OLD", "NEW"]


class _FakeRun:
    """A wandb run whose scan_history, like wandb's, returns only the rows that hold every requested key."""

    def __init__(self, rows: list[dict[str, Any]], summary: dict[str, float]) -> None:
        self._rows = rows
        self.summary = summary
        self.config: dict[str, Any] = {}
        self.id = "fake"
        self.name = "fake"
        self.state = "finished"

    def scan_history(self, keys: list[str]) -> list[dict[str, Any]]:
        return [{k: row.get(k) for k in keys} for row in self._rows if all(row.get(k) is not None for k in keys)]


def test_fetch_run_keeps_the_rows_of_a_run_that_lacks_the_old_only_keys() -> None:
    rows = [{k: v for k, v in _val_row(s, 0.7 - s * 1e-5, 0.8, 0.0).items() if k not in OLD_ONLY} for s in (0, 1000)]
    summary = {f"val/size_fit/P{P}_N{N}/copula_headroom": h for (P, N), h in HEADROOM.items()}
    data = fetch_run(_FakeRun(rows, summary))
    assert [r["_step"] for r in data.val_rows] == [0, 1000]
    assert data.headroom == HEADROOM
    assert summarize_run(data) is not None
    old_rows = [_val_row(s, 0.7, 0.8, -0.003) for s in (0, 1000)]
    old = fetch_run(_FakeRun(old_rows, summary))
    assert all(VAL_KEYS["copula_exact"] in r for r in old.val_rows)
