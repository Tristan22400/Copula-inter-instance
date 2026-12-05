"""The eval runners' Hydra configs compose, reject argparse flags, and every documented command still composes."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

import hydra
import pytest
import torch
from hydra.core.global_hydra import GlobalHydra

from copula_inter.config_path import config_dir
from copula_inter.training.setup import prepare_training_inputs
from eval.runners.autoregressive_baseline_eval import AutoregressiveBaselineSpec
from eval.runners.beyondarena_joint_eval import BeyondArenaJointSpec
from eval.runners.beyondarena_report import BeyondArenaReportSpec
from eval.runners.ctr23_full_eval import Ctr23FullEvalSpec
from eval.runners.eeg_gp_baselines import EegGpBaselinesSpec
from eval.runners.eeg_joint_eval import EegJointEvalSpec
from eval.runners.era5_calibration_eval import Era5CalibrationSpec
from eval.runners.eval_args import EvalSpec
from eval.runners.gp_wellspecified_diag import GpDiagSpec
from eval.runners.grid_score import GridScoreSpec
from eval.runners.hydra_cli import compose_spec, reject_argparse_flags
from eval.runners.marginal_calibration_eval import MarginalCalibrationSpec
from eval.runners.paired_compare import PairedCompareSpec
from eval.runners.real_audit import RealAuditSpec
from eval.runners.real_calibration_gate import RealCalibrationGateSpec
from eval.runners.risk_bo import RiskBOSpec
from eval.runners.risk_bo_compare import CompareSpec
from eval.runners.run_benchmarks import BenchmarkSpec
from eval.runners.sdwpf_audit import SdwpfAuditSpec
from eval.runners.spatial_correlation_eval import (
    AllSpec,
    DiagnoseSpec,
    SpatialSpec,
    _checkpoint_tokens,
    validate_spatial_spec,
)
from eval.runners.summarize_results_cache import SummarizeSpec
from eval.runners.wandb_report import WandbReportSpec

REPO = Path(__file__).resolve().parents[1]

# Runner module name -> its schema. Required keys get a placeholder so the defaults compose.
RUNNERS: dict[str, tuple[type, list[str]]] = {
    "eval_checkpoint": (EvalSpec, ["ckpt=x.pt"]),
    "spatial_correlation_eval": (SpatialSpec, []),
    "run_benchmarks": (BenchmarkSpec, []),
    "marginal_calibration_eval": (MarginalCalibrationSpec, []),
    "era5_calibration_eval": (Era5CalibrationSpec, []),
    "autoregressive_baseline_eval": (AutoregressiveBaselineSpec, []),
    "summarize_results_cache": (SummarizeSpec, ["caches=[a.json]"]),
    "paired_compare": (PairedCompareSpec, ["a=a.json"]),
    "gp_wellspecified_diag": (GpDiagSpec, []),
    "real_audit": (RealAuditSpec, ["real.dataset=kaust"]),
    "real_calibration_gate": (RealCalibrationGateSpec, ["dumps=[a.json]"]),
    "sdwpf_audit": (SdwpfAuditSpec, []),
    "ctr23_full_eval": (Ctr23FullEvalSpec, ["data_id=44957", "out_json=o.json"]),
    "wandb_report": (WandbReportSpec, []),
    "eeg_joint_eval": (EegJointEvalSpec, ["out_dir=o"]),
    "eeg_gp_baselines": (EegGpBaselinesSpec, ["out_dir=o"]),
    "beyondarena_joint_eval": (BeyondArenaJointSpec, ["dataset=d", "method=m", "out_dir=o"]),
    "beyondarena_report": (BeyondArenaReportSpec, []),
    "risk_bo": (RiskBOSpec, []),
    "risk_bo_compare": (CompareSpec, []),
    "grid_score": (GridScoreSpec, ["grid_dir=g", "ckpts=[a.pt]"]),
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_runner_defaults_compose_into_their_schema(name: str) -> None:
    schema, required = RUNNERS[name]
    assert isinstance(compose_spec(name, schema, required), schema)


def test_eval_spec_overrides_reach_nested_groups() -> None:
    spec = compose_spec(
        "eval_checkpoint",
        EvalSpec,
        ["ckpt=x.pt", "era5.enabled=true", "era5.grid_size=16", "autoregressive.order=natural", "baselines.cache=null"],
    )
    assert spec.era5.enabled and spec.era5.grid_size == 16
    assert spec.autoregressive.order == "natural"
    assert spec.baselines.cache is None


def test_real_dataset_defaults_compose_and_invalid_combinations_are_rejected() -> None:
    from eval.runners.eval_args import compose_eval_spec

    spec = compose_eval_spec(["ckpt=x.pt", "real.dataset=sdwpf"])
    assert spec.real.dataset == "sdwpf" and spec.real.sdwpf.n_context == 32 and spec.real.sdwpf.n_query == 64
    spec = compose_eval_spec(["ckpt=x.pt", "real.dataset=sdwpf", "real.sdwpf.features=f1b", "real.sdwpf.mask=block"])
    assert spec.real.sdwpf.features == "f1b"
    bad = {
        "real.dataset=nope": "real.dataset",
        "era5.enabled=true": "mutually exclusive",
        "dataset_dir=/tmp": "mutually exclusive",
        "live_generate=true": "mutually exclusive",
        "marginal.z_train_source=oracle": "no oracle marginal",
        "real.sdwpf.n_query=10": "min_test_points",
        "real.sdwpf.mask=dyadic_knn": "real.sdwpf.mask",
        "real.sdwpf.features=f2": "real.sdwpf.features",
        "real.sdwpf.regime=none": "real.sdwpf.regime",
        "real.sdwpf.direction_offset_deg=45": "direction_offset_deg",
    }
    for override, message in bad.items():
        extra = [] if override.startswith("real.dataset") else ["real.dataset=sdwpf"]
        if override == "marginal.z_train_source=oracle":
            extra.append("autoregressive.enabled=false")
        with pytest.raises(ValueError, match=message):
            compose_eval_spec(["ckpt=x.pt", *extra, override])


def test_spatial_command_group_selects_the_command_schema() -> None:
    assert isinstance(compose_spec("spatial_correlation_eval", SpatialSpec).command, AllSpec)
    spec = compose_spec(
        "spatial_correlation_eval", SpatialSpec, ["command=diagnose", "command.ckpt=[a,b:3]", "command.grid_size=8"]
    )
    assert isinstance(spec.command, DiagnoseSpec)
    assert _checkpoint_tokens(spec.command.ckpt) == ["a", "b:3"]
    assert _checkpoint_tokens("a, b") == ["a", "b"]
    spec.command.region = "atlantis"
    with pytest.raises(ValueError, match="command.region"):
        validate_spatial_spec(spec)


def test_argparse_flags_exit_with_the_replacement_key(capsys: pytest.CaptureFixture[str]) -> None:
    aliases = {"ar_order": "autoregressive.order", "no_baseline_cache": "baselines.cache=null"}
    argv = ["--era5_grid_size", "12", "--ar_order", "natural", "--no-autoregressive", "--no_baseline_cache", "--cfg"]
    with pytest.raises(SystemExit):
        reject_argparse_flags("eval_checkpoint", EvalSpec, argv, aliases)
    err = capsys.readouterr().err
    assert "--era5_grid_size: use era5.grid_size=<value>" in err
    assert "--ar_order: use autoregressive.order=<value>" in err
    assert "--no-autoregressive: use autoregressive.enabled=false" in err
    assert "--no_baseline_cache: use baselines.cache=null" in err
    assert "--cfg" not in err.split("not --flags.")[1].split("Every key")[0]
    reject_argparse_flags("eval_checkpoint", EvalSpec, ["ckpt=x", "--cfg", "job"], aliases)


def _compose_train(overrides: list[str]) -> Any:
    GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(config_dir=config_dir(__file__), version_base=None):
        return hydra.compose(config_name="config", overrides=overrides)


def test_finetune_era5_preset_requires_a_checkpoint() -> None:
    cfg = _compose_train(["experiment=finetune_era5"])
    assert cfg.training.live_source == "era5" and cfg.training.live_generation
    assert cfg.training.resume_required and cfg.training.resume_ckpt is None
    assert not _compose_train([]).training.resume_required
    with pytest.raises(ValueError, match="training.resume_ckpt is required"):
        prepare_training_inputs(cfg)


def test_scm_residual_prior_is_the_default_on_its_saved_dataset() -> None:
    cfg = _compose_train([])
    assert cfg == _compose_train(["experiment=scm_residual"])
    assert cfg.data.scm_residual.enabled and cfg.data.z_train_source == "tabicl"
    assert not cfg.training.live_generation
    assert cfg.training.dataset_dir.endswith("tabiclv2_logp_split4_filtered/pit")
    assert cfg.training.val_dataset_dir.endswith("tabiclv2_val_split4_filtered/pit")
    assert cfg.tabicl.pit_ckpt == "tabicl-regressor-v2-20260212.ckpt"
    gp = _compose_train(["experiment=gp"])
    assert not gp.data.scm_residual.enabled and gp.training.live_generation
    assert not _compose_train(["experiment=finetune_era5"]).data.scm_residual.enabled


def test_finetune_inputs_are_checked_before_startup(tmp_path: Path) -> None:
    checkpoint = tmp_path / "source.pt"
    # Resuming reads the checkpoint's model.y_train_input (absent here: a z_train-conditioned run).
    torch.save({"cfg": {"model": {}}, "step": 0}, checkpoint)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    cfg = _compose_train(
        [
            "experiment=finetune_era5",
            f"training.resume_ckpt={checkpoint}",
            f"era5_live.corpus_dir={corpus}",
        ]
    )
    with pytest.raises(FileNotFoundError, match="era5_live.corpus_dir is empty"):
        prepare_training_inputs(cfg)
    (corpus / "2022-01.nc").touch()
    assert prepare_training_inputs(cfg) == str(checkpoint)
    assert cfg.training.resume_ckpt == str(checkpoint)
    assert "era5-finetune-source-" in cfg.training.ckpt_dir


def _doc_files() -> list[Path]:
    """The Markdown docs and job scripts whose commands must keep working."""
    top = [REPO / name for name in ("README.md", "CONTRIBUTING.md", "CLAUDE.md", "AGENTS.md")]
    return (
        [p for p in top if p.is_file()] + sorted((REPO / "docs").glob("*.md")) + sorted((REPO / "scripts").glob("*.sh"))
    )


def _documented_commands() -> list[str]:
    """Every `python -m <module> ...` line in the docs and job scripts, continuation lines joined."""
    commands = []
    for path in _doc_files():
        text = re.sub(r"\\\n\s*", " ", path.read_text())
        for line in text.splitlines():
            line = line.strip().lstrip("#").strip()
            line = line.split("  #")[0].replace("python -u -m", "python -m")
            if re.match(r"python -m (eval\.runners|copula_inter\.train)\b", line):
                commands.append(line)
    return commands


def _overrides(command: str) -> tuple[str, list[str]]:
    command = re.sub(r"<[^>]*>", "x", command)
    tokens = shlex.split(command)
    module = tokens[2]
    rest = tokens[3:]
    assert not [t for t in rest if t.startswith("--") and t not in ("--cfg", "--resolve")], command
    return module, [t for t in rest if "=" in t and not t.startswith("-") and "$" not in t]


def test_documented_commands_compose() -> None:
    commands = _documented_commands()
    assert any("eval.runners.eval_checkpoint" in c for c in commands)
    for command in commands:
        module, overrides = _overrides(command)
        if module == "copula_inter.train":
            _compose_train(overrides)
            continue
        name = module.rsplit(".", 1)[1]
        schema, required = RUNNERS[name]
        keys = {o.split("=", 1)[0] for o in overrides}
        compose_spec(name, schema, [r for r in required if r.split("=", 1)[0] not in keys] + overrides)


def test_no_doc_invokes_a_runner_with_argparse_flags() -> None:
    pattern = re.compile(r"eval/runners/\w+\.py\s+--|copula_inter\.finetune_era5")
    for path in _doc_files():
        assert not pattern.search(path.read_text()), path


def test_run_benchmarks_tolerates_failed_episodes_by_default() -> None:
    """Pre-refactor run_benchmarks logged a failed episode and continued; one failure must not fail the run."""
    from eval.results import require_coverage

    spec = BenchmarkSpec()
    require_coverage(99, 100, 1 - spec.max_failed_fraction)  # must not raise
