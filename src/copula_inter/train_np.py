"""Train a transformer neural-process baseline on the copula model's episode stream.

    python -m copula_inter.train_np neural_process.head=lowrank
    python -m copula_inter.train_np experiment=finetune_era5 np_training.init_ckpt=<ckpt>

Settings: conf/train_np.yaml. The loss is the joint NLL of the query targets per query
point, -log p(y_Q | C) / N, averaged over the batch: the quantity eval_checkpoint's
TOTAL table reports. Episodes come from training/setup.py::build_data_loaders, so the
prior, P/N ranges and feature transforms are the copula model's.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Iterator

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from copula_inter.config_path import config_dict, config_dir
from copula_inter.neural_process.checkpoint import save_np_checkpoint
from copula_inter.neural_process.model import NPConfig, TransformerNP, np_log_prob
from copula_inter.rng import resolve_device, seed_everything
from copula_inter.training.setup import build_data_loaders

__all__ = ["main", "np_batch_loss", "shuffle_targets"]


def shuffle_targets(
    batch: dict[str, torch.Tensor], generator: torch.Generator | None = None
) -> dict[str, torch.Tensor]:
    """Randomly reorder each episode's valid query rows (padding stays last): the chain order of ar_spline."""
    mask = batch["test_mask"]
    keys = torch.rand(mask.shape, generator=generator, device=mask.device)
    keys = torch.where(mask, keys, torch.full_like(keys, 2.0))
    order = keys.argsort(dim=-1)
    out = dict(batch)
    out["x_test"] = batch["x_test"].gather(1, order.unsqueeze(-1).expand_as(batch["x_test"]))
    out["y_test"] = batch["y_test"].gather(1, order)
    out["test_mask"] = mask.gather(1, order)
    return out


def np_batch_loss(model: TransformerNP, batch: dict[str, torch.Tensor], amp: bool) -> tuple[torch.Tensor, int]:
    """Mean over episodes of -log p(y_Q | C) / N, and the number of finite episodes it averages."""
    device = next(model.parameters()).device
    use_amp = amp and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        lp = np_log_prob(
            model,
            batch["x_train"],
            batch["y_train"],
            batch["train_mask"],
            batch["x_test"],
            batch["y_test"],
            batch["test_mask"],
            marginal_split=False,
        )
    per_point = -lp["total"] / lp["n"].clamp_min(1.0)
    finite = torch.isfinite(per_point) & (lp["n"] > 0)
    if not bool(finite.any()):
        return per_point.sum() * float("nan"), 0
    return per_point[finite].mean(), int(finite.sum())


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    keys = ("x_train", "y_train", "train_mask", "x_test", "y_test", "test_mask")
    return {k: batch[k].to(device, non_blocking=True) for k in keys}


def _lr_lambda(step: int, warmup: int, total: int, min_frac: float) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def _validate(model: TransformerNP, val_batches: Any, device: torch.device, amp: bool) -> float:
    """Mean per-point joint NLL over the fixed validation episodes."""
    model.eval()
    tot, n = 0.0, 0
    for batch in val_batches:
        b = _to_device(batch, device)
        if model.cfg.head == "ar_spline":
            b = shuffle_targets(b, torch.Generator(device=device).manual_seed(0))
        loss, k = np_batch_loss(model, b, amp)
        if k:
            tot += float(loss) * k
            n += k
    model.train()
    return tot / max(1, n)


def _infinite(loader: Any, started: Iterator[Any] | None) -> Iterator[Any]:
    it = started if started is not None else iter(loader)
    while True:
        try:
            yield next(it)
        except StopIteration:
            it = iter(loader)


@hydra.main(config_path=config_dir(__file__), config_name="train_np", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train one TransformerNP head (conf/train_np.yaml)."""
    nt = cfg.np_training
    t = cfg.training
    seed_everything(int(cfg.seed))
    device = torch.device(resolve_device(str(nt.device)))
    npc = NPConfig(**OmegaConf.to_container(cfg.neural_process, resolve=True))  # type: ignore[arg-type]
    model = TransformerNP(npc).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_np] head={npc.head} params={n_params / 1e6:.2f}M device={device}")

    decay = [p for n_, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n_, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": float(nt.weight_decay)}, {"params": no_decay, "weight_decay": 0.0}],
        lr=float(nt.lr),
        betas=(0.9, 0.98),
    )
    steps = int(nt.steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _lr_lambda(s, int(nt.warmup_steps), steps, float(nt.min_lr_frac))
    )
    start = 0
    if nt.resume_ckpt:
        blob = torch.load(str(nt.resume_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
        optimizer.load_state_dict(blob["optimizer"])
        scheduler.load_state_dict(blob["scheduler"])
        start = int(blob["step"])
        print(f"[train_np] resumed {nt.resume_ckpt} at step {start}")
    elif nt.init_ckpt:
        blob = torch.load(str(nt.init_ckpt), map_location=device, weights_only=False)
        if NPConfig(**blob["np_config"]) != npc:
            raise ValueError(f"init_ckpt architecture {blob['np_config']} differs from neural_process {npc}")
        model.load_state_dict(blob["state_dict"])
        print(f"[train_np] initialized from {nt.init_ckpt}")

    live_generation = bool(t.get("live_generation", False))
    live_source = str(t.get("live_source", "gp"))
    data = build_data_loaders(cfg, device.type, live_generation, live_source, t)
    train_iter = _infinite(data.train_loader, data.train_iter)
    val_batches = list(data.val_loader)

    ckpt_dir = str(t.ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    cfg_blob = config_dict(cfg)
    import wandb

    name = cfg.wandb.get("name", None) or os.path.basename(os.path.normpath(ckpt_dir))
    wandb.init(
        project=str(cfg.wandb.project),
        entity=cfg.wandb.entity if cfg.wandb.entity else None,
        name=str(name),
        config={**cfg_blob, "n_params": n_params},
    )

    amp = bool(nt.amp)
    model.train()
    t0 = time.time()
    data_time = 0.0
    run_loss, run_n = 0.0, 0
    for step in range(start, steps):
        td = time.time()
        batch = _to_device(next(train_iter), device)
        data_time += time.time() - td
        if npc.head == "ar_spline":
            batch = shuffle_targets(batch)
        loss, k = np_batch_loss(model, batch, amp)
        if k == 0 or not torch.isfinite(loss):
            print(f"[train_np] step {step}: non-finite loss, batch skipped")
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            continue
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(nt.clip_grad_norm))
        optimizer.step()
        scheduler.step()
        run_loss += float(loss.detach())
        run_n += 1
        if (step + 1) % int(nt.log_every) == 0:
            el = time.time() - t0
            msg = {
                "train/nll": run_loss / max(1, run_n),
                "train/grad_norm": float(gnorm),
                "train/lr": scheduler.get_last_lr()[0],
                "perf/step_s": el / int(nt.log_every),
                "perf/data_s": data_time / int(nt.log_every),
            }
            print(
                f"[train_np] step {step + 1}/{steps} nll={msg['train/nll']:.4f} gn={msg['train/grad_norm']:.2f} "
                f"lr={msg['train/lr']:.2e} {msg['perf/step_s'] * 1e3:.0f} ms/step (data {msg['perf/data_s'] * 1e3:.0f})",
                flush=True,
            )
            wandb.log(msg, step=step + 1)
            run_loss, run_n, t0, data_time = 0.0, 0, time.time(), 0.0
        if (step + 1) % int(nt.val_every) == 0 or step + 1 == steps:
            v = _validate(model, val_batches, device, amp)
            print(f"[train_np] step {step + 1} val/nll={v:.4f}", flush=True)
            wandb.log({"val/nll": v}, step=step + 1)
        if (step + 1) % int(nt.save_every) == 0 or step + 1 == steps:
            path = os.path.join(ckpt_dir, f"step_{step + 1:07d}.pt")
            save_np_checkpoint(path, model, step + 1, optimizer, scheduler, cfg_blob)
            print(f"[train_np] saved {path}", flush=True)
    wandb.finish()


if __name__ == "__main__":
    main()
