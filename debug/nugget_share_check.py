"""Compare the model's private variance D_i with the oracle's D*_i = sigma_n^2 / Sigma_post,ii.

For each episode and checkpoint: build the covnorm factor R = U U^T + diag(D), take D (model)
and D* (exact GP posterior of the noisy query values, noise on the diagonal), and report
the ratio D / D*, the nearest-neighbour correlation among queries, and the model's shared part.

Usage: python -m debug.nugget_share_check ckpt=<path> [n_episodes=40] [seed=0]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch

from copula_inter.config_path import compose_config, config_dir
from copula_inter.copula.model import build_copula
from copula_inter.data.gp_episodes import generate_gp_batch
from copula_inter.marginal.pit import _kernel_fn_from_task, gp_analytical_posterior
from inference.copula_inference import load_copula_model


def _nn_corr(R: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Correlation of each query with its nearest other query (feature space)."""
    d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    return R[np.arange(len(x)), d.argmin(1)]


def main(argv: list[str]) -> None:
    kv = dict(a.split("=", 1) for a in argv)
    ckpt, n_ep, seed = kv["ckpt"], int(kv.get("n_episodes", 40)), int(kv.get("seed", 0))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_copula_model(ckpt, device=device)
    cfg = compose_config(config_dir(__file__), "config")
    rows: list[dict[str, float]] = []
    for i in range(n_ep):
        cfg.seed = seed + i
        ep = generate_gp_batch(cfg, 1, device, return_kernel_metadata=True)[0]
        try:
            post = gp_analytical_posterior(ep)
        except Exception as exc:  # noqa: BLE001
            print(f"ep {i}: oracle unavailable ({exc})")
            continue
        _, nugget = _kernel_fn_from_task(ep)
        sig2 = post["Sigma_post"].diagonal().clamp_min(1e-12).cpu().numpy()
        d_star = np.minimum(nugget / sig2, 1.0)
        R_star = post["R_post"].cpu().numpy()
        batch = {
            "x_train": ep["x_norm_train"].to(device).unsqueeze(0),
            "x_test": ep["x_norm_test"].to(device).unsqueeze(0),
            "z_train": ep["z_train"].to(device).unsqueeze(0),
            "train_mask": torch.ones(1, ep["x_norm_train"].shape[0], dtype=torch.bool, device=device),
        }
        with torch.no_grad():
            out = model(batch)
            mix = build_copula(out, model.sigma_jitter)
        if mix.D.shape[1] != 1:
            raise SystemExit("mixture checkpoints (K>1) not supported")
        D = mix.D[0, 0].cpu().numpy()
        R = mix.correlation_summary()[0].cpu().numpy()
        x = ep["x_norm_test"].numpy()
        rows.append(
            {
                "P": ep["x_norm_train"].shape[0],
                "N": len(D),
                "D_model": float(np.median(D)),
                "D_star": float(np.median(d_star)),
                "log_ratio": float(np.median(np.log(D / d_star.clip(1e-8)))),
                "frac_D_gt_2Dstar": float((D > 2 * d_star).mean()),
                "corr_D_vs_Dstar": float(np.corrcoef(D, d_star)[0, 1]) if D.std() > 0 and d_star.std() > 0 else np.nan,
                "nn_corr_model": float(np.median(_nn_corr(R, x))),
                "nn_corr_oracle": float(np.median(_nn_corr(R_star, x))),
                "mean_abs_R_err": float(np.abs(R - R_star).mean()),
            }
        )
    keys = [k for k in rows[0] if k not in ("P", "N")]
    summary = {k: float(np.nanmedian([r[k] for r in rows])) for k in keys}
    summary["n_episodes"] = len(rows)
    print(json.dumps({"ckpt": ckpt, **summary}))


if __name__ == "__main__":
    main(sys.argv[1:])
