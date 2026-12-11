#!/bin/bash
#OAR -n era5-nano
#OAR -l gpu=1,walltime=12:00:00
# Copula checkpoint on the standard ERA5 protocol of scripts/eval_extra_baselines.sh (500 g24 episodes, cached
# classical baselines read-only), with the pretrained TabICL marginal (the checkpoints were trained on its PIT) as z_train source.
#     ERA5_NAME=<folder> NANO_CKPT=<ckpt> scripts/eval_era5_nano.sh [extra Hydra overrides]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" PYTHONUNBUFFERED=1
MAIN="${COPULA_MAIN:-$(cd "$(git rev-parse --git-common-dir)/.." && pwd)}"
OUT="$MAIN/eval/results/extra-baselines/$ERA5_NAME"
SRC="$MAIN/eval/results/tabiclv2_prior_era5/ft-tabicl-25k"
mkdir -p "$OUT"
python -m eval.runners.eval_checkpoint era5.enabled=true "era5.corpus_dir=$MAIN/eval/data/cache/era5_global_val" \
    "ckpt=$NANO_CKPT" marginal.z_train_source=tabicl \
    n_episodes=500 seed=42 episode_offset=0 era5.grid_size=24 era5.n_context=30 era5.standardize_y=true \
    baselines.gp_predict=posterior baselines.gp_mean=constant baselines.laplace=true \
    "baselines.cache=$SRC/baseline_cache.pt" baselines.cache_readonly=true \
    "output.results_cache=$OUT/results.json" "output.out_dir=$OUT" \
    "output.dump_episodes=$OUT/episodes.json" "hydra.run.dir=$OUT/hydra" "$@"
