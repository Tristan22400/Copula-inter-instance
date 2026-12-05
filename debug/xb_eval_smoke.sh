#!/bin/bash
# Scratch smoke test of eval_checkpoint with the extra baselines (extra-baselines task).
set -euo pipefail
source scripts/_env.sh >/dev/null
OUT=/tmp/xb_eval
mkdir -p $OUT
python -m eval.runners.eval_checkpoint ckpt=copula-nano-finetune-marginal-float32 \
    config=conf/eval_varshape_rbf.yaml n_episodes=${N_EP:-2} device=cpu selection.min_test_points=16 \
    marginal.tabicl_ckpt=checkpoints/marginal/ablations/marginal_finetune_era5_run1/step_0177600_final.pt \
    baselines.gp_mean=linear baselines.workers=8 \
    'baselines.extra=[kriging_reml,warped_gp,tprocess,gp_bayes_is]' \
    'neural_process.ckpts=["gnp=/tmp/xb_np_smoke_lowrank/step_0000020.pt","tnpa=/tmp/xb_np_smoke_ar_spline/step_0000020.pt"]' \
    baselines.cache=$OUT/bc.pt output.results_cache=$OUT/res.json output.out_dir=$OUT \
    hydra.run.dir=$OUT/hydra "$@"
