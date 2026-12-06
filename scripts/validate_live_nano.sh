#!/bin/bash
#OAR -n CopulaLiveNano_Validate
#OAR -l gpu=1,walltime=1:00:00
#OAR -O logs/validate_live_nano_%jobid%.out
#OAR -E logs/validate_live_nano_%jobid%.err
#OAR -q p1
#
# Smoke-test training.live_generation=true against the nano model preset
# (conf/model/copula_nano.yaml). It runs a handful of steps with a small episode
# size, so it validates that on-the-fly generation + training + the live-mode
# validation batch (build_fixed_live_val_batches) all run end to end -- it is
# not a convergence/quality check.
#
# Submit with:
#     mkdir -p logs
#     oarsub -S ./scripts/validate_live_nano.sh
#
# Override the step count, e.g.:
#     VALIDATE_STEPS=100 oarsub -S ./scripts/validate_live_nano.sh

set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# Keep the smoke test out of the real wandb project history.
export WANDB_MODE="${WANDB_MODE:-offline}"

VALIDATE_STEPS="${VALIDATE_STEPS:-40}"
VALIDATE_VAL_EVERY="${VALIDATE_VAL_EVERY:-20}"
JOB_TAG="${OAR_JOB_ID:-$$}"

mkdir -p logs

echo "[$(date +%H:%M:%S)] OAR job ${OAR_JOB_ID:-local} — host: $(hostname)"
echo "[$(date +%H:%M:%S)] GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none')"
out="logs/validate_live_nano_${JOB_TAG}.out"
err="logs/validate_live_nano_${JOB_TAG}.err"
echo "[$(date +%H:%M:%S)] Validating live_generation for model=copula_nano (log: $out)"
if python -m copula_inter.train model=copula_nano \
    training.live_generation=true \
    data.P_min=8 data.P_max=64 data.N_min=4 data.N_max=32 \
    training.steps="$VALIDATE_STEPS" \
    training.warmup_steps=5 \
    training.log_every=10 \
    training.val_every="$VALIDATE_VAL_EVERY" \
    training.val_episodes=32 \
    training.save_every=1000000 \
    training.live_num_workers=4 \
    training.ckpt_dir="./checkpoints/validate_live_nano/${JOB_TAG}" \
    wandb.project=copula-inter-smoke \
    > "$out" 2> "$err"; then
    echo "[$(date +%H:%M:%S)] PASS"
else
    echo "[$(date +%H:%M:%S)] FAIL (see $err)"
    exit 1
fi
