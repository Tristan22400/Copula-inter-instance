#!/bin/bash
# Scratch (extra-baselines task): resume NP trainings in the holder job, one per GPU, detached.
#     ./debug/xb_holder_resume.sh <step> <headA> [<headB>]
set -euo pipefail
source scripts/_env.sh >/dev/null
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
STEP="$1"; shift
i=0
for h in "$@"; do
    CUDA_VISIBLE_DEVICES=$i setsid nohup python -m copula_inter.train_np neural_process.head="$h" \
        training.live_num_workers=22 wandb.name="np_${h}_gp" training.ckpt_dir="checkpoints/extra-baselines/np_${h}_gp" \
        hydra.run.dir="outputs/xb_np_${h}_gp_r${STEP}" \
        np_training.resume_ckpt="checkpoints/extra-baselines/np_${h}_gp/step_$(printf %07d "$STEP").pt" \
        > "logs/g5k/xb-np-${h}-holder-r${STEP}.out" 2>&1 < /dev/null &
    i=$((i + 1))
done
sleep 5
echo "resumed $* from step $STEP"
