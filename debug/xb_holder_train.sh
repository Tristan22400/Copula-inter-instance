#!/bin/bash
# Scratch (extra-baselines task): start two NP trainings side by side inside the vercors13 holder
# job (2 GPUs, 48 cores), one per GPU, detached so they outlive the oarsh session.
#     OAR_JOB_ID=<holder> oarsh <node> "cd <worktree> && ./debug/xb_holder_train.sh <headA> <headB> [overrides]"
set -euo pipefail
source scripts/_env.sh >/dev/null
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
A="$1"; B="$2"; shift 2
i=0
for h in "$A" "$B"; do
    CUDA_VISIBLE_DEVICES=$i setsid nohup python -m copula_inter.train_np neural_process.head="$h" \
        training.live_num_workers=22 wandb.name="np_${h}_gp" training.ckpt_dir="checkpoints/extra-baselines/np_${h}_gp" \
        hydra.run.dir="outputs/xb_np_${h}_gp" "$@" > "logs/g5k/xb-np-${h}-holder.out" 2>&1 < /dev/null &
    i=$((i + 1))
done
sleep 5
echo "started $A on GPU 0 and $B on GPU 1"
