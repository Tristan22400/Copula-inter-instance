#!/bin/bash
# Copy a sharded dataset with a uniform random context/query split (copula_inter.resplit_dataset),
# RESPLIT_WORKERS processes in parallel on this node (CPU only). Usage, e.g.:
#     scripts/resplit_dataset.sh data.repit_source_dir=./data/kumoprior_gp/pit data.resplit_out_dir=./data/kumoprior_gp_rand
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
W="${RESPLIT_WORKERS:-12}"
export OMP_NUM_THREADS=1
pids=()
for ((i = 1; i < W; i++)); do
    python -m copula_inter.resplit_dataset worker_id=$i num_workers=$W "$@" &
    pids+=($!)
done
python -m copula_inter.resplit_dataset worker_id=0 num_workers=$W "$@"
for pid in "${pids[@]}"; do wait "$pid"; done
# worker 0 wrote meta.pt before the others finished: refresh it now every shard exists
python -m copula_inter.resplit_dataset worker_id=0 num_workers=$W "$@"
