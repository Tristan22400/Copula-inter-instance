#!/bin/bash
#OAR -n KumoPrior_Repit
#OAR -l gpu=1,walltime=48:00:00
#OAR -O logs/kumo_repit_%jobid%.out
#OAR -E logs/kumo_repit_%jobid%.err
#
# Kumo Tabular large PIT overlay (name kumo_large) of the first 1600 shards (25k steps x 16 episodes = 1563) of a Kumo-prior dataset, query rows
# only (data.z_train_tabicl_k_folds=0: one batched forward per shard with the full context, z_train = 0;
# valid for model.y_train_input=replace). Episodes of one shard (one shape) are batched 64 at a time;
# the OOM retry halves that if needed.
#     scripts/repit_kumo_prior.sh <gp|iid> <worker_offset> [overrides]
# 2 workers per job, 4 jobs per dataset (REPIT_TOTAL_WORKERS=8).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
variant="$1"; offset="$2"; shift 2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export GEN_MODULE=copula_inter.repit_dataset
export GEN_WORKERS=2 GEN_WORKER_OFFSET="$offset" GEN_TOTAL_WORKERS="${REPIT_TOTAL_WORKERS:-8}"
exec ./scripts/generate_dataset.sh data.repit_source_dir="./data/kumoprior_$variant/pit" \
    data.repit_overlay=kumo_large data.z_train_source=kumo_large data.repit_max_shards=1600 \
    data.z_train_tabicl_k_folds=0 data.generate_chunk_size=64 \
    data.resume=true "$@"
