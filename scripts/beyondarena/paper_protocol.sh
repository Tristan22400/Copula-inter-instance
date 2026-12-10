#!/bin/bash
# EpICL-paper protocol (arXiv 2612.04473 sec. 4.1) for one copula model on BeyondArena:
# repeat 0 of the official splits, test fold scored in blocks of at most 1K queries, one joint NLL per block.
#
#     oarsub -l gpu=1,walltime=12:00:00 "./scripts/beyondarena/paper_protocol.sh <model> [shard] [key=value ...]"
#
# Results: results/beyondarena/joint/paper-protocol/<model>/. A dataset that fails is logged and skipped.
# Differences from the paper: copula context is 1,000 rows (marginal context at most 50k), grouped tasks
# use one group per block (capped at 1K rows) instead of arbitrary chunks.
#OAR -n beyondarena-paper-protocol
#OAR -l gpu=1,walltime=12:00:00
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
MODEL="$1"
SHARD="${2:-paper_protocol}"
shift $(( $# >= 2 ? 2 : 1 ))
source scripts/_env.sh
failed=()
while read -r ds; do
    [[ -z "$ds" || "$ds" == \#* ]] && continue
    splits=$(python -c "import json,sys; m=json.load(open('data/beyondarena/$ds/meta.json')); print('[' + ','.join(f'r{r}_f{f}' for r,f in m['splits'] if r==0) + ']')")
    echo "=== $ds $MODEL splits=$splits"
    TAG=paper-protocol ./scripts/beyondarena/joint.sh "$ds" "$MODEL" "splits=$splits" \
        block_size=1000 block_max=1000 max_blocks=100000 "block_sweep=[]" "$@" || failed+=("$ds")
done < "scripts/beyondarena/shards/$SHARD"
if (( ${#failed[@]} )); then echo "FAILED: ${failed[*]}" >&2; exit 1; fi
