#!/bin/bash
# Paper-protocol BeyondArena run of a Kumo-prior copula (checkpoints/<run>/step_<step>.pt, trained
# on the kumo_large marginal) on one shard of datasets. Results:
# results/beyondarena/joint/paper-protocol-<run>/kumol-pre/. EpICL-paper protocol (sec. 4.1): repeat 0 of the
# official splits, test blocks of <= 1K queries, marginal context <= 20K rows (p_marg), copula context 1K rows.
#     scripts/beyondarena/kumo_prior_bench.sh <run> <shard> [step, default 0025000]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN="$1"; SHARD="$2"; STEP="${3:-0025000}"
export KUMOL_CKPT="checkpoints/$RUN/step_$STEP.pt"
[ -f "$KUMOL_CKPT" ] || { echo "missing $KUMOL_CKPT" >&2; exit 2; }
source scripts/_env.sh
failed=()
while read -r ds; do
    [[ -z "$ds" || "$ds" == \#* ]] && continue
    splits=$(python -c "import json; m=json.load(open('data/beyondarena/$ds/meta.json')); print('[' + ','.join(f'r{r}_f{f}' for r,f in m['splits'] if r==0) + ']')")
    echo "=== $ds $RUN splits=$splits"
    TAG="paper-protocol-$RUN" ./scripts/beyondarena/joint.sh "$ds" kumol-pre "splits=$splits" \
        block_size=1000 block_max=1000 max_blocks=100000 "block_sweep=[]" p_marg=20000 || failed+=("$ds")
done < "scripts/beyondarena/shards/$SHARD"
if (( ${#failed[@]} )); then echo "FAILED: ${failed[*]}" >&2; exit 1; fi
