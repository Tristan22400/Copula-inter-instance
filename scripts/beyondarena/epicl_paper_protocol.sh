#!/bin/bash
# EpICL on BeyondArena under the paper's protocol (epicl_paper_protocol.py), one GPU.
#
#     oarsub -l gpu=1,walltime=12:00:00 "./scripts/beyondarena/epicl_paper_protocol.sh [shard] [key=value ...]"
#
#OAR -n beyondarena-epicl
#OAR -l gpu=1,walltime=12:00:00
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SHARD="${1:-paper_protocol}"
shift $(( $# >= 1 ? 1 : 0 ))
source scripts/_env.sh
export HF_HOME="${HF_HOME:-$HOME/thoth_storage/hf_cache}"
DS="[$(grep -v '^#' "scripts/beyondarena/shards/$SHARD" | paste -sd,)]"
exec python scripts/beyondarena/epicl_paper_protocol.py "datasets=$DS" "$@"
