#!/bin/bash
# Paper-protocol BeyondArena run of the Kumo L copula on a frozen checkpoint snapshot.
#     scripts/beyondarena/kumol_bench.sh <shard>      (KUMOL_CKPT overrides the snapshot)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export KUMOL_CKPT="${KUMOL_CKPT:-checkpoints/copula_nano/eval-snapshots/kumo_large_step45000.pt}"
exec ./scripts/beyondarena/paper_protocol.sh kumol-pre "$1"
