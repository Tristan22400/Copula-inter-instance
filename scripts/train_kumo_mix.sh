#!/bin/bash
# Build the mixture view of two Kumo-prior datasets (scripts/kumo_mix_view.sh), then train on it.
#     scripts/train_kumo_mix.sh <A pit dir> <B pit dir> <out pit dir> <overlay> <K shards each> [train.sh overrides]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
A="$1"; B="$2"; OUT="$3"; OV="$4"; K="$5"; shift 5
scripts/kumo_mix_view.sh "$A" "$B" "$OUT" "$OV" "$K"
exec scripts/train.sh "$@"
