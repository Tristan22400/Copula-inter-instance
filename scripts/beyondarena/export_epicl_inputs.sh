#!/bin/bash
# Export the BeyondArena tables for EpICL (scripts/beyondarena/export_epicl_inputs.py) in the tabarena venv.
#
#     oarsub -l gpu=1,walltime=3:00:00 "./scripts/beyondarena/export_epicl_inputs.sh [shard] [key=value ...]"
#
# Semantic text features are computed on the fly with the encoder of TabArena's default embedding (HF hub), so the
# job needs the hub and, for speed, a GPU.
#
#OAR -n beyondarena-export-tables
#OAR -l gpu=1,walltime=3:00:00
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SHARD="${1:-paper_protocol}"
shift $(( $# >= 1 ? 1 : 0 ))
# shellcheck disable=SC1091
source scripts/_env.sh
configure_cuda_devices beyondarena-export
deactivate
TABARENA_VENV="${TABARENA_VENV:-$HOME/thoth_storage/tabarena-env/.venv}"
# shellcheck disable=SC1091
source "$TABARENA_VENV/bin/activate"
export PYTHONPATH="$PWD/scripts/beyondarena"
export PYTHONNOUSERSITE=1
export HF_HOME="${HF_HOME:-$HOME/thoth_storage/hf_cache}"
DS="[$(grep -v '^#' "scripts/beyondarena/shards/$SHARD" | paste -sd,)]"
exec python scripts/beyondarena/export_epicl_inputs.py "datasets=$DS" "$@"
