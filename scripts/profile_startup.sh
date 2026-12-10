#!/bin/bash
# Time the startup phases of a training run (scripts/profile_startup.py): same overrides as scripts/train.sh.
#
#OAR -n profile-startup
#OAR -l gpu=1,walltime=2:00:00
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
configure_cuda_devices profile_startup.sh
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
start_cuda_mps profile_startup.sh
python "$(dirname "${BASH_SOURCE[0]}")/profile_startup.py" "$@"
