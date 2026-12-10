#!/bin/bash
#OAR -n KumoPrior_Generate
#OAR -l gpu=1,walltime=48:00:00
#OAR -O logs/kumo_prior_%jobid%.out
#OAR -E logs/kumo_prior_%jobid%.err
#
# Tables of NVIDIA's Kumo Tabular prior (sdm.prior, vendored recipe in
# src/copula_inter/data/kumo_prior.py), no learned PIT (z is the analytic placeholder, to be
# replaced by a repit_dataset overlay). Usage:
#     scripts/generate_kumo_prior.sh <gp|iid> <worker_offset> [overrides]
# gp:  Kumo tables + GP residual, like the TabICLv2 SCM residual preset (data/kumoprior_gp)
# iid: Kumo tables alone, rows i.i.d. given the graph (data/kumoprior_iid)
# Every job of one variant must pass the same overrides (manifest digest). Jobs share the
# dataset through worker ids offset..offset+5 of KUMO_TOTAL_WORKERS (default 24 = 4 jobs).
# Needs sdm >= 0.3 in .sdm030/ (pip's `kumo` extra pins < 0.3): unzip the wheel there.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
variant="$1"; offset="$2"; shift 2
case "$variant" in
    gp) extra=() ;;
    iid) extra=(data.scm_residual.lambda_p0=1.0 data.scm_residual.lambda_p1=0.0
                data.scm_residual.min_copula_information=null) ;;
    *) echo "variant must be gp or iid" >&2; exit 2 ;;
esac
export PYTHONPATH="$PWD/.sdm030${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export GEN_WORKERS=6 GEN_WORKER_OFFSET="$offset" GEN_TOTAL_WORKERS="${KUMO_TOTAL_WORKERS:-24}"
exec ./scripts/generate_dataset.sh experiment=scm_residual data.z_train_source=analytic \
    data.scm_residual.allow_analytic_pit=true data.scm_residual.prior_type=kumo_scm \
    data.n_tasks=2000000 "${extra[@]}" data.dataset_dir="./data/kumoprior_$variant" "$@"
