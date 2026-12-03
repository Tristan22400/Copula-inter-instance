#!/bin/bash
#OAR -n extra-baselines-eval
#OAR -l gpu=1,walltime=24:00:00
#OAR -O logs/eval_extra_%jobid%.out
#OAR -E logs/eval_extra_%jobid%.err
#
# Score the statistical and neural-process baselines (baselines.extra, neural_process.ckpts,
# both "auto" by default) on one of the standard eval_checkpoint protocols. The classical
# baseline cache is read WITHOUT being written (baselines.cache_readonly); the per-method and
# per-NP caches live beside it, so every later eval of the protocol reuses them. The scored
# results go under eval/results/extra-baselines/<protocol>/ of the main checkout.
#
#     ./scripts/eval_extra_baselines.sh <protocol> [extra Hydra overrides]
#
# protocol: varshape_rbf | varshape_matern32 | varshape_rational_quadratic | varshape_systematic
#           (eval/results/gp_posterior_full_linear/<protocol>, 500 GP-prior episodes)
#           era5 (eval/results/tabiclv2_prior_era5/ft-tabicl-25k, 500 ERA5 g24 episodes)
# Default rows: every statistical method cached beside the protocol's cache and every registered
# NP of its domain; pass 'baselines.extra=[kriging_reml,...]' to fit a method there for the first time.

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1

PROTOCOL="${1:?protocol}"
shift
# Caches, corpora and results are untracked files of the main checkout; resolve it from a worktree too.
MAIN="${COPULA_MAIN:-$(cd "$(git rev-parse --git-common-dir)/.." && pwd)}"
OUT="$MAIN/eval/results/extra-baselines/${OUT_TAG:-$PROTOCOL}"
mkdir -p "$OUT"
MARGINAL=checkpoints/marginal/ablations/marginal_finetune_era5_run1/step_0177600_final.pt
echo "[$(date +%H:%M:%S)] OAR job ${OAR_JOB_ID:-local} — host: $(hostname) — protocol $PROTOCOL -> $OUT"

case "$PROTOCOL" in
varshape_*)
    SRC="$MAIN/eval/results/gp_posterior_full_linear/$PROTOCOL"
    # The original systematic run drew every episode from the systematic composition.
    ALT=alternate_noncomposite=true
    [[ "$PROTOCOL" == varshape_systematic ]] && ALT=alternate_noncomposite=false
    python -m eval.runners.eval_checkpoint "config=conf/eval_${PROTOCOL}.yaml" selection.min_test_points=16 \
        ckpt=checkpoints/copula_nano/copula-finetune-marginal-float32/step_0630000.pt \
        "marginal.tabicl_ckpt=$MARGINAL" n_episodes=500 seed=42 "$ALT" \
        baselines.gp_predict=posterior baselines.gp_mean=linear \
        "baselines.cache=$SRC/baseline_cache.pt" baselines.cache_readonly=true \
        "output.results_cache=$OUT/results.json" "output.out_dir=$OUT" \
        "output.dump_episodes=$OUT/episodes.json" "hydra.run.dir=$OUT/hydra" "$@"
    ;;
era5)
    SRC="$MAIN/eval/results/tabiclv2_prior_era5/ft-tabicl-25k"
    python -m eval.runners.eval_checkpoint era5.enabled=true "era5.corpus_dir=$MAIN/eval/data/cache/era5_global_val" \
        ckpt=checkpoints/scm-nano-quick/onepass25k_tabiclv2_logp_split4__tabiclv2_era5ft/step_0025000.pt \
        n_episodes=500 seed=42 episode_offset=0 era5.grid_size=24 era5.n_context=30 era5.standardize_y=true \
        marginal.tabicl_pit_k_folds=10 baselines.gp_predict=posterior baselines.gp_mean=constant \
        baselines.laplace=true "marginal.tabicl_ckpt=$MARGINAL" \
        "baselines.cache=$SRC/baseline_cache.pt" baselines.cache_readonly=true \
        "output.results_cache=$OUT/results.json" "output.out_dir=$OUT" \
        "output.dump_episodes=$OUT/episodes.json" "hydra.run.dir=$OUT/hydra" "$@"
    ;;
*)
    echo "unknown protocol $PROTOCOL" >&2
    exit 2
    ;;
esac
echo "[$(date +%H:%M:%S)] Evaluation complete."
