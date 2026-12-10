---
name: wandb-results
description: Read and compare copula training runs from wandb (project iliass-lasri-team/copula-inter-instance) — full NLL split into marginal + copula against independence, the gap to the GP oracle limit, best steps, the size_fit (P, N) grid — and say which run is best. Use when asked for the results, status or comparison of training jobs, or which model/marginal/training recipe is best.
---

# Reading copula training results from wandb

`eval/runners/wandb_report.py` does the reading. This skill covers how to run it on Grid5000 and how to read its tables.

## 1. Run the report on a compute node

The Grenoble frontend can't import numpy, so run on a node. Reuse one of the user's running jobs; it only needs a little CPU. The wandb credentials are in `~/.netrc` on the cluster.

```bash
ssh grenoble.g5k.remote 'oarstat -u'                                  # pick a running job id
ssh grenoble.g5k.remote 'oarstat -j <id> -f | grep assigned_hostnames' # its node
ssh grenoble.g5k.remote 'OAR_JOB_ID=<id> oarsh <node> "cd ~/thoth_storage/copula-inter && source scripts/_env.sh >/dev/null 2>&1 && python -m eval.runners.wandb_report filter=<regex> since=<YYYY-MM-DD>" 2>&1 | grep -v ^wandb:'
```

- The runner is on `main`; run it from the main checkout. A worktree branched before 2026-11-10 lacks `eval/runners/wandb_report.py`.
- The report only needs `wandb`. The main checkout's venv is synced with every extra (dev, gpu, tabpfn, kumo, era5), so no `COPULA_VENV` override is needed.

Keys (Hydra `key=value` overrides, never `--flags`):

| Key | Meaning |
|---|---|
| `filter=<regex>` | Searched in the run label, which is the basename of `training.ckpt_dir` (e.g. `FT_nano_PN_tabpfn`) |
| `ids=[a,b]` | Explicit wandb run ids; filter, since and states are then ignored |
| `since=YYYY-MM-DD` | Only runs created on or after this date |
| `states=[running,finished]` | Default; add `crashed` or `killed` to include those |
| `sort_by=full` | Or `copula`, `marginal`, `gap_oracle`, `grid`; `copula_exact` and `excess_copula` only for older runs (a run lacking the field sorts last) |
| `out=<file>.json` | Also write the per-run records (see section 5) |

Hydra's override grammar rejects `(`, `|` and similar characters in unquoted values. Prefer plain substrings such as `filter=_PN_` or `filter=_nano_`. If you need a real regex, quote it inside the override: `'filter="^(FT|PT)_"'`.

## 2. What the numbers mean

All values are nats per test point, read at the last validation step. Lower is better.

$$\text{full} = \underbrace{-\tfrac1N\textstyle\sum_i\log f(y_i)}_{\text{marginal}} + \underbrace{c}_{\text{copula}},\qquad c = -\tfrac1N\log c_R(\mathbf u)$$

What a run logs (`val/` prefix):

| Key | Meaning |
|---|---|
| `y_nll_total`, `y_nll_marginal`, `y_nll_copula` | full, marginal and copula NLL on the run's own marginal (TabICL or a generic backend) |
| `y_nll_oracle_posterior` | the oracle limit $\text{oracle full}$: the exact GP-posterior NLL |
| `era5_fit/*` | real-ERA5 NLLs per region, not read by the report |
| `size_fit/<cell>/gap_nll`, summary `size_fit/<cell>/copula_headroom` | size grid, only with `baselines.size_grid_enabled=true` |

- **Independence is $c=0$:** the marginal column is the run's full NLL without a copula. A copula $c<0$ helps; $c>0$ is worse than independence.
- **Gap to oracle** $=\text{full}-\text{oracle full}\ \ge 0$ in expectation: what is left to the oracle limit, marginal and copula together. It does not say which part is missing.
  - Live-generation runs measure the oracle limit on the validation episodes themselves, so the gap is paired.
  - Runs on on-disk validation data measure it on a separate 32-episode probe, so the gap is indicative only.
- **Older runs** also logged `oracle_diag/copula_nll` and `oracle_diag/copula_headroom`. The report then adds the oracle split (oracle copula $=-$headroom, oracle marginal = oracle full $-$ oracle copula), the excess of each part, and a `copula exact z` column (the copula NLL on analytic $z$, where the marginal is exact). For newer runs these columns are absent from the tables and NaN in the records.
- **Size grid:** the copula NLL on exact $z$ per cell $(P, N) \in \{10, 32, 100, 316, 1000\} \times \{10, 100, 1000\}$, 32 episodes per cell, computed as $c_{P,N}=\texttt{gap\_nll}-H_{P,N}$ with $H$ the summary headroom.
  - Two tables: by context size $P$ (mean over $N$) and by query size $N$ (mean over $P$).
  - Independence is 0 and the oracle is $-H$. The oracle gain grows with $N$ and shrinks with $P$ (at $P = 1000$ it is about $-0.013$, below the noise), so read small-$P$, large-$N$ cells for copula quality.
  - `captured` = grid mean / oracle grid mean.
  - `first logged` is step 0 when `training.val_at_start=true`. A scratch copula starts near $+5$ nats; a run resumed from a trained copula (`training.resume_ckpt`, e.g. `PT_*`) starts near 0. It is a starting point, not a baseline.
  - A value above 0 at some $P$ or $N$ means the model does worse than independence at that size.

## 3. Comparing runs fairly

1. **Compare full NLLs only within one validation table.** The report starts a new table for each oracle limit value; runs without one go in their own table. Fixed-size runs ($P=32$, $N=256$) and variable-size runs (`data.P_min`/`P_max`) use different validation sets.
2. **The oracle limit is no longer paired with an exact-$z$ copula.** The gap to oracle mixes the marginal and the copula; to isolate the copula, compare the `copula` column between runs that share the marginal, or use the size grid.
3. **Check the marginal setup list before crediting a marginal.**
   - A full-NLL difference between two runs with different `marginal_ckpt` or `pit_ckpt` is mostly a marginal difference.
   - Runs resumed from `F_nano_*_A` use short Phase-A marginals (200-300 steps), not the ERA5-finetuned ones. Compare them to the FT runs on the copula column and the grid only.
4. **Report the full NLL** (the project rule), then its split.
5. **Noise:** the grid uses 32 episodes per cell. Differences below about 0.005 nats in the grid mean are not reliable.
6. **Running runs** are read at their latest step. Say so, and give the step.

## 4. Answering "which is best"

- **Best predictive model:** the lowest full NLL within one validation table, among runs at comparable steps. Quote its gap to oracle.
- **Best copula:** the lowest `copula` column among runs with the same marginal, plus the size-grid mean with no cell above 0 at small $P$. For older runs, `copula exact z` is the cleaner measure of learned GP correlation.

Give both when they disagree, and say whether the gap from the leader comes from the marginal or the copula. Keep the answer to tables plus a short verdict, following the user's style.

## 5. Using the records in a notebook

`out=<file>.json` writes one record per run:
- `last`, `best_full`, `best_copula_exact`: the section-2 decomposition (`full`, `marginal`, `copula`, `oracle_full`, `gap_oracle`, `step`, and `copula_exact`, `headroom`, `oracle_copula`, `oracle_marginal`, `excess*`). The last group is NaN for runs without `oracle_diag/*` keys, and `best_copula_exact` is then null.
- `grid_first`, `grid_last`: `cells` and `oracle_cells` (keyed `P10_N100`), `per_P` / `oracle_per_P`, `per_N` / `oracle_per_N`, `mean`, `oracle_mean`, `captured`. The per-size keys are strings once written as JSON.

`notebooks/experiments.ipynb` (branch `real-data-datasets`) calls the runner through `wandb_report(name, *overrides)`, caches the records in `results/experiments/wandb_report_<name>.json`, and reruns it while a cached run is still running. The report holds final-step values only. For training curves, read `scan_history` (the notebook's `history()` helper).

