# GW2 Baseline Validation Report (Task 8 + addendum #3/#4)

> **GW2.5 note.** The native numbers below are unchanged by the GW2.5
> hardening (verified: every native MAE is bit-identical except the
> `train_regional_median` baseline on fold1/fold2, which now uses the
> *fold's own* training cutoff — see `docs/GW2_5_REPORT.md §3`). Two things
> did change: the `qc_clean_sensitivity` / `qc_flagged_remainder` subgroup
> counts (scope-fitted statistical QC rules are now applied per protocol)
> and the rename `cold_start_unmonitored` → `no_prior_history`. New
> full-population fallback metrics and their audit-reference verification
> are in `outputs/baselines/coverage_reference_check.json`.

Source of truth: `outputs/baselines/development_metrics.json` (validation
splits + expanding folds only — **the 2022–2024 test period was never
evaluated in development**). Raw predictions:
`outputs/baselines/raw_predictions_<protocol>_val.csv.gz`; subgroups:
`subgroup_metrics_<protocol>_val.csv`; state/season:
`state_season_metrics_<protocol>_val.csv`; per-well: `per_well_mae_*.csv.gz`.

## Baselines (exactly five)

1. `persistence` — depth at origin
2. `seasonal_persistence` — same season, latest year ≤ origin
3. `seasonal_median` — median of same-season observations ≤ origin (train-only
   history for the well)
4. `historical_trend` — least-squares trend over the well's history ≤ origin
   (fallback chain: trend → seasonal median → persistence)
5. `train_regional_median` — median over TRAIN-split examples (global; plus
   protocol group/block variants) — the only train-fitted baseline

All predictions are historical-only (future-perturbation tested). The
historical-trend fallback chain (trend → seasonal median → persistence) is
counted in `outputs/baselines/baseline_fallbacks.json`.

## Main validation results — temporal protocol (2019–2021)

n_eligible = 228,498 examples / 19,258 wells. Metrics are reported **both
observation-weighted and well-weighted** (addendum #3).

### Horizon 1 (next season) — eligible 84,159

| baseline | coverage | MAE | RMSE | bias | well-w MAE | well-w RMSE |
|---|---|---|---|---|---|---|
| seasonal_persistence | 0.996 | **1.973** | 4.042 | +0.306 | **2.017** | 2.479 |
| seasonal_median | 0.996 | 2.085 | 4.202 | −0.089 | 2.138 | 2.480 |
| persistence | 1.000 | 2.175 | 4.228 | −0.072 | 2.155 | 2.694 |
| historical_trend | 1.000 | 2.279 | 4.027 | +0.493 | 2.277 | 2.641 |
| train_regional_median | 1.000 | 4.681 | 9.796 | −1.708 | 4.668 | 5.055 |

### Horizon 2 — eligible 74,030

| baseline | coverage | MAE | RMSE | bias | well-w MAE |
|---|---|---|---|---|---|
| seasonal_persistence | 0.997 | **2.252** | 4.997 | +0.597 | **2.295** |
| seasonal_median | 0.997 | 2.468 | 5.906 | +0.317 | 2.483 |
| historical_trend | 1.000 | 2.653 | 4.935 | +1.226 | 2.638 |
| persistence | 1.000 | 3.116 | 5.386 | +1.182 | 3.082 |
| train_regional_median | 1.000 | 5.571 | 11.613 | −1.477 | 5.367 |

### Horizon 4 / annual (signed-change target preserved) — eligible 70,309

| baseline | coverage | MAE | RMSE | bias | well-w MAE |
|---|---|---|---|---|---|
| persistence | 1.000 | **1.962** | 4.640 | +0.377 | **2.056** |
| seasonal_persistence | 1.000 | **1.962** | 4.640 | +0.377 | **2.056** |
| seasonal_median | 1.000 | 2.204 | 5.376 | +0.429 | 2.337 |
| historical_trend | 1.000 | 2.487 | 5.154 | +1.063 | 2.547 |
| train_regional_median | 1.000 | 5.088 | 10.976 | −1.376 | 5.064 |

At h4 persistence ≡ seasonal_persistence by construction (one year = 4
seasons), a useful internal consistency check.

## Expanding-window folds (addendum #1) — seasonal_persistence, h1/h2

| fold | val years | h1 MAE (well-w) | h2 MAE (well-w) | h1 n |
|---|---|---|---|---|
| fold1 | 2013–2015 | 1.987 (2.069) | 2.025 (2.115) | 102,606 |
| fold2 | 2016–2018 | 1.999 (2.000) | 2.087 (2.156) | 121,185 |
| fold3 | 2019–2021 | 1.973 (2.017) | 2.252 (2.295) | 84,159 |

Stable across a decade of expanding origins → the validation signal is not
an artifact of one time window.

## Spatial protocols (h1, seasonal_persistence)

| protocol | n | MAE | well-w MAE | RMSE | bias | coverage |
|---|---|---|---|---|---|---|
| spatial (group-disjoint) | 13,006 | 2.041 | 2.092 | 4.274 | +0.312 | 0.977 |
| spatiotemporal | 13,006 | 2.041 | 2.092 | 4.274 | +0.312 | 0.977 |
| spatial_block (2° block) | 7,277 | 2.196 | 2.362 | 4.346 | +0.307 | 0.956 |

Mild degradation under stricter spatial hold-out — expected; regional
baselines do not exploit spatial transfer, so the gap bounds how much a
learned model must beat by to prove spatial generalization.

## Subgroup evaluation (addendum #4) — temporal val, seasonal_persistence

Thresholds are **train-fitted** (large-decline = 95th pct of train annual
signed change; deep-depth = 95th pct of train origin depths) or documented
physical criteria (sparse history < 4 prior observations). Recorded in
`outputs/preprocess/thresholds.json`.

| subgroup | n examples | MAE | well-w MAE |
|---|---|---|---|
| large_decline (≥ train 95th pct) | 12,075 | 5.783 | 4.989 |
| below_threshold | 215,815 | 1.852 | 2.091 |
| sparse_history (<4 obs) | 1,467 | 3.167 | 3.261 |
| adequate_history | 226,423 | 2.053 | 2.206 |
| season Jan | 75,419 | 1.933 | 2.019 |
| season May | 17,824 | 2.556 | 2.413 |
| season Aug | 58,360 | 2.069 | 2.107 |
| season Nov | 76,287 | 2.063 | 2.151 |
| qc_clean_sensitivity | 208,957 | 1.831 | 1.939 |
| qc_flagged_remainder | 18,933 | 4.595 | 4.920 |

- Large-decline examples are ~3× harder (MAE 5.78 vs 1.85) — the honest
  difficulty profile any learned model (GW3 onward) must confront.
- Sparse history degrades all history-based baselines.
- Flagged observations are much harder than QC-clean ones; both populations
  are reported, neither replaces the other.
- State/agency subgroups (27 states, 6 agencies in val) are in
  `subgroup_metrics_temporal_val.csv`; small-n cells (e.g. Punjab gw n=3)
  are reported with their n, never hidden.

## Unseen-well distinction (addendum #5)

`history_availability_at_origin` separates `with_history` from
`no_prior_history` (GW2.5 A6 rename of `cold_start_unmonitored`; spatial
val, seasonal_persistence: 34,783
with-history examples, MAE 2.107 vs 99 no-prior-history, MAE 3.612;
persistence: 35,115 / 2.446 vs 300 / 3.633). The no-prior-history group is
exactly the population a spatially-generalizing model must handle.

## Interpretation limits

- These are **naive baselines on validation splits only**; no model was
  trained in GW2, no hyperparameters were selected, and the test period
  remains locked.
- No official depletion-risk claims; metrics describe depth-forecast error
  in metres on this dataset only.
