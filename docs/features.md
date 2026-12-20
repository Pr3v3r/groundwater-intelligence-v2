# GW2 Feature Documentation & Availability (Task 6)

Source: `gw2/features.py`. One example row per (origin observation, horizon)
whose exact-period target exists; **all features use only observations at
periods ≤ origin** (future-perturbation tested).

## Feature availability

| feature | type | availability at origin | notes |
|---|---|---|---|
| `depth_current` | num | always (example exists ⇒ observed) | depth at origin, m |
| `lag1..lag4, lag8` | num | NaN if that period unobserved | **never interpolated/back-filled** |
| `prev_obs_depth` | num | NaN at a well's first observation | last observation ≤ origin |
| `periods_since_prev_obs` | num | NaN at first observation | gap length |
| `hist_mean`, `hist_std` | num | NaN if <1 (<2) prior obs | expanding, strictly earlier |
| `trailing4_mean`, `trailing4_std` | num | NaN as window fills | trailing 4 periods ≤ origin |
| `chg_prev_season` | num | NaN if either end missing | origin − previous period |
| `chg_same_season_yoy` | num | NaN if same season last year missing | YoY seasonal change |
| `chg_since_prev_obs` | num | NaN at first observation | since last observation |
| `n_hist_obs` | int | 0 at first observation | count of strictly earlier obs |
| `hist_missing_frac` | num | 0 with full history | missing seasons in history window |
| `season_sin`, `season_cos` | num | always | deterministic period encoding |
| `latitude`, `longitude` | num | always | static well metadata (4 dp) |
| `well_depth_m` | num | NaN if unreported | static metadata |
| `state`, `agency`, `well_type`, `aquifer_type` | cat | always (may be empty string) | frequency-encoded at fit; unseen → `__UNK__` |

## Target-side columns (never features)

`target_depth`, `change_target` (= `target_depth − current_depth`,
**positive = increasing depth = decline** — the annual signed-change target
is preserved at horizon 4), `target_period`, `horizon`, `origin_period`.

Identifiers (`canonical_well_id`, `leakage_group`, `example_id`,
`station_code`, `source_row`) are join keys only and are asserted absent from
the feature lists (`tests/test_features_leakage.py::test_no_identifier_leaks_into_feature_columns`).

## Example table size (full dataset)

2,601,850 examples from 29,826 wells; per horizon: h1 855,082 · h2 861,610 ·
h4 885,158 (`outputs/run/run_metrics.json` / stage log).

## Leakage guarantees (tested)

- `test_future_perturbation_leaves_past_features_untouched` — shifting every
  measurement after period 60 leaves all features for origins ≤ 60
  bit-identical (every numeric feature).
- `test_hist_stats_use_only_strictly_earlier_history` — `n_hist_obs` equals a
  plain cumcount; first observations carry no history.
- `test_missing_lags_are_nan_not_interpolated` — sparse wells show NaN lags.
