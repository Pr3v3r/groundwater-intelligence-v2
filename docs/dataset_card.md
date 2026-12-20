# GW2 Dataset Card

Primary development dataset: **raw research CSV** from the Figshare release
*Quality controlled groundwater levels over India* (raw extract, not the
retrospectively filtered `Output/` subset).

- **Source**: `Input/1_India_GWLs_2000_2024_wells_within_India.csv`
  (inside `data/raw/research/Quality_controlled_groundwater_levels_over_India.zip`)
- **DOI**: 10.6084/m9.figshare.29293877.v3 · **License**: CC BY 4.0
- **SHA-256**: recorded in `outputs/audit/dataset_audit.json → fingerprints`
- **Unit**: metres below ground surface; **increasing positive depth =
  groundwater level decline** (documented convention).
- **Seasonal cadence**: January, May, August, Nov — 100 periods, Jan-2000 (0)
  … Nov-2024 (99).

## Shape and composition (verified)

| quantity | value |
|---|---|
| raw rows | 32,299 |
| columns | 122 (20 metadata + 100 seasonal + 2 harness) |
| seasonal measurement cells | 1,125,369 non-missing |
| exact duplicate rows | 4 |
| unique station codes | 22,399 (5,510 used by >1 row; 3,223 span >1 state) |
| states | 28 |
| agencies | 8 |
| latitude range | 8.0833 – 34.6503 (0 outside India bbox, 0 missing) |
| longitude range | 68.675 – 96.1774 |
| zero measurements | 15,062 · negative measurements | 1,429 |
| missingness | 61.5 – 71.2 % by season (May highest) |

Caveat: 29,376 rows carry station codes in scientific notation; numeric
precision loss in those codes cannot be undone. Identity resolution does not
rely on codes alone (see `docs/identity_audit.md`).

## Reference dataset (audited, never merged)

Kaggle `Groundwater India Data.csv` (SHA-256 in `dataset_audit.json`):
416,952 rows, 6,440 station ids, dates 1994-01-05 – 2025-09-27, 154,039
negative targets. Retained for historical reference only; **never merged**
with the research dataset (`merged_with_research_dataset: false`).

## Intended use

Supervised forecasting of seasonal groundwater depth (horizons 1, 2, 4
seasons) with strictly historical features, evaluated under leakage-aware
temporal/spatial splits. **Not** for official depletion-risk claims or
regulatory statements; canonical well IDs are deterministic hashes, not
verified physical wells.

## Out of scope in GW2

Model training (RF/XGBoost/NN), any test-period inspection during
development, retrospective researcher filtering, cross-dataset merging.
