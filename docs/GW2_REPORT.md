# GW2 Implementation Report

Groundwater 2.0 — reproducible ML data/evaluation foundation. This report
records what was built, the decisions taken (including the GW2 addendum),
verified numbers with their evidence sources, and limitations.

> **GW2.5 note.** This document describes the original GW2 build. The GW2.5
> revision (independent-audit hardening A1–A7 + experimental same-season
> decline labels, Part B) is documented separately in
> `docs/GW2_HARDENING.md`, `docs/risk_label_design.md` and
> `docs/GW2_5_REPORT.md`. Where this report mentions QC layer structure or
> subgroup names, the GW2.5 versions supersede it: QC now has four disjoint
> layers with per-protocol/fold statistical fits, and
> `cold_start_unmonitored` is now `no_prior_history`. All native baseline
> metrics below remain valid and unchanged (except the fold1/fold2
> `train_regional_median` values, corrected in GW2.5 A1).

## 1. Scope delivered

Tasks 1–10 of the GW2 spec:

1. **Repo preservation + v2 package** — `legacy/mlproj.zip` untouched (SHA
   recorded in `outputs/audit/dataset_audit.json`); new `gw2/` package with
   14 modules (config, schema, ingest, identity, transform, qc, features,
   sensitivity, splits, metrics, preprocess, baselines, risk_labels, utils)
   + `scripts/run_gw2.py`.
2. **Reproducible ingestion + dataset audit** — declared schema validation
   (100 seasonal columns, Jan/May/Aug/Nov cadence, metres), SHA-256
   fingerprints, full-distribution audit.
3. **Well identity resolution** — rules R1–R5, explicit per-row decisions.
4. **Seasonal wide→long + exact-period targets** — 100-period index, missing
   seasons preserved as missing, targets only at exact `origin + h`.
5. **Leakage-aware QC** — flags only, train-fitted thresholds, no
   retrospective researcher filtering, no silent removals.
6. **Historical-only features** — expanding/trailing/lag features with NaN
   (never interpolated) for missing seasons; future-perturbation tested.
7. **Deterministic split manifests** — 4 protocols + 3 expanding folds,
   coverage-checked, SHA-256 frozen, validated (T1/T2/disjointness).
8. **Five baselines** — persistence, seasonal persistence, historical
   seasonal median, historical trend, train-only global/regional median.
9. **Automated tests** — 62 tests, hermetic synthetic fixtures, incl. the
   required future-perturbation test.
10. **Deliverables** — this report, dataset card, identity/QC audits,
    feature docs, manifests, baseline reports, raw predictions, env
    versions, reproduction commands, runtime/memory.

No RF/XGBoost/NN was trained. No fabricated metrics. No test-period
inspection.

## 2. Verified numbers (with evidence sources)

| stage | metric | value | source |
|---|---|---|---|
| ingest | rows × cols | 32,299 × 122 | `audit/dataset_audit.json` |
| ingest | measurements | 1,125,369 | same |
| identity | raw → canonical wells | 32,299 → 32,237 | `identity/identity_audit.json` |
| identity | dedup / quarantined | 4 / 37 | same |
| identity | leakage groups | 21,823 | same |
| transform | observations | 1,124,540 | `processed/transform_summary.json` |
| transform | index rows (missing seasons) | 1,606,162 (481,622) | same |
| transform | exact targets | 2,601,850 | same |
| features | examples / wells | 2,601,850 / 29,826 | `processed/features_summary.json` |
| features | h1 / h2 / h4 | 855,082 / 861,610 / 885,158 | same |
| qc | clean / negative / zero | 1,082,490 / 1,429 / 15,060 | `audit/qc_audit.json` |
| splits | manifests / validation | 7 / ok=true | `splits/manifest_validation.json` |
| splits | temporal test (h1) | 60,666 ex / 15,823 wells | `splits/split_summary.csv` |
| evaluate | temporal val h1 best MAE | 1.973 m (seasonal_persistence) | `baselines/development_metrics.json` |
| tests | passing | 62 / 62 | `python -m pytest` |
| runtime | full pipeline | see §6 | `run/run_metrics.json` |

## 3. Key decisions

- **Primary dataset = raw research CSV**, not the QC'd `Output/` subset:
  retrospective researcher filtering would bake unobservable decisions into
  the ground truth. Kaggle CSV audited for reference, **never merged**.
- **Identity by composite key, not station code**: 5,510 codes are shared
  across rows (3,223 span multiple states; 4,770 have divergent
  coordinates), so codes alone would merge distinct wells. Colocation
  (±0.001°) and shared codes create *leakage groups* (information-sharing
  risk), not merges.
- **Conflicts are quarantined, not resolved**: 101 conflicting well-periods
  (37 records) removed from observations and listed — guessing a winner
  would fabricate data.
- **Exact-period targets**: no "next available observation" substitution;
  sparse wells simply have fewer targets (481,622 missing seasons visible in
  the index).
- **QC as labels**: the complete eligible population is always the headline;
  `qc_clean_sensitivity` is reported alongside, never instead.
- **T1 embargo everywhere, T2 for selection protocols**: training labels
  precede validation origins in every protocol; temporal/spatiotemporal also
  embargo test origins (min test origin 88 vs max selection label 87).
- **Group-whole block assignment**: a leakage group straddling a 2° block
  boundary is assigned wholly to its first well's block so block partitions
  inherit group disjointness (validated: `spatial_block` ok).
- **Final test locked behind `evaluate-final`** (run via `--final`, which
  appends it to the full chain) with a lock file
  that refuses re-runs. **Reserved for GW6** — never run during GW3/GW2.5
  development (GW2.5 restriction: no test inspection).

## 4. GW2 addendum — decisions

1. **Expanding/rolling-origin folds**: fold1 ≤2012→2013–15, fold2
   ≤2015→2016–18, fold3 ≤2018→2019–21; all strictly inside ≤2021; test
   2022–24 locked and untouched by folds.
2. **Label-before-origin rule**: enforced as T1 (all protocols) + T2
   (temporal, spatiotemporal), machine-checked in
   `manifest_validation.json` and in `tests/test_splits.py`.
3. **Dual weighting**: every metric carries observation-weighted and
   well-weighted variants (`metrics_observation_weighted` /
   `metrics_well_weighted`), plus per-well MAE files.
4. **Subgroups**: large-decline (train 95th pct of annual signed change),
   deep-depth (train 95th pct), sparse history (<4 obs, documented physical
   criterion), seasons, 27 states, 6 agencies, QC populations — thresholds
   in `outputs/preprocess/thresholds.json` with fit-on documentation.
5. **Unseen-well distinction**: `has_history` splits `with_history` vs
   `no_prior_history` in subgroup metrics (GW2.5 A6 renamed this group from
   `cold_start_unmonitored`: the observation at the origin is always
   available, so these are examples without *prior* history, not predictions
   at unmonitored locations; spatial val: 300 such examples).
6. **Annual signed-change target preserved**: `change_target =
   target_depth − current_depth` (positive = decline) kept for all horizons
   and used for the large-decline subgroup.
7. **Decisions/limitations recorded here** (§3, §5, §6).

## 5. Limitations

- Canonical well IDs are **hashes of metadata keys**, not verified physical
  wells; 29,376 rows have scientific-notation codes with irreversible
  precision loss.
- Quarantine (37 records) is conservative: one conflicting cell removes
  both rows; some valid data is thereby excluded (counted, not silent).
- 61–71 % seasonal missingness (May worst) limits history features for
  many wells; sparse-history subgroup quantifies the impact.
- Coordinates rounded to 4 dp (≈11 m) for identity; colocation tolerance
  0.001° may over/under-merge near-identical sites — leakage groups are a
  precaution, not ground truth.
- Baselines are naive by design; validation MAEs (≈2 m at h1) are reference
  points, not state of the art. No model selection or tuning happened.
- The 2022–2024 test period has **not been evaluated**; all numbers in this
  report are development-period (≤2021) or fold results.
- Small-n subgroup cells (e.g. Punjab gw n=3, Nagaland n=21) are reported
  with n but are statistically thin.
- 8 GB memory ceiling: peak RSS ≈ 1.51 GB; pipelines beyond this dataset
  size would need chunking (not implemented — out of GW2 scope).
- No cross-dataset validation (Kaggle never merged); external validity is
  limited to this research extract.
- Official depletion-risk interpretation is explicitly out of scope.

## 6. Runtime & memory (full pipeline, 8 GB M-series Mac)

From `outputs/run/run_metrics.json` (development run):

| stage | seconds | peak RSS (MB) |
|---|---|---|
| ingest | 0.9 | 311.9 |
| identity | 6.7 | 350.5 |
| transform | 33.6 | 636.5 |
| qc | 4.9 | 636.5 |
| features | 69.0 | 1,155.5 |
| splits | 87.0 | 1,510.0 |
| preprocess | 8.0 | 1,510.0 |
| predict | 278.9 | 1,510.0 |
| evaluate | 78.3 | 1,510.0 |
| **total** | **567.2 s** | **1,510.0** |

Test suite: 62 tests in ~3 s (synthetic data, no real-data dependency).

## 7. Reproduction

See `README.md` §Reproduction commands. Environment: Python 3.12.7, pandas
3.0.6, numpy 1.26.4, pytest 7.4.4 (`outputs/run/env_versions.json`).
