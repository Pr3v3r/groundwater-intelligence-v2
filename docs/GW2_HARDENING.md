# GW2.5 Hardening — Independent-Audit Corrections (A1–A7)

This document records the hardening corrections applied to GW2 in the GW2.5
revision, one section per audit item. Machine-readable evidence is listed in
the evidence map below; every claim here has a source file under `outputs/`
and a test under `tests/test_hardening.py`.

**Scope restriction:** GW2.5 is development-only. No test (2022–2024)
outcome is inspected, no advanced ML model is trained, and `--final` is
never executed. The locked final evaluation is reserved for **GW6**.

## A1 — Per-fold regional/global medians and per-fold preprocessing

**Before:** expanding folds reused the *main* (temporal, ≤ Nov-2018)
cutoff's regional/global median fit and the main preprocessing artifacts.

**After:**

* `gw2/baselines.py::gmedian_col` produces one regional/global median
  baseline **per fold**, fitted only on observations with
  `period_index ≤ fold.train_cutoff` (fold1 = 51, fold2 = 63, fold3 = 75),
  written as `pred_train_regional_median_fold_<name>`. The fit records its
  own `n_training_observations` so the fitted-on population is auditable.
* `gw2/preprocess.py::run_preprocess` fits **per-fold** artifacts
  (`fit_scope = fold_<name>`) next to the protocol artifacts; every scope
  is fitted only on its own training split.
* `gw2/qc.py::statistical_scope_masks` builds one training mask per scope
  (protocol + fold) that excludes (a) everything after that scope's cutoff
  and (b) held-out leakage groups/blocks for spatial protocols, so no fold
  reuses a main-cutoff fit.
* Perturbation tests: `tests/test_hardening.py::
  test_fold1_regional_median_ignores_obs_after_its_own_cutoff`,
  `test_fold_preprocessing_is_fitted_on_the_fold_train_only`,
  `test_statistical_qc_scope_masks_never_read_outside_their_scope`.

## A2 — QC scope separation

**Before:** statistical (quantile) thresholds were fitted once on the
temporal training population and shared by every protocol/fold; QC columns
were carried into features.

**After — four disjoint QC layers:**

1. **Physical / structural** (`PHYSICAL_FLAG_COLS`): `flag_negative`,
   `flag_zero`, `flag_above_documented_max`, `flag_below_documented_min` —
   origin-safe, protocol-independent.
2. **Protocol/fold training-fitted statistical** (`statistical_flags`):
   quantile rules fitted *per scope* by `fit_protocol_statistical_qc`
   (output `outputs/audit/qc_protocol_rules.json`). Spatial fits never read
   held-out wells; fold fits never read past their own cutoff. These flags
   are **evaluation-only subgroup labels** (`qc_population`), never
   features.
3. **Origin-safe per-well historical** (`well_history_flags` /
   `flag_well_history_outlier`): computed from the well's own observations
   at periods ≤ the origin; perturbing the future never changes a past flag.
4. **Target-side evaluation-only**: the same layers are evaluated at the
   target period purely for reporting; they never filter the population.

**Population rules:**

* `qc_clean_example` (the locked manifest annotation) is
  **protocol-independent**: physical + origin-safe well-history clean at
  origin *and* target. No shared statistical threshold participates in
  population membership.
* QC columns are never model features — enforced by
  `tests/test_hardening.py::test_qc_columns_are_never_model_features`.
* Complete eligible populations are preserved: QC flags, it never removes
  (`test_qc_flags_are_labels_not_filters`).
* Held-out well rules are origin-available only
  (`test_origin_safe_flags_do_not_read_the_future`).

Perturbation coverage: `test_statistical_qc_fit_is_invariant_to_perturbation_outside_the_mask`
(spatial + temporal), `test_scopes_do_not_share_statistical_thresholds`.

## A3 — Coverage: native / common / full-population fallback

**Before:** metrics were reported only where the seasonal baselines had
native support, and the audit's full-coverage MAE references were not
verified.

**After** (`gw2/baselines.py`):

* `pred_seasonal_persistence_fallback` / `pred_seasonal_median_fallback`:
  native value where available, otherwise `pred_persistence` — native
  predictions and native coverage are preserved exactly (asserted by
  `test_seasonal_fallback_columns_are_explicit_and_full_coverage`).
* Evaluation reports, per protocol × split × horizon:
  **native-support** metrics, **common-support** metrics (all baselines on
  the intersection), and **full-population fallback** metrics, plus
  `fallback_accounting` counts.
* `outputs/baselines/coverage_reference_check.json` **verifies** (never
  hardcodes) the audit's full-coverage seasonal-persistence MAE references:
  h1 1.9759, h2 2.2592, h4 1.9621 (tolerance 1e-4), comparing them against
  the recomputed values.

## A4 — Manifest fingerprint enforcement

**Before:** a rerun could silently overwrite frozen manifests.

**After** (`gw2/splits.py`):

* Every on-disk manifest is verified against its previously recorded
  SHA-256 before anything is written; a mismatch raises `SplitError`
  (`test_tampered_manifest_is_refused`).
* The lock is **versioned** (`lock_version: 2`) with **two fingerprints**
  per manifest:
  * `sha256` — byte hash of the file (includes annotations), and
  * `membership_sha256` — hash over the immutable `MANIFEST_COLUMNS`
    only (example identity, split, horizon, well, leakage group, periods,
    state, agency, blind). Mutable QC annotations (`has_history`,
    `qc_clean_example`) are excluded
    (`test_membership_fingerprint_ignores_qc_annotations`).
* A membership change **hard-fails** unless
  `cfg.splits.allow_membership_change` is explicitly set (default `False`);
  an annotation-only change is a versioned replacement that preserves the
  prior lock and manifests under `outputs/splits/manifest_lock_v1.json` +
  `outputs/splits/v1/` (`test_second_run_verifies_the_previous_lock`).
* `outputs/splits/manifest_verification.json` records the comparison
  against the frozen GW2 fingerprints (`membership_unchanged`,
  `frozen_files_verified`).
* Final test outcomes are never evaluated in this phase.

## A5 — Quarantine sensitivity (structural only)

**Before:** the whole-row quarantine rule was applied without quantifying
its cost.

**After** (`gw2/sensitivity.py`, output
`outputs/audit/quarantine_sensitivity.json`):

* **Whole-row quarantine accounting** (development data + structural): raw
  source rows vs kept rows, seasonal cells inside quarantined rows, cells
  that genuinely conflict vs cells removed only by the whole-row rule
  (collateral damage), and target/horizon structure of the removed cells.
* **Cell-level conflict quarantine variant** — computed as a
  **sensitivity only**: only the conflicting cells are blanked (dedup and
  target construction identical to the primary path), and the number of
  targets that *would* be gained per horizon is counted. The primary
  population is untouched (`primary_population_unchanged: true`,
  `retrained_or_recomputed: false`).
* Limitations are recorded in the report: the variant is not a proposed
  pipeline change, no model is retrained on it, and the counting cannot
  distinguish measurement error from genuine intra-period variability.

## A6 — Terminology and warning fixes

* `cold_start_unmonitored` → **`no_prior_history`** everywhere (code,
  subgroup metrics, docs). The observation at the origin is always
  available; these examples lack *prior* history, they are not predictions
  at unmonitored locations.
* R² divide/invalid warnings removed by sanitising the denominator
  **before** division (`gw2/metrics.py::_r2_array`): zero-variance groups
  report `NaN` (undefined) instead of emitting `RuntimeWarning`, and valid
  results are numerically unchanged
  (`test_r2_is_undefined_without_warnings_for_constant_targets` runs with
  `RuntimeWarning` as an error).

## A7 — Population reconciliation and denominators

* `gw2/splits.py::reconcile_populations` →
  `outputs/splits/population_reconciliation.json` (+ `.csv`): for every
  protocol, every one of the `n_examples_total` examples is assigned
  exactly one category (train / validation / test / embargoed /
  excluded_well_not_eligible / excluded_outside_windows / …), the categories
  must sum to the total, the manifest's own row count must be reproduced,
  and `excluded_other` must be zero (a hard failure otherwise).
* `gw2/splits.py::seasonal_missingness` →
  `outputs/splits/missingness_denominators.json`: structural seasonal
  missingness (denominator = expected seasonal slots) is separated from
  prediction-availability missingness (denominator = eligible examples with
  an exact target), each with an explicit `denominator` string.
* `gw2/identity.py::verify_source_row_accounting` →
  `outputs/identity/source_row_accounting.json`: every raw source row
  appears exactly once, decisions sum to the raw row count, partitions are
  disjoint and exhaustive, observation rows equal kept rows, and the well
  registry matches.
* Canonical identity checks continue to run in the identity stage
  (`outputs/identity/identity_audit.json`).
* Docs reserve the final evaluation for **GW6** (README,
  `docs/GW2_REPORT.md`).

## Evidence map

| claim | source |
|---|---|
| per-protocol/fold statistical QC fits | `outputs/audit/qc_protocol_rules.json` |
| quarantine sensitivity (A5) | `outputs/audit/quarantine_sensitivity.json` |
| manifest lock v2 + dual fingerprints | `outputs/splits/manifest_lock.json` |
| verification against frozen GW2 lock | `outputs/splits/manifest_verification.json` |
| population vs preserved ORIGINAL GW2 manifests (bytes + membership) | `outputs/splits/manifest_verification.json` → `preserved_original` |
| preserved v1 lock + manifests | `outputs/splits/manifest_lock_v1.json`, `outputs/splits/v1/` |
| population reconciliation (A7) | `outputs/splits/population_reconciliation.json`, `.csv` |
| missingness denominators (A7) | `outputs/splits/missingness_denominators.json` |
| source-row accounting (A7) | `outputs/identity/source_row_accounting.json` |
| coverage reference verification (A3) | `outputs/baselines/coverage_reference_check.json` |
| fallback counts (A3) | `outputs/baselines/baseline_fallbacks.json` |
| per-scope preprocessing fit scopes (A1) | `outputs/preprocess/thresholds.json` |

## Tests

`tests/test_hardening.py` (24 tests) covers A1–A7 hermetically on the
synthetic fixtures — no real data is required. Together with
`tests/test_risk_labels.py` (17 tests) the suite is 103 tests, all passing.
