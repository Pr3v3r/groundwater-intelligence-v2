# GW2.5 Report — Audit Hardening (A1–A7) + Experimental Decline Labels (Part B)

Phase: **GW2.5**, built on GW2 commit `9b754ef` (`GW2: reproducible
data/evaluation foundation (Tasks 1-10)`).

Restrictions honored in this phase:

* **no test (2022–2024) outcome was inspected** — the locked final
  evaluation is reserved for **GW6**, not GW3;
* **no advanced ML model was trained** — only the deterministic naive
  baselines and development-only classification rules;
* `--final` / `evaluate-final` was **never executed**;
* all original GW2 evidence was preserved before anything was overwritten.

## 1. Commands

```bash
# test suite (hermetic synthetic fixtures)
python -m pytest                       # 103 passed

# corrected full development pipeline on the real data (never --final)
python scripts/run_gw2.py \
  --stage ingest --stage identity --stage transform --stage qc \
  --stage features --stage sensitivity --stage splits \
  --stage preprocess --stage predict --stage evaluate --stage risk
```

Latest run — the verification re-run that regenerated the Part-B evidence
after the two Q1/Q2 additions (`outputs/run/run_metrics.json`,
`outputs/run/gw25_run.log`):

| | |
|---|---|
| wall time | **861.1 s** (14.4 min) |
| peak RSS | **1,844.4 MB** (OS-reported peak; the original GW2.5 run reported 3,243.5 MB — this figure varies between runs on macOS) |
| exit code | 0 |
| stages | ingest 1.3 · identity 12.9 · transform 53.3 · qc 8.8 · features 119.7 · sensitivity 19.2 · splits 338.8 · preprocess 19.4 · predict 41.6 · evaluate 140.4 · risk 105.8 |

(The original GW2.5 run was 505.1 s / 3,243.5 MB; stage times scale with
machine load. Evidence check after this run: `risk_label_audit.json`,
`sustained_deterioration_feasibility.json` and `risk_label_design.json` are
**byte-identical** to the pre-change backup, all 7 manifest
`membership_sha256` values are unchanged — `manifest_verification.json:
ok: true, membership_unchanged: true` — and only
`classification_baselines.json` changed, as intended.)

## 2. Audit corrections — what changed (details: `docs/GW2_HARDENING.md`)

| item | correction | evidence |
|---|---|---|
| A1 | per-fold regional/global medians + per-fold preprocessing + per-scope QC masks | `outputs/preprocess/thresholds.json`, `outputs/audit/qc_protocol_rules.json` |
| A2 | QC split into physical / scope-fitted statistical / origin-safe per-well / target-side evaluation-only; `qc_clean_example` is protocol-independent; QC never a feature | `outputs/audit/qc_audit.json`, `outputs/audit/qc_protocol_rules.json` |
| A3 | native + common-support + full-population fallback metrics; audit MAE references **verified** | `outputs/baselines/coverage_reference_check.json`, `fallback_accounting` in `development_metrics.json` |
| A4 | versioned manifest lock (v2, dual fingerprints), tamper hard-fail, membership changes gated | `outputs/splits/manifest_lock.json`, `manifest_verification.json` |
| A5 | whole-row quarantine quantified; cell-level variant as sensitivity only | `outputs/audit/quarantine_sensitivity.json` |
| A6 | `cold_start_unmonitored` → `no_prior_history`; R² warnings removed without changing results | subgroup CSVs, `tests/test_hardening.py` |
| A7 | per-protocol population reconciliation, explicit missingness denominators, source-row accounting | `outputs/splits/population_reconciliation.json`, `missingness_denominators.json`, `outputs/identity/source_row_accounting.json` |

### A3 — coverage reference verification (not hard-coded)

`seasonal_persistence` full-population (persistence-fallback) MAE on
`temporal|val`, computed from this run vs the audit's reference
(tolerance 1e-4):

| horizon | audit reference | computed | within tolerance |
|---|---|---|---|
| h1 | 1.9759 | 1.9758866960 | ✅ (Δ 1.3e-05) |
| h2 | 2.2592 | 2.2591874843 | ✅ (Δ 1.3e-05) |
| h4 | 1.9621 | 1.9620544045 | ✅ (Δ 4.6e-05) |

Fallback counts (examples where the native seasonal prediction was
unavailable and persistence was substituted), `temporal|val`: h1 351,
h2 257, h4 0 (full accounting per protocol/split/horizon in
`development_metrics.json → fallback_accounting`).

### A4 — manifest status

* `manifest_lock.json` → **`lock_version: 2`**,7 manifests, each with
  `sha256` (bytes) + `membership_sha256` (immutable columns only;
  `has_history` / `qc_clean_example` excluded).
* `manifest_verification.json`: `frozen_files_verified: 7`,
  `membership_unchanged: true`, `membership_mismatches: {}`, `ok: true`.
* **Preserved original GW2 evidence** (`outputs/splits/manifest_lock_v1.json`
  is byte-identical to the lock in commit `9b754ef`; original manifests in
  `outputs/splits/v1/`): all 7 preserved files still match their original
  SHA-256, and the **evaluation population membership is unchanged since the
  original GW2 manifests for all 7 protocols** — only the mutable
  `qc_clean_example` annotation differs (2,290,641 → 2,217,777 `true` on the
  temporal manifest; `has_history` unchanged at 2,353,742).
* No membership change occurred, so `splits.allow_membership_change` was
  never needed. The previous lock/manifests are preserved as
  `manifest_lock_v1.json` + `outputs/splits/v1/` (and `manifest_lock_v2.json`
  + `v2/` for the intermediate revision).

### A5 — quarantine sensitivity (structural only)

| quantity | value |
|---|---|
| raw source rows | 32,299 |
| kept rows | 32,258 |
| quarantined rows (whole-row rule) | 37 |
| seasonal cells inside quarantined rows | 796 |
| genuinely conflicting cells | 204 |
| **collateral cells removed by the whole-row rule** | **592 (74.4 % of quarantined cells)** |
| wells touched (all fully quarantined) | 18 |
| cell-level variant: targets gained h1 / h2 / h4 | 468 / 450 / 411 |

Primary population untouched (`primary_population_unchanged: true`,
`retrained_or_recomputed: false`); five documented limitations are recorded
in the JSON (retrospective decision, no adjudication of conflicting cells,
no leakage-safe registry for re-entering wells, no metric recomputation).

### A6/A7

* `no_prior_history` replaces `cold_start_unmonitored` everywhere (spatial
  val, seasonal_persistence: 99 examples, MAE 3.612 — identical numbers,
  renamed group).
* R²: zero-variance wells/groups now report `NaN` (undefined) with **no**
  `RuntimeWarning`; valid values are bit-identical
  (`tests/test_hardening.py::test_r2_is_undefined_without_warnings_for_constant_targets`
  runs with `RuntimeWarning` as an error).
* Reconciliation (`temporal`): train 2,029,316 + validation 228,498 +
  test 156,108 + embargoed T1 83,166 + embargoed T2 77,428 +
  well-not-eligible 27,334 = **2,601,850 = total examples** (all 7
  protocols reconcile, `excluded_other` = 0).
* Structural seasonal missingness denominator: 1,124,540 observed +
  481,622 missing = 1,606,162 expected seasonal slots; prediction
  availability uses the eligible-examples-with-exact-target denominator
  per horizon (855,082 / 861,610 / 885,158).

## 3. Before / after metrics (development only, no test inspection)

Native baseline metrics are **unchanged** from the original GW2 run for
every protocol, split and horizon — with exactly two intended exceptions,
both from A1:

| split | horizon | `train_regional_median` MAE before | after |
|---|---|---|---|
| fold1 val (≤2012 → 2013–15) | h1 | 5.2637 | **5.2911** |
| fold1 val | h2 | 5.7465 | **5.7817** |
| fold1 val | h4 | 5.5626 | **5.6032** |
| fold2 val (≤2015 → 2016–18) | h1 | 4.8541 | **4.8842** |
| fold2 val | h2 | 5.3669 | **5.3952** |
| fold2 val | h4 | 5.2762 | **5.3109** |
| fold3 val (≤2018 → 2019–21) | all | unchanged | unchanged (fold3 cutoff = main cutoff) |

Everything else is bit-identical, e.g. `temporal|val` seasonal_persistence:
h1 1.973392 (well-w 2.017420), h2 2.252358 (2.294504), h4 1.962054
(2.056051); n_eligible 84,159 / 74,030 / 70,309.

New views added by A3 (same predictions, wider denominator), `temporal|val`
full-population fallback MAE: h1 **1.9759**, h2 **2.2592**, h4 **1.9621**.

QC subgroup populations changed as intended by A2 (scope-fitted statistical
rules now applied per protocol), `temporal|val`, seasonal_persistence:

| population | before | after |
|---|---|---|
| `qc_clean_sensitivity` | 212,117 (MAE 1.860) | 208,957 (MAE 1.831) |
| `qc_flagged_remainder` | 15,773 (MAE 4.754) | 18,933 (MAE 4.595) |

The complete eligible population (228,498 examples) is unchanged and always
reported first; no example was added or removed by QC.

## 4. Part B — experimental decline labels (details: `docs/risk_label_design.md`)

Labels from `annual_change_m = future_depth − current_depth` (positive =
decline) on same-season annual (h4) examples; missing outcomes stay
**unknown**, never negative. Provisional primary: `annual_decline_10m`.

### B1 — training-only label audit (`outputs/risk/risk_label_audit.json`)

| scope | role | n labeled | positives | prevalence @1.0 m |
|---|---|---|---|---|
| `temporal\|train` | primary | 679,794 | 167,825 | **0.2469** |
| `fold_fold1\|train` | training-only reference | 395,571 | 93,337 | 0.2360 |
| `fold_fold2\|train` | training-only reference | 531,054 | 129,371 | 0.2436 |
| `fold_fold3\|train` | training-only reference | 679,794 | 167,825 | 0.2469 |
| `temporal\|val` | predefined robustness check | 70,309 | 14,148 | 0.2012 |

Threshold sensitivity on training (prevalence, share within ±0.10 m):
0.5 m → 0.3486 (5.11 %), 1.0 m → 0.2469 (3.33 %), 2.0 m → 0.1366 (1.41 %).

Missing annual outcomes on the full origin population (1,124,540
observations): reported by origin year / season / state (e.g. season-level
missing rates Jan 19.5 %, May 22.9 %, Aug 23.7 %, Nov 19.6 %).

**Recommended primary: `annual_decline_10m`** — chosen on interpretability +
coverage (round metre threshold, inside the predefined 1–25 % prevalence
band on training data: 0.5 m is 34.9 %, 2.0 m is 13.7 %), never on a
validation score. `test_splits_inspected: false`.

### B2 — development-only classification baselines

Identical populations per scope (`temporal|train` n = 442,462;
`temporal|val` n = 52,423; plus the three fold validation splits). Metrics on
`temporal|val` (common-population view — unchanged by the Q1/Q2 additions,
verified bit-identical against the pre-change backup):

| baseline | AP | ROC-AUC | Brier | F1 | balanced acc. |
|---|---|---|---|---|---|
| `train_prevalence` | 0.200 | 0.500 | 0.162 | 0.000 | 0.500 |
| `majority_class` | — | — | — | 0.000 | 0.500 |
| `previous_same_season_status` | 0.208 | 0.520 | — | 0.249 | 0.520 |
| `historical_decline_frequency` | 0.217 | 0.520 | 0.292 | 0.318 | 0.513 |
| `historical_trend_warning` | 0.194 | 0.443 | — | 0.252 | 0.457 |
| `regression_derived_warning` | **0.368** | **0.703** | — | **0.442** | **0.661** |

Brier is reported only for proportion-like scores; hard predictions are
typed `"hard score / indicator (NOT a probability)"` and
`calibrated_probability_claims: false` is recorded. No `|test` scope exists
in the output. Metric code is pure NumPy and cross-checked against
scikit-learn in the test suite.

#### Q1 — population accounting: 70,309 → 52,423 fully explained

Every scope now reports an **exclusive** `exclusion_breakdown` (first
failing reason in `EXCLUSION_REASONS` order) that sums exactly to
`n_excluded`, plus unconditional `input_availability` per input.
`temporal|val` (details: `docs/risk_label_design.md`):

| quantity | value |
|---|---|
| annual (h4) examples in split / complete labeled population | 70,309 / 70,309 (0 missing outcomes) |
| common population | 52,423 |
| excluded | 17,886 = **100 % `missing_previous_same_season_status`** |
| ↳ all other reasons (outcome / regression score / frequency / slope) | 0 / 0 / 0 / 0 |
| input availability | outcome 70,309 · prev status 52,423 · regression score 70,309 · decline frequency 68,667 · Theil–Sen slope 69,824 |

So the entire gap is rows with no observation at `origin−4` and/or
`origin−8` (the previous same-season change is undefined) — a
history-availability effect, not a time effect (identical
`origin_period` range 76–83 on both sides). The regression-derived score
exists for **all 70,309** rows (persistence fallback chain), and
frequency/slope are missing *only* inside the already-excluded group, so
the stricter common-population definition changed **no membership** in any
of the 8 protocol×split scopes.

A second view, `complete_population_evaluation`, scores **every labeled
row** with documented fallbacks (missing native score → scope training
prevalence as ranking score, training majority class as hard label; both
fit on that protocol's train split only). `temporal|val` (n = 70,309,
prevalence 0.2012):

| baseline | native | fallback | AP | ROC-AUC | Brier | F1 | bal. acc. |
|---|---|---|---|---|---|---|---|
| `train_prevalence` | 70,309 | 0 | 0.201 | 0.500 | 0.163 | 0.000 | 0.500 |
| `majority_class` | 70,309 | 0 | — | — | — | 0.000 | 0.500 |
| `previous_same_season_status` | 52,423 | 17,886 | 0.210 | 0.520 | — | 0.215 | 0.514 |
| `historical_decline_frequency` | 68,667 | 1,642 | 0.216 | 0.517 | 0.290 | 0.315 | 0.509 |
| `historical_trend_warning` | 69,824 | 485 | 0.191 | 0.436 | — | 0.245 | 0.452 |
| `regression_derived_warning` | 70,309 | 0 | 0.359 | 0.692 | — | 0.433 | 0.653 |

Every entry reports `n_native_score`, `n_fallback_score` (summing to `n`)
and the fallback policy string, so the uninformative share is explicit.

#### Q2 — the exact continuous score behind AP/ROC-AUC

Every baseline entry now carries `score_definition` + `score_range`. The
score behind `regression_derived_warning` is

```
score = pred_historical_trend − depth_current     (metres; positive = predicted decline)
```

the historical-trend baseline's OLS depth~period prediction extrapolated to
`origin+4` from origin-available observations (seasonal-median →
persistence fallback chain) minus the origin depth. Both inputs are
**float32** in the pipeline, widened to float64 before subtraction; this
expression reproduces the stored score column **bit-for-bit on all 669,186
scored rows** across the five scopes (artifacts read with
`float_precision="round_trip"`), and AP/ROC recomputed from that column
match the JSON to the last bit (`0.36803758783580737` / `0.7028289578448728`,
`temporal|val` common population). Float32 storage precision (~1e-5 m) is
five orders of magnitude below the 1.0 m threshold.

Constant-score identities, verified on the real output for **all five
scopes in both views**: `train_prevalence` AP == observed prevalence
**exactly** (delta 0.0; e.g. 0.20027468859088568 on the common population),
ROC-AUC exactly 0.5, and Brier == the analytic `p² − 2pπ + π`
(0.16233644411868742 vs 0.16233644411868745). Brier appears **iff** the
score is probability-like (`PROBABILITY_LIKE_SCORES`), in both views.

### B3 — three-year same-season deterioration feasibility

Eligible origins with a complete 12-period same-season window: 738,576
across 24,979 wells; within the temporal training window 545,253 origins /
22,340 wells = **63.9 %** of training-window origins (criteria: ≥ 5,000
origins, ≥ 500 wells, ≥ 10 % → **adequate: true**). Cumulative ≥ 1.0 m
deterioration prevalence among eligible training origins ≈ 0.265 (fold1) →
0.296 (fold3). Recommendation: the target *can* be defined and audited in a
later phase — **not** forced or trained on here.

### B4 — concepts

`docs/risk_label_design.md` separates annual decline event / sustained
deterioration / storage depletion / extraction-based CGWB categories, with
`disclaimer: NOT official CGWB classifications` and
`No external or fabricated validation`.

## 5. Tests

**103 passed** (~7 s) — `python -m pytest`.

| suite | tests |
|---|---|
| original GW2 suites | 62 |
| `tests/test_hardening.py` (A1–A7) | 24 |
| `tests/test_risk_labels.py` (Part B + metric cross-check + Q1/Q2 verification) | 17 |

New coverage includes: fold-median and fold-preprocessing perturbation
invariance, scope-mask exclusivity, per-scope QC fit invariance under
out-of-mask perturbation, origin-safe flags, fallback/native preservation,
reference verification, lock tamper refusal, membership-vs-original
comparison, quarantine-sensitivity accounting, warning-free R², reconciliation
sums, source-row accounting, label sign/monotonicity, unknown-not-negative
outcomes, training-only audit, identical baseline populations, feasibility
logic, and AP/ROC-AUC/Brier vs scikit-learn. Plus the two final
verification questions: exclusive exclusion-breakdown reconciliation for
every scope, complete-population evaluation with documented fallbacks,
constant-score AP == prevalence / ROC == 0.5 exactly and Brier == the
analytic `p² − 2pπ + π` (both at the metric level and through the real
`classification_baselines` code path), and the explicit continuous
`pred_historical_trend − depth_current` score definition behind
`regression_derived_warning`.

## 6. Limitations

1. **Development only.** Nothing here is a test-set result; the 2022–2024
   window stays locked until GW6.
2. **Experimental labels.** 0.5/1.0/2.0 m are project-defined physical
   thresholds, not CGWB categories; no external validation was performed or
   fabricated.
3. **Prevalence is sample-level**, not well-level or area-weighted; a few
   wells contribute many examples. Extremes do not drive the label: the ten
   largest same-season changes contribute 10 of 167,825 positives
   (0.006 %), and dropping the largest 1 % of changes moves training
   prevalence only from 0.2469 → 0.2393
   (`risk_label_audit.json → extreme_observation_contribution`).
4. **Missing outcomes** (≈20 % of origins have no exact same-season annual
   target) are excluded from label denominators; rates vary by season/year
   and are reported rather than imputed.
5. **B2 baselines are deliberately weak, non-learned rules** on a common
   population; AP/ROC-AUC near 0.5 for most of them is the honest floor a
   later model must beat, not a claim of predictability. The
   complete-population view makes the trade-off explicit: covering every
   labeled row costs uninformative fallback rows (e.g. 17,886 of 70,309 on
   `temporal|val` for `previous_same_season_status`), which is why the
   identical-common-population view remains the primary comparison.
6. **B3 is feasibility only** — the 3-year target is defined and counted,
   never trained or evaluated.
7. **A5 is structural accounting**: the cell-level quarantine variant is a
   retrospective upper bound, never used for training, tuning or evaluation,
   and it has no leakage-safe well registry.
8. **Runtime/memory**: peak RSS grew to 3.24 GB (from 1.51 GB) because the
   run now holds examples, manifests and QC fits simultaneously; runs on a
   smaller machine may need stage-by-stage execution.
