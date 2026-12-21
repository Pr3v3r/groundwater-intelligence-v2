# GW2.5 Risk-Label Design (Part B)

Source of truth: `outputs/risk/risk_label_audit.json`,
`outputs/risk/classification_baselines.json`,
`outputs/risk/sustained_deterioration_feasibility.json`,
`outputs/risk/risk_label_design.json`.

## 1. What the labels are

For every example whose target is the **same season one year later**
(horizon 4) we define the same-season annual change

```
annual_change_m = future_depth_m (origin + 4 periods) − current_depth_m (origin)
```

Positive `annual_change_m` means the water table got **deeper** — a decline.
Three experimental physical thresholds are defined:

| label | threshold | status |
|---|---|---|
| `annual_decline_05m` | ≥ 0.5 m/year | alternative |
| `annual_decline_10m` | ≥ 1.0 m/year | **provisional primary** |
| `annual_decline_20m` | ≥ 2.0 m/year | alternative (strict) |

Rules that are enforced in code and tested:

* **Missing outcomes are unknown, never negative.** An origin without an
  exact-period annual target is excluded from every prevalence denominator;
  it is never encoded as class 0 (`tests/test_risk_labels.py::
  test_missing_outcomes_are_unknown_never_negative`).
* **Labels are monotone in the threshold**: the 2.0 m positives are a subset
  of the 1.0 m positives, which are a subset of the 0.5 m positives.
* **These are experimental physical decline-event thresholds defined for
  this project.** They are *not* official CGWB resource/extraction
  classifications and must never be reported as such
  (`cfg.risk.disclaimer`).

## 2. B1 — training-only label audit

`outputs/risk/risk_label_audit.json` records, **on training partitions
only** (`temporal|train` primary, plus the three fold training splits as
training-only references):

* counts and prevalence at each threshold,
* the distribution of `annual_change_m` (mean/std/min/max and
  1/5/25/50/75/95/99 % quantiles),
* prevalence by year, season, state, agency, history-at-origin
  (`sparse_history(<4 obs)` vs `adequate_history`) and QC population
  (`qc_clean` vs `qc_flagged`),
* **threshold sensitivity**: prevalence at each threshold plus the share of
  examples lying within ±0.10 m of each threshold (how "decisive" the cut
  is),
* **extreme-observation contribution**: how many positives come from the ten
  largest changes, and how prevalence changes when the largest 1 % of
  changes are dropped (so a handful of artefacts cannot masquerade as a
  population-level signal),
* **missing-outcome rates on the full eligible origin population** (every
  observation row is a forecast origin), broken down by origin year,
  origin season and state.

Validation (`temporal|val`) appears **only** as the predefined robustness
check: prevalence is compared against training, and no threshold is chosen
from it. **Test splits are never inspected** (`test_splits_inspected:
false`).

### Recommended primary threshold

`annual_decline_10m` (1.0 m). The choice is made on **interpretability and
coverage**, not on any validation score:

* 0.5 / 1.0 / 2.0 m are round, physically legible metre thresholds;
* the primary label must sit inside the documented 1 %–25 % prevalence band
  on training data so that both classes are well represented for the
  development baselines;
* 1.0 m is the most interpretable "one metre in one year" decline event.

The band check and the resulting recommendation are computed and stored in
the audit (`recommendation`), not hard-coded assertions.

## 3. B2 — development-only classification baselines

`outputs/risk/classification_baselines.json` evaluates six baselines on the
annual (horizon-4) examples of development splits
(`temporal|train` as in-sample reference, `temporal|val` as the primary
development evaluation, and the three fold validation splits):

| baseline | score | decision rule |
|---|---|---|
| `train_prevalence` | constant = training prevalence | decline if prevalence ≥ 0.5 |
| `majority_class` | none (hard class only) | predict the majority training class |
| `previous_same_season_status` | 0/1 status of the change ending at `origin−4` | decline if that change ≥ threshold |
| `historical_decline_frequency` | share of the well's aligned same-season annual changes (ending at ≤ `origin−4`) that declined; **falls back to training prevalence** when fewer than `min_annual_changes_for_frequency` | decline if frequency ≥ 0.5 |
| `historical_trend_warning` | Theil–Sen slope of the well's same-season observations available at the origin | warn when slope > 0 (deepening) |
| `regression_derived_warning` | `pred_historical_trend − depth_current` (predicted annual change) | warn when ≥ threshold |

Guarantees:

* **Identical populations.** Within a scope every baseline is scored on the
  exact same rows — the common population: annual examples with an observed
  outcome, a previous same-season status, a regression-derived score, a
  historical decline frequency and a Theil–Sen slope (every input of every
  baseline finite, so no fill or silent zero is needed). Per scope the output
  reports `n_examples_in_split`, `n_labeled_complete_population`,
  `n_common_population` and `n_excluded`.
* **Origin-safe history.** Previous status, decline frequency and the
  Theil–Sen slope are computed only from observations at periods ≤ the
  forecast origin (`origin_history_features`), with per-well prefix
  construction — no target-period information enters any baseline.
* **Metrics.** Ranking metrics (average precision, ROC-AUC) and the Brier
  score are reported where meaningful; thresholded precision / recall / F1 /
  balanced accuracy / accuracy / confusion matrix are always reported.
  Brier is reported **only** for proportion-like scores (`train_prevalence`,
  `historical_decline_frequency`) — the module constant
  `PROBABILITY_LIKE_SCORES` — and never for hard indicators or slopes.
* **No calibrated-probability claims.** Hard predictions and raw scores are
  explicitly typed `"hard score / indicator (NOT a probability)"`;
  `calibrated_probability_claims: false` is recorded in the output.
* **Test splits are never evaluated** — no scope key ends in `|test`.

The metric implementations are pure NumPy (`gw2/metrics.py`) and are
cross-checked against scikit-learn in
`tests/test_risk_labels.py::test_classification_metrics_match_sklearn`.

### Population accounting — the 70,309 → 52,423 gap (Q1)

Every scope reports two evaluation views side by side:

1. **`baselines` — the common population** (the identical-rows view above);
2. **`complete_population_evaluation` — the complete labeled population**:
   *every* annual example of the split with an observed outcome (for
   `temporal|val`: all 70,309), so no row is silently dropped.

The `population` block reconciles them:

* `exclusion_breakdown` is an **exclusive partition** — each excluded row is
  counted under the *first* failing reason in `EXCLUSION_REASONS` order
  (`missing_annual_outcome` → `missing_previous_same_season_status` →
  `missing_regression_derived_score` → `missing_historical_decline_frequency`
  → `missing_theil_sen_slope`), and the counts sum **exactly** to `n_excluded`
  (enforced by a test for every scope);
* `input_availability` reports each input's *unconditional* availability on
  the complete annual population (a row may miss several inputs at once).

`temporal|val` accounting (the primary development evaluation):

| quantity | value |
|---|---|
| annual (h4) examples in split | 70,309 |
| complete labeled population | 70,309 (0 missing outcomes) |
| common population | **52,423** |
| excluded | **17,886** |
| ↳ `missing_annual_outcome` | 0 |
| ↳ `missing_previous_same_season_status` | **17,886** |
| ↳ `missing_regression_derived_score` | 0 |
| ↳ `missing_historical_decline_frequency` | 0 |
| ↳ `missing_theil_sen_slope` | 0 |

Input availability on those 70,309 rows: outcome 70,309 · previous
same-season status 52,423 · regression-derived score 70,309 · decline
frequency 68,667 · Theil–Sen slope 69,824.

**The whole gap is one cause.** All 17,886 exclusions are rows where the
previous same-season change `depth(origin−4) − depth(origin−8)` does not
exist — the well has no observation at `origin−4` and/or `origin−8`
(history-availability, not time-driven: the usable `origin_period` range is
identical, 76–83, on both sides of the split). The regression-derived score,
by contrast, exists for **all 70,309** rows because
`pred_historical_trend` carries the documented fallback chain
seasonal-median → persistence; decline frequency and Theil–Sen slope are
missing *only* inside the already-excluded group (0 additional exclusions,
verified in all 8 protocol×split scopes), so the common-population
membership — and every number in the B2 table — is unchanged by the stricter
definition.

**Documented fallbacks (complete-population view).** A labeled row without a
native score for a given baseline receives the scope's **training
prevalence** as its ranking score and the **training majority class** as its
hard label — both fit on that protocol's *train* split only, never on the
evaluated split, hence origin-available and uninformative by construction.
Each entry reports `n_native_score`, `n_fallback_score` (they sum to `n`) and
the `fallback_policy` string (`COMPLETE_POPULATION_FALLBACK`), so the amount
of uninformative data is always explicit rather than hidden.

### Score definitions — what AP/ROC-AUC are computed from (Q2)

Every baseline entry (both views) carries `score_definition` (module
constant `SCORE_DEFINITIONS`) and `score_range`, so each ranking number is
traceable to one explicit continuous quantity:

| baseline | exact score behind AP / ROC-AUC |
|---|---|
| `train_prevalence` | constant = train-split prevalence (range `[p, p]`) |
| `majority_class` | none — hard class only, AP/ROC undefined |
| `previous_same_season_status` | hard indicator `1{prev_same_season_change ≥ thr}` (range `{0, 1}`) |
| `historical_decline_frequency` | proportion in [0, 1] of the well's aligned same-season changes ending ≤ `origin−4` that are ≥ 0 |
| `historical_trend_warning` | hard indicator `1{Theil–Sen slope > 0}` (range `{0, 1}`) |
| `regression_derived_warning` | **continuous** `pred_historical_trend − depth_current` = predicted annual change in metres |

For `regression_derived_warning` the two inputs are stored as **float32**
(`pred_historical_trend` is the OLS depth~period extrapolation to the target
period from origin-available observations, with the persistence fallback;
`depth_current` is the origin depth) and are widened to float64 before the
subtraction. This exact expression reproduces the stored score column
**bit-for-bit on all 669,186 scored rows** across the five scopes when the
artifacts are read with `float_precision="round_trip"`, and AP/ROC recomputed
from that column match `classification_baselines.json` to the last bit
(`0.36803758783580737` / `0.7028289578448728` on `temporal|val`). The
float32 storage precision (~1e-5 m) is five orders of magnitude below the
1.0 m decision threshold.

Constant-score sanity checks (now tests):

* `train_prevalence` AP equals the observed prevalence of the identical
  population **exactly** (delta 0.0) in every scope and in both views, and
  ROC-AUC is exactly 0.5 — a constant score carries no ranking information;
* its Brier score equals the analytic closed form `p² − 2pπ + π`
  (0.16233644411868742 vs 0.16233644411868745 computed independently);
* Brier is present **iff** the score is probability-like
  (`PROBABILITY_LIKE_SCORES`), in both the common and the complete view.

## 4. B3 — three-year same-season deterioration feasibility

`outputs/risk/sustained_deterioration_feasibility.json` reports, for a
*secondary* target describing **sustained** deterioration rather than a
single-year event:

* cumulative same-season change over a complete 12-period (3-year) window,
  `depth(p) − depth(p−12)`, plus the count of same-season observations inside
  the window (Theil–Sen needs ≥ 2 points; the two endpoints guarantee that);
* eligible origins and eligible wells, and the same counts restricted so
  that the **complete window lies at or before each training cutoff**
  (temporal and every fold);
* prevalence of the ≥ 1.0 m cumulative deterioration among eligible
  training origins (feasibility information only);
* a coverage verdict against documented adequacy criteria
  (≥ 5,000 eligible origins, ≥ 500 wells, ≥ 10 % of training-window
  origins).

If the criteria are not met the recommendation is explicitly **"do not
force"** — report the target as infeasible with the current record length
rather than fabricating labels. No model is trained on this target in
GW2.5.

## 5. B4 — concepts that must not be conflated

| concept | meaning here |
|---|---|
| **annual decline event** | one observed same-season year-over-year depth increase ≥ threshold. A single change: not a trend, not a cause. |
| **sustained deterioration** | multi-year same-season deterioration: cumulative 3-year depth increase plus a positive Theil–Sen slope. Requires persistence across three observations of the same season. |
| **storage depletion** | long-run reduction of aquifer storage. A physical, multi-year, spatially aggregated quantity this dataset **cannot** measure: seasonal depths at scattered wells with no specific-yield, abstraction or recharge terms are not a storage measurement. Nothing in GW2/GW2.5 estimates storage depletion. |
| **extraction-based CGWB categories** | official classifications derived from extraction (category / stage of groundwater development, extraction vs recharge, long-term monitoring assessment). They require abstraction and recharge data this repository does not hold, so **no** CGWB category is computed, predicted or validated here. |

Relationship: the experimental labels are decline-event indicators derived
from observed water-level changes. They may be *consistent with*
deterioration or with extraction pressure, but they are neither necessary
nor sufficient for any of the concepts above.

## 6. Validation statement

**No external or fabricated validation was performed.** No CGWB report
figures, district rankings or official thresholds were reproduced,
approximated or claimed. Any future comparison with official categories
must use independently obtained official data and be labelled as such.

## 7. Tests

`tests/test_risk_labels.py` — label sign convention and monotonicity,
missing-outcome handling, training-only audit (no `|test` scope), extreme
and threshold-sensitivity accounting, identical baseline populations,
metric completeness, Brier policy, feasibility recommendation logic,
concept definitions, and the scikit-learn cross-check of AP / ROC-AUC /
Brier. Plus the two verification questions:

* `test_exclusion_breakdown_reconciles_for_every_scope` — the exclusive
  breakdown sums exactly to `n_excluded`, the population ladder
  `common ≤ labeled ≤ in-split` holds, and every baseline carries a
  `score_definition`;
* `test_complete_population_evaluation_with_documented_fallbacks` —
  complete-population `n` equals `n_labeled_complete_population`,
  `n_native + n_fallback = n`, the fallback policy string appears exactly
  when a fallback is used, and Brier is present iff probability-like in
  *both* views;
* `test_constant_score_ap_equals_prevalence_and_brier_closed_form` —
  constant score ⇒ AP == prevalence and ROC == 0.5 *exactly*, Brier == the
  analytic `p² − 2pπ + π`;
* `test_train_prevalence_baseline_is_constant_exactly_through_pipeline` —
  the same identities hold through the real `classification_baselines`
  code path in every scope and both views;
* `test_regression_derived_warning_score_is_explicit_continuous_change` —
  the score definition names `pred_historical_trend - depth_current`, the
  score is genuinely continuous (finite non-empty `score_range`), and no
  Brier is reported for it.
