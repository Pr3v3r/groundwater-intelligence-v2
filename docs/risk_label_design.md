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
  exact same rows (rows with an observed outcome, a previous same-season
  status and a regression-derived score); `n_common_population`,
  `n_examples_in_split` and `n_excluded` are reported.
* **Origin-safe history.** Previous status, decline frequency and the
  Theil–Sen slope are computed only from observations at periods ≤ the
  forecast origin (`origin_history_features`), with per-well prefix
  construction — no target-period information enters any baseline.
* **Metrics.** Ranking metrics (average precision, ROC-AUC) and the Brier
  score are reported where meaningful; thresholded precision / recall / F1 /
  balanced accuracy / accuracy / confusion matrix are always reported.
  Brier is reported **only** for proportion-like scores (`train_prevalence`,
  `historical_decline_frequency`) and never for hard indicators or slopes.
* **No calibrated-probability claims.** Hard predictions and raw scores are
  explicitly typed `"hard score / indicator (NOT a probability)"`;
  `calibrated_probability_claims: false` is recorded in the output.
* **Test splits are never evaluated** — no scope key ends in `|test`.

The metric implementations are pure NumPy (`gw2/metrics.py`) and are
cross-checked against scikit-learn in
`tests/test_risk_labels.py::test_classification_metrics_match_sklearn`.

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
Brier.
