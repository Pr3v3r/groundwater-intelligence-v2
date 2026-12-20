# GW2 Leakage-Aware QC Audit (Task 5)

Source of truth: `outputs/audit/qc_audit.json`.

## Policy

**QC flags; it never removes.** Every observation stays in the population;
flags are labels consumed downstream (evaluation reports a separate
`qc_clean_sensitivity` population next to the complete eligible population).
Identity quarantines (R3) are handled upstream in the identity stage and are
the only record-level exclusions — always counted, never silent.

The archive's retrospective `Output/` researcher-filtered subsets were **not**
used (`researchers_filtering_not_applied: true`).

## Layers

1. **Structural** — seasonal period bounds [0,99], finite depths, coordinates
   within the India bbox, schema/units at ingest. *Status: passed, 0 errors.*
2. **Documented physical** — convention: metres below ground surface,
   increasing positive = decline. Flags (not removals):
   - `flag_negative`: 1,429
   - `flag_zero`: 15,060
   - `flag_above_documented_max`: 1 · `flag_below_documented_min`: 1
   - extreme examples recorded (top-20 by depth, e.g. 1374 m Karnataka 2023).
3. **Train-fitted statistical rules** — thresholds computed from **training
   periods only** (future-perturbation invariant, tested):
   - `flag_extreme_train_range`: 2,729
   - `flag_well_robust_outlier`: 26,012 (per-well robust rule where history
     allows)

## Population accounting (full dataset)

| quantity | value |
|---|---|
| observations | 1,124,540 |
| QC-clean observations | 1,082,490 (96.3 %) |
| flagged (any flag) | 42,050 |

Flag counts overlap (an observation may carry several flags); the sum of
individual flags is therefore ≥ the flagged population.

## Reporting populations

- **Complete eligible evaluation population** = all manifest examples
  (identity-quarantined records excluded upstream) — reported as the overall
  metrics in `development_metrics.json`.
- **`qc_clean_sensitivity`** = examples whose origin *and* target are
  QC-clean — reported as a subgroup alongside `qc_flagged_remainder`
  (`subgroup_metrics_*.csv`), never as a replacement for the overall numbers.

## Train-only fitting guarantee

`fit_train_rules` reads only observations with `period_index ≤ 75`
(Nov-2018). `tests/test_qc.py::test_training_rules_invariant_to_future_perturbation`
shifts every measurement after the cutoff by +7.77 m and asserts all fitted
rule parameters are unchanged.

## Tests

`tests/test_qc.py` — no removals, negatives/zeros flagged but retained,
structural rejection of bad coordinates, train-rule invariance under future
perturbation, clean-as-label-not-filter.
