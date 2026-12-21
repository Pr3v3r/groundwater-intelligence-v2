# GW2 Leakage-Aware QC Audit (Task 5, reworked in GW2.5 A2)

Source of truth: `outputs/audit/qc_audit.json` (per-scope statistical fits:
`outputs/audit/qc_protocol_rules.json`).

## Policy

**QC flags; it never removes.** Every observation stays in the population;
flags are labels consumed downstream (evaluation reports a separate
`qc_clean_sensitivity` population next to the complete eligible population).
Identity quarantines (R3) are handled upstream in the identity stage and are
the only record-level exclusions — always counted, never silent
(`outputs/audit/quarantine_sensitivity.json` quantifies their cost, A5).

The archive's retrospective `Output/` researcher-filtered subsets were **not**
used (`researchers_filtering_not_applied: true`).

## Layers (GW2.5 A2 — four disjoint layers + two meta-layers)

1. **Structural** — seasonal period bounds [0,99], finite depths, coordinates
   within the India bbox, schema/units at ingest. *Status: passed, 0 errors.*
2. **Documented physical** (`PHYSICAL_FLAG_COLS`) — convention: metres below
   ground surface, increasing positive = decline. Origin-safe,
   protocol-independent, no fitting:
   - `flag_negative`: 1,429 (925 wells) · `flag_zero`: 15,060 (1,829 wells)
   - `flag_above_documented_max`: 1 · `flag_below_documented_min`: 1
   - extreme examples recorded (top-20 by depth, e.g. 1374 m Karnataka 2023)
3. **Origin-safe per-well historical** (`flag_well_history_outlier`) —
   deviation of an observation from *its own well's prefix* median scaled by
   the prefix MAD (min 5 observations, robust z ≥ 6.0):
   - flagged: 42,314 observations across 14,189 wells
   - **invariant**: changing an observation after period *p* can never change
     the flag at *p* (tested: `tests/test_hardening.py::
     test_origin_safe_flags_do_not_read_the_future`)
4. **Protocol/fold training-fitted statistical** (`statistical_flags`) —
   global quantile bounds + per-well robust z-scores computed **only** from
   that scope's training observations; fitted in the `splits` stage to
   `outputs/audit/qc_protocol_rules.json`:
   - one fit per protocol *and* per expanding fold (`shared_thresholds_across_scopes: false`)
   - spatial protocols never fit on their held-out leakage groups/blocks;
     folds never fit on observations after their own cutoff
   - these flags are **evaluation-only subgroup labels** (`qc_population`):
     `qc_clean` vs `qc_flagged`, never features
   - perturbation-tested: `test_statistical_qc_fit_is_invariant_to_perturbation_outside_the_mask`,
     `test_scopes_do_not_share_statistical_thresholds`
5. **Target-side evaluation-only** — the same layers evaluated at the target
   period only to label the sensitivity population; target-side history may
   extend past the origin by construction, which is exactly why it never
   enters a feature or a fit.
6. **Feature eligibility** — first observations simply carry NaN history
   features (32,032 such observations); wells are never excluded for future
   or sparse history.

## Population accounting (full dataset)

| quantity | value |
|---|---|
| observations | 1,124,540 |
| QC-clean observations (physical + origin-safe well history) | 1,067,342 (94.9 %) |
| flagged (any physical or well-history flag) | 57,198 |

Flag counts overlap (an observation may carry several flags); the sum of
individual flags is therefore ≥ the flagged population. Statistical flags
are **not** included here — they are per-scope and reported in
`qc_protocol_rules.json`.

## Reporting populations

- **Complete eligible evaluation population** = all manifest examples
  (identity-quarantined records excluded upstream) — reported as the overall
  metrics in `development_metrics.json`. Never replaced by a filtered view.
- **`qc_clean_example`** (manifest annotation, protocol-independent) = the
  origin *and* target carry no physical and no origin-safe well-history flag.
- **`qc_clean_sensitivity` subgroup** = `qc_clean_example` optionally
  combined with the scope's statistical flags at evaluation time — reported
  alongside `qc_flagged_remainder` (`subgroup_metrics_*.csv`), never as a
  replacement for the overall numbers.

## Fitting guarantees (tested)

- **Origin-safety**: `tests/test_qc.py` and
  `tests/test_hardening.py::test_origin_safe_flags_do_not_read_the_future`
  shift every measurement after a cutoff by +7.77 m and assert every flag at
  periods ≤ the cutoff is bit-identical.
- **Per-scope fitting**: `fit_statistical_rules(obs, cfg, mask, scope)`
  reads only the scope's training mask; `tests/test_hardening.py::
  test_statistical_qc_fit_is_invariant_to_perturbation_outside_the_mask`
  perturbs every observation *outside* the mask for every scope (protocol +
  fold, temporal + spatial) and asserts the fitted parameters are unchanged.
- **No shared thresholds**: each fit records its own `scope`,
  `held_out_wells_excluded` and `n_train_observations`.
- **QC never becomes a feature**:
  `tests/test_hardening.py::test_qc_columns_are_never_model_features`.

## Tests

`tests/test_qc.py` — no removals, negatives/zeros flagged but retained,
structural rejection of bad coordinates, train-rule invariance under future
perturbation, clean-as-label-not-filter.
`tests/test_hardening.py` — scope masks, per-scope fits, origin-safe flags,
label-not-filter population.
