# GW2 Identity Audit (Task 3)

Source of truth: `outputs/identity/identity_audit.json` (+ mapping
`identity_mapping.csv.gz`, registry `well_registry.csv`, quarantine list
`quarantined_records.csv` — all under `outputs/identity/`).

## Rules (R1–R5)

| # | rule | effect |
|---|---|---|
| R1 | exact duplicate rows (all 122 columns equal) | dropped, counted as `deduplicated_records` |
| R2 | canonical well key = `code|name|district|tehsil|lat4|lon4` (coords rounded to 4 dp) | one canonical well per distinct key |
| R3 | conflicting measurements (same canonical well + period, different values) | **both involved rows quarantined**, counted, listed |
| R4 | metadata conflicts (same key, differing non-measurement metadata) | flagged only, no removal |
| R5 | leakage-prevention groups = union-find over shared station code OR ±0.001° colocation | groups kept disjoint across spatial splits |

## Verified counts (full dataset)

| quantity | value |
|---|---|
| raw well records | 32,299 |
| exact duplicates removed (R1) | 4 |
| quarantined conflicting records (R3) | 37 |
| records used for observations | 32,258 |
| conflicting well-periods / seasonal cells | 101 / 101 |
| repeated seasonal cells with identical values inside one canonical well (R3) | 8 |
| …of which touch a row later quarantined for a conflict | 7 |
| …surviving to transform (deduplicated there) | 1 (`processed/transform_summary.json → duplicate_cells_deduplicated`) |
| **canonical wells** | **32,237** |
| **leakage groups** | **21,823** |

Accounting identity: `32,299 − 4 − 37 = 32,258` records feed the transform;
every raw row has exactly one decision (`kept` / `deduplicated_exact_duplicate`
/ `quarantined_conflicting_measurement`) — no silent removals.

## Interpretation caveats (recorded in the audit)

- Canonical IDs are **deterministic hashes, not verified physical wells**;
  no external registry was consulted.
- Scientific-notation precision loss in 29,376 station codes cannot be undone.
- Leakage groups share information risk (same code or near-identical
  coordinates); group membership never implies wells are the same entity.
- Quarantine is conservative: one conflicting cell removes both rows from
  the observation table (37 records), keeping the conflict visible rather
  than guessing which value is correct.

## Tests covering these rules

`tests/test_identity.py` — accounting, dedup count, conflict quarantine +
no surviving conflicting well-period, code-collision non-merge, colocation
grouping, group partitioning, determinism; `tests/test_transform.py` —
one observation per well-period.
