# GW2 Split Design & Manifests (Task 7 + addendum #1/#2)

Sources: `outputs/splits/manifest_lock.json` (SHA-256 per manifest, frozen
before model development), `manifest_validation.json` (all checks pass,
`ok: true`), `coverage_check.json`, `split_summary.csv`,
`split_breakdown.csv`, `partitions.json`.

## Period design (coverage-checked first)

Coverage check confirmed all years 2000–2024 have target support, so the
proposed windows were **locked unchanged**:

- train: target years ≤ 2018 (origins ≤ period 75, Nov-2018)
- validation: 2019–2021 (origins ≥ 76)
- test: 2022–2024 — **locked**, evaluated once via `--final`
  (full chain + `evaluate-final`) — **reserved for GW6**, never run during
  development (GW2.5: no test inspection)

## Protocols (7 manifests)

| protocol | partitioning | embargo |
|---|---|---|
| `temporal` | by time | T1 + T2 |
| `spatial` | by leakage group (shared code / ±0.001° colocation) | T1 |
| `spatial_block` | by 2.0° geographic block (group-whole assignment) | T1 |
| `spatiotemporal` | leakage-group AND time | T1 + T2 |
| `fold_fold1` | expanding: train ≤2012, val 2013–2015 | T1 |
| `fold_fold2` | expanding: train ≤2015, val 2016–2018 | T1 |
| `fold_fold3` | expanding: train ≤2018, val 2019–2021 | T1 |

- **T1 (all protocols)**: every training *label* period < every validation
  *forecast origin* (`max_train_label < min_val_origin` verified per
  manifest).
- **T2 (temporal + spatiotemporal)**: train+val labels strictly precede
  every test origin (min test origin 88 = Jan-2022 for temporal/
  spatiotemporal — i.e. right after the last validation label Nov-2021;
  84 = Jan-2021 for T1-only protocols, where an h4 origin may precede the
  test window because its *target* lands in 2022).
- Folds are expanding/rolling-origin **inside the development period
  (≤2021)** — they never touch the locked test window (addendum #1).
- Blind subset: deterministic 25 % hash of each test split (`n_blind` in
  `split_summary.csv`); never on train/val.

## Verified split counts (examples summed over horizons h1+h2+h4)

| protocol | train | val | test |
|---|---|---|---|
| temporal | 2,029,316 | 228,498 | 156,108 |
| spatial | 1,417,930 | 35,415 | 36,929 |
| spatial_block | 1,611,468 | 22,884 | 27,841 |
| spatiotemporal | 1,417,930 | 35,415 | 24,836 |
| fold1 (train ≤2012 / val 2013–15) | 1,185,767 | 287,053 | — (locked) |
| fold2 (train ≤2015 / val 2016–18) | 1,603,569 | 334,063 | — (locked) |
| fold3 (train ≤2018 / val 2019–21) | 2,029,316 | 228,498 | — (locked) |

Temporal test h1 detail: 60,666 examples / 15,823 wells / 11,752 leakage
groups, target years 2022–2024, 15,243 blind. Per-horizon detail (target
years, blind counts, history/QC-clean counts):
`outputs/splits/split_summary.csv`.

## Validation checks (all pass — `manifest_validation.json`)

- T1 label-before-origin for every protocol/fold
- T2 test embargo for temporal + spatiotemporal
- label windows locked (train ≤2018, val 2019–21, test 2022–24)
- folds ≤2021 (never reach the test period)
- leakage-group disjointness across train/val/test for spatial protocols
- block disjointness for `spatial_block` (each leakage group assigned
  wholly to the block of its lexicographically-first well, so block
  partitions inherit group disjointness)
- unique example IDs; blind only on test at the configured fraction
- coverage decision recorded (`proposed_period_changes: []`)

## Unseen-well distinction (addendum #5)

Manifests carry `has_history`: an example with `has_history=false` in a
spatial split is an **unseen well with no training history**
(`no_prior_history` in subgroup metrics — renamed from
`cold_start_unmonitored` in GW2.5 A6: the observation at the origin is
always available, so these examples lack *prior* history rather than being
predictions at unmonitored locations), distinct from wells that simply lack
a season. Temporal splits have history for ~97–100 % of examples
(train h1: 658,802 / 676,616 with history).

## Lock, annotations and reconciliation (GW2.5 A4/A7)

- `manifest_lock.json` is **versioned** (`lock_version: 2`) and records two
  fingerprints per manifest: `sha256` (file bytes) and `membership_sha256`
  (over the immutable `MANIFEST_COLUMNS` only). Mutable QC annotations
  (`has_history`, `qc_clean_example`) are excluded from the membership
  fingerprint, so an annotation-only change is a *versioned replacement*
  that preserves the prior lock and manifests (`manifest_lock_v1.json`,
  `outputs/splits/v1/`), while a **membership** change hard-fails unless
  `splits.allow_membership_change` is set.
- `manifest_verification.json` compares the on-disk manifests against the
  frozen GW2 lock before anything is written; a mismatch raises `SplitError`.
- `population_reconciliation.json` (+ `.csv`) assigns **every** example of
  each protocol exactly one category (train / validation / test /
  embargoed / excluded_*), checks the categories sum to the total, that the
  manifest row count is reproduced, and that `excluded_other == 0`.
- `missingness_denominators.json` states the denominator of every
  seasonal-missingness figure (expected seasonal slots vs eligible
  examples with an exact target).

## Determinism

Manifests are frozen with SHA-256; re-running `run_splits` on identical
inputs reproduces byte-identical manifests
(`tests/test_splits.py::test_splits_are_deterministic`).
