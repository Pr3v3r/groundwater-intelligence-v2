# Groundwater 2.0 (GW2)

A clean, modular, reproducible ML data/evaluation foundation for seasonal
groundwater-depth forecasting in India. GW2 delivers **data + evaluation
infrastructure only**: ingestion, identity resolution, wide→long transform,
leakage-aware QC, historical-only features, deterministic split manifests,
five naive baselines, and an automated test suite. **No learned model is
trained in GW2** (no RF/XGBoost/NN) — that starts in GW3.

**GW2.5** (this revision) applies an independent audit's hardening
corrections (A1–A7: per-fold fitting, strict QC scope separation, coverage
fallbacks, manifest-lock enforcement, quarantine sensitivity, warning/
terminology fixes, population reconciliation) and adds *experimental*
same-season annual-decline risk labels with development-only classification
baselines (Part B, B1–B4). See `docs/GW2_HARDENING.md`,
`docs/risk_label_design.md` and `docs/GW2_5_REPORT.md`.

## Layout

```
gw2/                 package (config, schema, ingest, identity, transform,
                     qc, features, sensitivity, splits, metrics, preprocess,
                     baselines, risk_labels)
scripts/run_gw2.py   stage orchestrator (CLI)
tests/               pytest suite (hermetic, synthetic fixtures)
data/raw/            raw datasets (never committed)
legacy/mlproj.zip    original legacy archive (unchanged, never committed)
outputs/             machine-readable evidence (audits, manifests, metrics)
outputs/archive_gw2_original/   pre-GW2.5 evidence preserved on disk
docs/                human-readable deliverables
```

## Environment

Tested on an 8 GB Apple Silicon Mac with free local tools only:

| component | version |
|---|---|
| Python | 3.12.7 (Anaconda CPython) |
| pandas | 3.0.6 |
| numpy | 1.26.4 |
| pytest | 7.4.4 |

Exact versions recorded per run in `outputs/run/env_versions.json`.
Install: `pip install -r requirements.txt`

## Reproduction commands

Run from the repository root:

```bash
# 1. Full development pipeline (ingest -> identity -> transform -> qc ->
#    features -> sensitivity -> splits -> preprocess -> predict -> evaluate
#    -> risk).  Writes all evidence under outputs/; ~8.5 min (505 s),
#    peak RSS ~3.3 GB.
python scripts/run_gw2.py \
  --stage ingest --stage identity --stage transform --stage qc \
  --stage features --stage sensitivity --stage splits \
  --stage preprocess --stage predict --stage evaluate --stage risk

# 2. Test suite (hermetic synthetic data; no real data needed; 103 tests, ~7 s)
python -m pytest

# 3. FINAL locked test evaluation — single-shot, refuses re-runs.
#    Reserved for GW6 (after model selection is frozen); never run during
#    development.  (--final appends evaluate-final to the full stage chain,
#    because stages share in-memory state)
python scripts/run_gw2.py --final
```

Stage subsets are supported (any `--stage` flags, kept in canonical order),
but stages share **in-memory state** — a run must start from `ingest`
(the earliest requested stage rebuilds everything it needs downstream).
Example: `--stage ingest --stage identity --stage transform` stops after
transform; adding `--stage features` continues the chain in the same
process.

## Evidence map (every reported number has a source file)

| claim | source |
|---|---|
| dataset shape, fingerprints, collisions, Kaggle audit | `outputs/audit/dataset_audit.json` |
| identity counts, rules, quarantine, leakage groups | `outputs/identity/identity_audit.json` |
| raw-row / canonical-identity reconciliation | `outputs/identity/source_row_accounting.json` |
| QC flags, removal policy, four QC scopes | `outputs/audit/qc_audit.json` |
| per-protocol/fold statistical QC fits | `outputs/audit/qc_protocol_rules.json` |
| whole-row vs cell-level quarantine sensitivity (A5) | `outputs/audit/quarantine_sensitivity.json` |
| coverage check (periods locked) | `outputs/splits/coverage_check.json` |
| split manifests + SHA-256/membership lock (v2) | `outputs/splits/manifest_lock.json` |
| lock verification vs the frozen GW2 manifests | `outputs/splits/manifest_verification.json` |
| preserved pre-revision lock + manifests | `outputs/splits/manifest_lock_v1.json`, `outputs/splits/v1/` |
| manifest validation (T1/T2/disjointness) | `outputs/splits/manifest_validation.json` |
| per-protocol population reconciliation (A7) | `outputs/splits/population_reconciliation.json` |
| missingness denominators (structural vs prediction) | `outputs/splits/missingness_denominators.json` |
| per-split counts | `outputs/splits/split_summary.csv` |
| baseline validation metrics (obs- and well-weighted) | `outputs/baselines/development_metrics.json` |
| seasonal-coverage reference verification (A3) | `outputs/baselines/coverage_reference_check.json` |
| subgroup metrics (decline/history/season/state/agency/QC) | `outputs/baselines/subgroup_metrics_*.csv` |
| raw validation predictions | `outputs/baselines/raw_predictions_*.csv.gz` |
| baseline fallback counts (trend + seasonal) | `outputs/baselines/baseline_fallbacks.json` |
| training-only thresholds (per protocol/fold) | `outputs/preprocess/thresholds.json` |
| decline-label audit (training only) | `outputs/risk/risk_label_audit.json` |
| development classification baselines | `outputs/risk/classification_baselines.json` |
| three-year deterioration feasibility | `outputs/risk/sustained_deterioration_feasibility.json` |
| label concept definitions + CGWB disclaimer | `outputs/risk/risk_label_design.json` |
| runtime + peak memory per stage | `outputs/run/run_metrics.json` |
| environment versions | `outputs/run/env_versions.json` |
| resolved config actually used | `outputs/run/resolved_config.json` |

## Key guarantees (enforced by tests)

- **No silent removals** — QC flags only; identity dedup/quarantine is
  explicit and counted.
- **Exact-period targets** — a target exists only when an observation sits
  exactly at `origin + horizon`; never nearest-observation substitution.
- **Historical-only features** — future-perturbation test: shifting every
  measurement after a cut period leaves all features for origins ≤ cut
  bit-identical.
- **Training labels precede validation origins** (T1 for all protocols; T2
  embargo for temporal/spatiotemporal).
- **Leakage-group disjointness** across spatial splits (shared station code
  or ±0.001° colocation).
- **Training-only preprocessing** — means/stds/frequencies/subgroup
  thresholds fitted on train splits only, *per protocol and per fold*.
- **Strict QC scope separation** — no statistical threshold is shared across
  protocols/folds; spatial fits never read held-out wells; fold fits never
  read past their own cutoff.
- **Locked evaluation population** — manifest SHA-256 + membership
  fingerprints verified before anything is overwritten; membership changes
  hard-fail unless explicitly opted in; every run re-checks the live
  manifests against the preserved **original GW2** lock + manifests
  (`manifest_verification.json → preserved_original`).
- **QC is labels, never features** — the four QC layers are reported as
  subgroups; no flag column appears in any feature list.
- **Determinism** — identical inputs ⇒ byte-identical outputs.

## Restrictions honored

- Kaggle + research datasets are **never merged** (Kaggle audited only).
- No retrospective researcher filtering (archive's `Output/` subset unused).
- No official depletion-risk claims; canonical well IDs are hashes, not
  verified physical wells.
- Decline labels are **experimental physical thresholds**, never CGWB
  classifications; no external validation is fabricated.
- Test period 2022–2024 locked; the final evaluation is single-shot,
  guarded, and **reserved for GW6** — not GW3.
- `legacy/mlproj.zip` preserved unchanged.
- Pre-GW2.5 evidence preserved in git history and in
  `outputs/archive_gw2_original/` (gitignored).
