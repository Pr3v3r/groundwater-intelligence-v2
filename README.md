# Groundwater 2.0 (GW2)

A clean, modular, reproducible ML data/evaluation foundation for seasonal
groundwater-depth forecasting in India. GW2 delivers **data + evaluation
infrastructure only**: ingestion, identity resolution, wide→long transform,
leakage-aware QC, historical-only features, deterministic split manifests,
five naive baselines, and an automated test suite. **No learned model is
trained in GW2** (no RF/XGBoost/NN) — that starts in GW3.

## Layout

```
gw2/                 package (config, schema, ingest, identity, transform,
                     qc, features, splits, metrics, preprocess, baselines)
scripts/run_gw2.py   stage orchestrator (CLI)
tests/               pytest suite (hermetic, synthetic fixtures)
data/raw/            raw datasets (never committed)
legacy/mlproj.zip    original legacy archive (unchanged, never committed)
outputs/             machine-readable evidence (audits, manifests, metrics)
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
#    features -> splits -> preprocess -> predict -> evaluate).
#    Writes all evidence under outputs/; ~9.5 min, peak RSS ~1.51 GB.
python scripts/run_gw2.py \
  --stage ingest --stage identity --stage transform --stage qc \
  --stage features --stage splits --stage preprocess \
  --stage predict --stage evaluate

# 2. Test suite (hermetic synthetic data; no real data needed; ~3 s)
python -m pytest

# 3. FINAL locked test evaluation — single-shot, refuses re-runs.
#    ONLY after model selection is frozen (GW3). Do not run during development.
#    (--final appends evaluate-final to the full stage chain, because stages
#    share in-memory state)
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
| QC flags, removal policy, train-fitted rules | `outputs/audit/qc_audit.json` |
| coverage check (periods locked) | `outputs/splits/coverage_check.json` |
| split manifests + SHA-256 lock | `outputs/splits/manifest_lock.json` |
| manifest validation (T1/T2/disjointness) | `outputs/splits/manifest_validation.json` |
| per-split counts | `outputs/splits/split_summary.csv` |
| baseline validation metrics (obs- and well-weighted) | `outputs/baselines/development_metrics.json` |
| subgroup metrics (decline/history/season/state/agency/QC) | `outputs/baselines/subgroup_metrics_*.csv` |
| raw validation predictions | `outputs/baselines/raw_predictions_*.csv.gz` |
| baseline trend-fallback counts | `outputs/baselines/baseline_fallbacks.json` |
| training-only thresholds | `outputs/preprocess/thresholds.json` |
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
  thresholds fitted on train splits only.
- **Determinism** — identical inputs ⇒ byte-identical outputs.

## Restrictions honored

- Kaggle + research datasets are **never merged** (Kaggle audited only).
- No retrospective researcher filtering (archive's `Output/` subset unused).
- No official depletion-risk claims; canonical well IDs are hashes, not
  verified physical wells.
- Test period 2022–2024 locked; final evaluation is single-shot and guarded.
- `legacy/mlproj.zip` preserved unchanged.
