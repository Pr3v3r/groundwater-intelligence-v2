"""GW2 Task 7 — deterministic, versioned evaluation splits.

Protocols
---------
temporal       Previously observed wells (>=1 training-period observation),
               future observation periods.
spatial        Disjoint leakage-prevention groups (held-out groups evaluated
               after the training-label embargo).
spatial_block  Disjoint 2-degree geographic blocks (held-out regions).
spatiotemporal Unseen leakage-prevention groups evaluated strictly on future
               periods, with the full temporal embargo.

Temporal embargo (GW2 addendum #2)
----------------------------------
* T1 (all protocols): every training **label** period must be strictly before
  every validation **forecast origin**.  Validation origins therefore start at
  train_max_year + 1 — not merely validation targets after the training
  cutoff.  This closes horizon-related leakage where e.g. a same-season-
  next-year target in Jan-2019 has its origin in Jan-2018 while training
  labels run through Nov-2018.
* T2 (temporal & spatiotemporal): train+validation labels must be strictly
  before every test origin (test origins start at val_max_year + 1).
  spatial / spatial_block enforce T1 only and are documented as pure
  spatial-transfer diagnostics (GW3 limitation, see report).

Expanding-window folds (addendum #1) run inside the development period
(targets <= 2021); the 2022-2024 test period is locked and untouched.

Manifests are deterministic, frozen with SHA-256 fingerprints, and validated
against every constraint above before use.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config, period_index, SEASONS, BASE_YEAR
from gw2.utils import log, stable_hash, sha256_file, write_csv_gz, write_json


class SplitError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
def coverage_check(cfg: Config, examples: pd.DataFrame, obs: pd.DataFrame) -> dict[str, Any]:
    """Verify actual period coverage BEFORE locking split windows."""
    by_target_year = {str(k): int(v) for k, v in
                      examples.groupby("target_year").size().items()}
    by_target_season = {str(k): int(v) for k, v in
                        examples.groupby("target_season", observed=True).size().items()}
    windows = {}
    for label, (y0, y1) in {
        "train": (BASE_YEAR, cfg.splits.train_max_year),
        "validation": (cfg.splits.val_min_year, cfg.splits.val_max_year),
        "test": (cfg.splits.test_min_year, cfg.splits.test_max_year),
    }.items():
        n = sum(by_target_year.get(str(y), 0) for y in range(y0, y1 + 1))
        years_present = [y for y in range(y0, y1 + 1) if by_target_year.get(str(y), 0) > 0]
        windows[label] = {
            "target_years": [y0, y1],
            "n_target_examples": n,
            "years_with_support": years_present,
            "complete_support": len(years_present) == (y1 - y0 + 1),
        }
    report = {
        "examples_by_target_year": by_target_year,
        "examples_by_target_season": by_target_season,
        "observations_by_year": {str(k): int(v) for k, v in obs.groupby("year").size().items()},
        "windows": windows,
        "decision": "",
        "proposed_period_changes": [],
    }
    if all(w["complete_support"] for w in windows.values()):
        report["decision"] = ("Provisional periods confirmed: all years 2000-2024 have "
                              "target support; train<=2018, val=2019-2021, test=2022-2024 "
                              "are locked as proposed.")
    else:
        missing = {k: [y for y in range(v["target_years"][0], v["target_years"][1] + 1)
                       if y not in v["years_with_support"]]
                   for k, v in windows.items() if not v["complete_support"]}
        report["proposed_period_changes"] = missing
        report["decision"] = ("Coverage gap detected — see proposed_period_changes; "
                              "periods must be revised BEFORE any model performance is examined.")
    return report


# ---------------------------------------------------------------------------
def _assign_partitions(items: list[str], seed: int, frac_train: float,
                       frac_val: float) -> dict[str, str]:
    """Deterministic hash-order partition of a sorted item list."""
    items = sorted(items)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(items))
    n = len(items)
    n_train = int(round(n * frac_train))
    n_val = int(round(n * frac_val))
    out: dict[str, str] = {}
    for rank, pos in enumerate(perm):
        part = "train" if rank < n_train else ("val" if rank < n_train + n_val else "test")
        out[items[pos]] = part
    return out


def build_partitions(cfg: Config, wells: pd.DataFrame) -> dict[str, Any]:
    groups = sorted(wells["leakage_group"].astype(str).unique())
    group_part = _assign_partitions(groups, cfg.splits.seed,
                                    cfg.splits.group_train_frac, cfg.splits.group_val_frac)

    size = cfg.splits.block_size_deg
    lat = pd.to_numeric(wells["latitude_num"], errors="coerce")
    lon = pd.to_numeric(wells["longitude_num"], errors="coerce")
    cells = [f"B{int(np.floor(la / size)):+03d}_{int(np.floor(lo / size)):+03d}"
             if not (np.isnan(la) or np.isnan(lo)) else "B_NA"
             for la, lo in zip(lat, lon)]
    wells = wells.assign(_block=cells)

    # A leakage group (shared code / colocation) can straddle a block boundary;
    # to keep block partitions leakage-group-disjoint, each group is assigned
    # wholly to the block of its lexicographically-first well.
    group_cell: dict[str, str] = {}
    for gid, w, cell in zip(wells["leakage_group"].astype(str),
                            wells["canonical_well_id"].astype(str), cells):
        if gid not in group_cell or w < group_cell[gid][0]:
            group_cell[gid] = (w, cell)
    wells["_block"] = [group_cell[g][1] for g in wells["leakage_group"].astype(str)]

    blocks = sorted(set(wells["_block"]))
    block_part = _assign_partitions(blocks, cfg.splits.seed + 1,
                                    cfg.splits.group_train_frac, cfg.splits.group_val_frac)
    well_block = dict(zip(wells["canonical_well_id"].astype(str), wells["_block"]))

    return {
        "group_partition": group_part,
        "block_partition": block_part,
        "well_block": well_block,
        "n_groups": len(groups),
        "n_blocks": len(blocks),
        "group_counts": pd.Series(list(group_part.values())).value_counts().to_dict(),
        "block_counts": pd.Series(list(block_part.values())).value_counts().to_dict(),
    }


# ---------------------------------------------------------------------------
def _blind_mask(example_ids: pd.Series, frac: float) -> np.ndarray:
    h = example_ids.map(lambda e: int(stable_hash(str(e), 8), 16) / 0xFFFFFFFF)
    return (h.to_numpy(dtype=np.float64) < frac)


def _eligible_wells_for_train(obs: pd.DataFrame, max_period: int) -> set[str]:
    return set(obs.loc[obs["period_index"] <= max_period, "canonical_well_id"]
               .astype(str).unique())


def select_protocol_examples(cfg: Config, examples: pd.DataFrame, obs: pd.DataFrame,
                             parts: dict[str, Any], protocol: str) -> dict[str, pd.DataFrame]:
    """Select train/val/test examples for one protocol under the embargoes."""
    sc = cfg.splits
    train_cutoff = period_index(sc.train_max_year, SEASONS[-1])   # 75 (Nov-2018)
    val_cutoff = period_index(sc.val_max_year, SEASONS[-1])       # 87 (Nov-2021)
    strict = protocol in sc.strict_test_embargo_protocols
    test_origin_min = (val_cutoff + 1) if strict else (train_cutoff + 1)
    val_origin_min = train_cutoff + 1                             # T1 for all protocols

    ex = examples
    keep = [c for c in MANIFEST_COLUMNS if c not in ("protocol", "split", "blind")] \
        + ["has_history", "qc_clean_example"]
    if protocol == "temporal":
        eligible = _eligible_wells_for_train(obs, train_cutoff)
        mask_well = ex["canonical_well_id"].astype(str).isin(eligible)
        train = ex[mask_well & (ex["target_period"] <= train_cutoff)]
        val = ex[mask_well & (ex["target_year"].between(sc.val_min_year, sc.val_max_year))
                 & (ex["origin_period"] >= val_origin_min)]
        test = ex[mask_well & (ex["target_year"].between(sc.test_min_year, sc.test_max_year))
                  & (ex["origin_period"] >= test_origin_min)]
    elif protocol in ("spatial", "spatiotemporal", "spatial_block"):
        if protocol == "spatial_block":
            part = ex["canonical_well_id"].astype(str).map(
                lambda w: parts["block_partition"][parts["well_block"][w]])
        else:
            part = ex["leakage_group"].astype(str).map(parts["group_partition"])
        train = ex[(part == "train") & (ex["target_period"] <= train_cutoff)]
        val = ex[(part == "val") & (ex["target_year"].between(sc.val_min_year, sc.val_max_year))
                 & (ex["origin_period"] >= val_origin_min)]
        test = ex[(part == "test") & (ex["target_year"].between(sc.test_min_year, sc.test_max_year))
                  & (ex["origin_period"] >= test_origin_min)]
    else:
        raise SplitError(f"Unknown protocol '{protocol}'. Choose from {sc.protocols}")

    out = {}
    for name, frame in (("train", train), ("val", val), ("test", test)):
        f = frame[keep].copy()
        f["protocol"] = protocol
        f["split"] = name
        out[name] = f
    return out


def select_fold_examples(cfg: Config, examples: pd.DataFrame, obs: pd.DataFrame,
                         fold: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Expanding-window fold inside the development period (T1 applied)."""
    train_cutoff = period_index(int(fold["train_max_year"]), SEASONS[-1])
    origin_min = train_cutoff + 1
    eligible = _eligible_wells_for_train(obs, train_cutoff)
    mask = examples["canonical_well_id"].astype(str).isin(eligible)
    train = examples[mask & (examples["target_period"] <= train_cutoff)]
    val = examples[mask
                   & examples["target_year"].between(int(fold["val_min_year"]),
                                                     int(fold["val_max_year"]))
                   & (examples["origin_period"] >= origin_min)]
    keep = [c for c in MANIFEST_COLUMNS if c not in ("protocol", "split", "blind")] \
        + ["has_history", "qc_clean_example"]
    out = {}
    for name, frame in (("train", train), ("val", val)):
        f = frame[keep].copy()
        f["protocol"] = f"fold_{fold['name']}"
        f["split"] = name
        out[name] = f
    return out


# ---------------------------------------------------------------------------
MANIFEST_COLUMNS = [
    "example_id", "protocol", "split", "horizon", "canonical_well_id", "leakage_group",
    "origin_period", "origin_year", "origin_season", "target_period", "target_year",
    "target_season", "state", "agency", "blind",
]


def validate_manifests(cfg: Config, manifests: dict[str, pd.DataFrame],
                       strict_protocols: set[str],
                       fold_cutoffs: dict[str, int] | None = None) -> dict[str, Any]:
    """Enforce every split constraint; raise on violation (evidence written out)."""
    errors: list[str] = []
    sc = cfg.splits
    train_cutoff = period_index(sc.train_max_year, SEASONS[-1])
    val_cutoff = period_index(sc.val_max_year, SEASONS[-1])
    fold_cutoffs = fold_cutoffs or {}
    checks: dict[str, Any] = {}

    for protocol, m in manifests.items():
        pchecks: dict[str, Any] = {}
        tr, va, te = m[m["split"] == "train"], m[m["split"] == "val"], m[m["split"] == "test"]
        base = protocol.split("|")[0] if "|" in protocol else protocol
        is_fold = base.startswith("fold_")
        effective_train_cutoff = fold_cutoffs.get(base, train_cutoff)

        # label windows
        if not tr.empty and int(tr["target_period"].max()) > effective_train_cutoff:
            errors.append(f"{protocol}: training labels beyond training cutoff "
                          f"({int(tr['target_period'].max())} > {effective_train_cutoff})")
        pchecks["max_train_label_period"] = int(tr["target_period"].max()) if not tr.empty else None
        pchecks["min_val_origin_period"] = int(va["origin_period"].min()) if not va.empty else None
        pchecks["max_val_label_period"] = int(va["target_period"].max()) if not va.empty else None
        pchecks["min_test_origin_period"] = int(te["origin_period"].min()) if not te.empty else None

        # T1: training labels strictly before validation origins
        if not tr.empty and not va.empty:
            if pchecks["max_train_label_period"] >= pchecks["min_val_origin_period"]:
                errors.append(
                    f"{protocol}: T1 violated — training label period "
                    f"{pchecks['max_train_label_period']} >= validation origin "
                    f"{pchecks['min_val_origin_period']}")
            pchecks["T1_train_labels_before_val_origins"] = True

        # T2 for strict protocols: train+val labels strictly before test origins
        if not tr.empty and not te.empty and base in strict_protocols:
            max_sel = max(pchecks["max_train_label_period"] or -1,
                          pchecks["max_val_label_period"] or -1)
            if max_sel >= pchecks["min_test_origin_period"]:
                errors.append(
                    f"{protocol}: T2 violated — selection label period {max_sel} >= "
                    f"test origin {pchecks['min_test_origin_period']}")
            pchecks["T2_train_val_labels_before_test_origins"] = True
        pchecks["test_embargo"] = "T1+T2" if base in strict_protocols else "T1 only"

        # target windows
        if not va.empty and not is_fold:
            if not va["target_year"].between(sc.val_min_year, sc.val_max_year).all():
                errors.append(f"{protocol}: validation labels outside 2019-2021")
        if not te.empty:
            if not te["target_year"].between(sc.test_min_year, sc.test_max_year).all():
                errors.append(f"{protocol}: test labels outside 2022-2024")

        # disjoint leakage groups / blocks for spatial protocols
        if base in ("spatial", "spatiotemporal", "spatial_block"):
            g_tr, g_va, g_te = (set(tr["leakage_group"].astype(str)),
                                set(va["leakage_group"].astype(str)),
                                set(te["leakage_group"].astype(str)))
            if (g_tr & g_va) or (g_tr & g_te) or (g_va & g_te):
                errors.append(f"{protocol}: leakage groups not disjoint across splits")
            pchecks["groups_disjoint"] = True
            pchecks["n_groups"] = {"train": len(g_tr), "val": len(g_va), "test": len(g_te)}

        # uniqueness: no duplicate target examples within a horizon and protocol
        dup = int(m["example_id"].duplicated().sum())
        if dup:
            errors.append(f"{protocol}: {dup} duplicate example_id entries")
        pchecks["n_examples"] = int(len(m))
        pchecks["n_examples_by_split"] = {k: int(v) for k, v in
                                          m["split"].value_counts().items()}
        pchecks["n_wells_by_split"] = {k: int(v) for k, v in
                                       m.groupby("split")["canonical_well_id"].nunique().items()}
        pchecks["duplicate_example_ids"] = dup
        checks[protocol] = pchecks

    report = {"ok": not errors, "errors": errors, "checks": checks,
              "rules": {
                  "T1": "training label periods strictly < validation origin periods (all protocols)",
                  "T2": "train+validation label periods strictly < test origin periods "
                        f"for {sorted(strict_protocols)}",
                  "label_windows": "train<=2018, val=2019-2021, test=2022-2024 (targets)",
                  "group_disjointness": "no leakage group shared across spatial splits",
                  "uniqueness": "example_id unique within each protocol manifest",
              }}
    if errors:
        raise SplitError("Split validation failed:\n  - " + "\n  - ".join(errors))
    return report


def summarize_manifests(manifests: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary rows by (protocol, split, horizon) + long breakdowns."""
    rows, breakdowns = [], []
    for protocol, m in manifests.items():
        for (split, horizon), g in m.groupby(["split", "horizon"], observed=True):
            rows.append({
                "protocol": protocol, "split": split, "horizon": int(horizon),
                "n_examples": int(len(g)),
                "n_wells": int(g["canonical_well_id"].nunique()),
                "n_leakage_groups": int(g["leakage_group"].nunique()),
                "target_year_min": int(g["target_year"].min()),
                "target_year_max": int(g["target_year"].max()),
                "n_blind": int(g["blind"].sum()) if "blind" in g else 0,
                "n_with_history": int(g.get("has_history", pd.Series(True, index=g.index)).sum()),
                "n_qc_clean": int(g.get("qc_clean_example",
                                        pd.Series(True, index=g.index)).sum()),
            })
            for dim in ("target_year", "target_season", "state", "agency"):
                vc = g[dim].value_counts(dropna=False)
                for k, v in vc.items():
                    breakdowns.append({"protocol": protocol, "split": split,
                                       "horizon": int(horizon), "dimension": dim,
                                       "value": str(k), "n_examples": int(v)})
    return pd.DataFrame(rows), pd.DataFrame(breakdowns)


# ---------------------------------------------------------------------------
def run_splits(cfg: Config, examples: pd.DataFrame, obs: pd.DataFrame,
               wells: pd.DataFrame) -> dict[str, Any]:
    """Stage: coverage check -> partitions -> manifests -> validation -> summaries."""
    out = cfg.output_dir / "splits"
    out.mkdir(parents=True, exist_ok=True)

    coverage = coverage_check(cfg, examples, obs)
    write_json(out / "coverage_check.json", coverage)
    log(f"coverage: {coverage['decision'][:80]}")

    parts = build_partitions(cfg, wells)
    write_json(out / "partitions.json", {
        "seed": cfg.splits.seed,
        "n_groups": parts["n_groups"], "n_blocks": parts["n_blocks"],
        "group_counts": {str(k): int(v) for k, v in parts["group_counts"].items()},
        "block_counts": {str(k): int(v) for k, v in parts["block_counts"].items()},
        "group_partition": parts["group_partition"],
        "block_partition": parts["block_partition"],
        "well_block": parts["well_block"],
    })

    strict = set(cfg.splits.strict_test_embargo_protocols)
    fold_cutoffs = {f"fold_{f['name']}": period_index(int(f["train_max_year"]), SEASONS[-1])
                    for f in cfg.splits.folds}
    manifests: dict[str, pd.DataFrame] = {}
    for protocol in cfg.splits.protocols:
        sel = select_protocol_examples(cfg, examples, obs, parts, protocol)
        m = pd.concat([sel["train"], sel["val"], sel["test"]], ignore_index=True)
        m["blind"] = False
        te_mask = m["split"] == "test"
        m.loc[te_mask, "blind"] = _blind_mask(
            m.loc[te_mask, "example_id"], cfg.splits.blind_frac)
        manifests[protocol] = m[MANIFEST_COLUMNS + ["has_history", "qc_clean_example"]]

    # expanding-window folds (development period only; test stays locked)
    for fold in cfg.splits.folds:
        sel = select_fold_examples(cfg, examples, obs, fold)
        m = pd.concat([sel["train"], sel["val"]], ignore_index=True)
        m["blind"] = False
        manifests[f"fold_{fold['name']}"] = m[MANIFEST_COLUMNS + ["has_history", "qc_clean_example"]]

    validation = validate_manifests(cfg, manifests, strict, fold_cutoffs)
    write_json(out / "manifest_validation.json", validation)

    # freeze manifests with fingerprints
    lock: dict[str, Any] = {"manifests": {}, "config_fingerprint_inputs": {
        "seed": cfg.splits.seed, "horizons": list(cfg.splits.horizons),
        "train_max_year": cfg.splits.train_max_year,
        "val_window": [cfg.splits.val_min_year, cfg.splits.val_max_year],
        "test_window": [cfg.splits.test_min_year, cfg.splits.test_max_year],
        "strict_test_embargo_protocols": sorted(strict),
        "folds": list(cfg.splits.folds),
    }}
    for name, m in manifests.items():
        path = out / f"manifest_{name}.csv.gz"
        write_csv_gz(m, path)
        try:
            shown = str(path.relative_to(cfg.root))
        except ValueError:          # output dir lives outside the repo (tests)
            shown = str(path)
        lock["manifests"][name] = {
            "path": shown,
            "sha256": sha256_file(path),
            "rows": int(len(m)),
            "frozen_before_model_development": True,
        }
    write_json(out / "manifest_lock.json", lock)

    summary, breakdown = summarize_manifests(manifests)
    summary.to_csv(out / "split_summary.csv", index=False)
    breakdown.to_csv(out / "split_breakdown.csv", index=False)

    log(f"splits: {len(manifests)} manifests frozen; validation ok={validation['ok']}")
    return {"coverage": coverage, "validation": validation,
            "summary": summary.to_dict("records"), "lock": lock,
            "manifests": manifests, "partitions": parts}
