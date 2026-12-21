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

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config, period_index, SEASONS, BASE_YEAR
from gw2.utils import (fingerprint_frame, log, read_json, sha256_file, stable_hash,
                       write_csv_gz, write_json)


class SplitError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Immutable example membership (GW2.5 A4)
# ---------------------------------------------------------------------------
def membership_fingerprint(manifest: pd.DataFrame) -> str:
    """SHA-256 over the *immutable example membership* columns only.

    QC subgroup annotations (``has_history``, ``qc_clean_example``) are
    deliberately excluded: they are mutable labels, never part of the locked
    evaluation population.  Every value is rendered as a normalised string so
    the fingerprint is identical whether it is computed from the in-memory
    frame or from the CSV on disk.
    """
    missing = [c for c in MANIFEST_COLUMNS if c not in manifest.columns]
    if missing:
        raise SplitError(f"manifest is missing membership columns: {missing}")
    sub = (manifest[MANIFEST_COLUMNS]
           .sort_values("example_id", kind="mergesort")
           .reset_index(drop=True))
    normalised = pd.DataFrame({c: sub[c].astype("string").fillna("")
                               for c in MANIFEST_COLUMNS})
    return fingerprint_frame(normalised)


ANNOTATION_COLUMNS = ["has_history", "qc_clean_example"]


def _resolve_recorded_path(entry: dict[str, Any], cfg: Config) -> Path:
    p = Path(str(entry["path"]))
    return p if p.is_absolute() else (cfg.root / p)


def verify_previous_manifest_lock(cfg: Config, out: Path) -> tuple[dict[str, Any] | None,
                                                                  dict[str, str],
                                                                  dict[str, Any]]:
    """Verify the frozen manifest fingerprints BEFORE anything is overwritten.

    Returns ``(previous_lock, frozen_membership_fingerprints, verification)``.
    Raises :class:`SplitError` if a previously frozen file no longer matches
    its recorded SHA-256 (evidence tampering / silent replacement).
    """
    lock_path = out / "manifest_lock.json"
    if not lock_path.exists():
        return None, {}, {"previous_lock_present": False,
                          "frozen_files_verified": 0,
                          "membership_fingerprints_established_from": []}

    previous = read_json(lock_path)
    prev_version = int(previous.get("lock_version", 1))
    verification: dict[str, Any] = {
        "previous_lock_present": True,
        "previous_lock_version": prev_version,
        "frozen_files_verified": 0,
        "frozen_file_mismatches": [],
        "membership_fingerprints_established_from": [],
        "membership_fingerprints": {},
    }
    frozen_membership: dict[str, str] = {}
    for name, entry in sorted(previous.get("manifests", {}).items()):
        path = _resolve_recorded_path(entry, cfg)
        if not path.exists():
            verification["frozen_file_mismatches"].append(
                {"manifest": name, "problem": "frozen file missing", "path": str(path)})
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            verification["frozen_file_mismatches"].append(
                {"manifest": name, "problem": "sha256 mismatch",
                 "expected": entry["sha256"], "actual": actual, "path": str(path)})
            continue
        verification["frozen_files_verified"] += 1
        if entry.get("membership_sha256"):
            frozen_membership[name] = entry["membership_sha256"]
            verification["membership_fingerprints"][name] = entry["membership_sha256"]
        else:
            # GW2 lock (v1) predates membership fingerprints: derive them from
            # the frozen file itself so the evaluation population is compared
            # against the ORIGINAL GW2 manifests.
            old = pd.read_csv(path, keep_default_na=False)
            frozen_membership[name] = membership_fingerprint(old)
            verification["membership_fingerprints_established_from"].append(name)
            verification["membership_fingerprints"][name] = frozen_membership[name]
            del old

    if verification["frozen_file_mismatches"]:
        raise SplitError(
            "Frozen manifest evidence does not match the recorded fingerprints — "
            "refusing to overwrite locked evaluation populations:\n  - "
            + "\n  - ".join(
                f"{m['manifest']}: {m['problem']} ({m.get('expected', '')[:16]}...)"
                for m in verification["frozen_file_mismatches"]))
    if previous.get("manifests") and not frozen_membership:
        raise SplitError("Could not establish frozen membership fingerprints.")
    return previous, frozen_membership, verification


def verify_preserved_original(cfg: Config, out: Path,
                              current_membership: dict[str, str]) -> dict[str, Any]:
    """GW2.5 A4 — compare the live manifests with the preserved ORIGINAL GW2
    evidence (``outputs/splits/v1/`` + ``manifest_lock_v1.json``).

    Two independent checks:

    * **bytes**: every preserved manifest still matches the SHA-256 recorded
      in the original GW2 lock (proves the original evidence was not edited);
    * **membership**: the immutable example-membership fingerprint of each
      preserved manifest equals the fingerprint of the manifest currently in
      use (proves the evaluation population itself never changed — only the
      mutable QC annotations differ).
    """
    orig_lock_path = out / "manifest_lock_v1.json"
    keep = out / "v1"
    if not orig_lock_path.exists():
        return {"present": False,
                "note": "no preserved original lock found (first GW2.5 run "
                        "or output directory outside the repository)"}
    orig = read_json(orig_lock_path)
    if int(orig.get("lock_version", 1)) != 1:
        return {"present": True, "original_lock_is_version_1": False,
                "note": "preserved lock is not the original GW2 lock"}
    bytes_ok: dict[str, bool] = {}
    membership: dict[str, str] = {}
    for name, entry in sorted(orig.get("manifests", {}).items()):
        p = keep / f"manifest_{name}.csv.gz"
        if not p.exists():
            bytes_ok[name] = False
            continue
        bytes_ok[name] = sha256_file(p) == entry["sha256"]
        df = pd.read_csv(p, keep_default_na=False)
        membership[name] = membership_fingerprint(df)
        del df
    mismatches = {n: {"original_gw2": membership[n],
                      "current": current_membership.get(n)}
                  for n in membership
                  if membership.get(n) != current_membership.get(n)}
    return {
        "present": True,
        "original_lock": "outputs/splits/manifest_lock_v1.json",
        "original_manifests_dir": "outputs/splits/v1",
        "n_manifests_compared": len(membership),
        "all_preserved_bytes_match_original_lock": bool(bytes_ok)
        and all(bytes_ok.values()),
        "byte_check_by_manifest": bytes_ok,
        "membership_matches_original_by_manifest": {
            n: membership[n] == current_membership.get(n) for n in membership},
        "membership_mismatches_vs_original_gw2": mismatches,
        "evaluation_population_unchanged_since_original_gw2":
            bool(membership) and not mismatches
            and set(membership) == set(current_membership),
        "annotation_note": "qc_clean_example (and only it) may differ from the "
                           "original GW2 manifests: it is a mutable QC "
                           "annotation, excluded from the membership fingerprint",
    }


def preserve_previous_lock(cfg: Config, out: Path, previous: dict[str, Any],
                           preserve_files: bool = True) -> dict[str, Any]:
    """Versioned replacement: keep the previous lock (and, when the manifest
    bytes actually change, the previous manifest files) before overwriting."""
    prev_version = int(previous.get("lock_version", 1))
    lock_copy = out / f"manifest_lock_v{prev_version}.json"
    if not lock_copy.exists():
        shutil.copy2(out / "manifest_lock.json", lock_copy)
    keep_dir = out / f"v{prev_version}"
    n_preserved = 0
    if preserve_files:
        keep_dir.mkdir(parents=True, exist_ok=True)
        for name, entry in sorted(previous.get("manifests", {}).items()):
            src = _resolve_recorded_path(entry, cfg)
            dst = keep_dir / f"manifest_{name}.csv.gz"
            if not dst.exists() and src.exists():
                shutil.copy2(src, dst)
            if dst.exists():
                n_preserved += 1
    return {"previous_lock_version": prev_version,
            "previous_lock_preserved_at": str(lock_copy),
            "previous_manifests_preserved_at": str(keep_dir) if preserve_files else None,
            "n_manifests_preserved": n_preserved}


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
# GW2.5 A7 — population reconciliation & missingness denominators
# ---------------------------------------------------------------------------
def reconcile_populations(cfg: Config, examples: pd.DataFrame, obs: pd.DataFrame,
                          manifests: dict[str, pd.DataFrame],
                          parts: dict[str, Any]) -> dict[str, Any]:
    """Partition ALL eligible examples into train/val/test/excluded/embargoed.

    Scope-eligibility predicates are recomputed independently from the
    observation table and the frozen partitions — never from the manifest
    being reconciled — and every example must land in exactly one category,
    with the categories summing back to the total (both asserted).
    """
    sc = cfg.splits
    train_cutoff = period_index(sc.train_max_year, SEASONS[-1])
    val_cutoff = period_index(sc.val_max_year, SEASONS[-1])
    strict = set(sc.strict_test_embargo_protocols)

    n_total = int(len(examples))
    ty = examples["target_year"].to_numpy()
    tp = examples["target_period"].to_numpy()
    orig = examples["origin_period"].to_numpy()
    well_ids_str = examples["canonical_well_id"].astype(str)
    group_ids_str = examples["leakage_group"].astype(str)
    eligible_cache: dict[int, set[str]] = {}

    protocols_out: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for protocol, m in manifests.items():
        fold = next((f for f in sc.folds if f"fold_{f['name']}" == protocol), None)
        if fold is not None:
            f_cutoff = period_index(int(fold["train_max_year"]), SEASONS[-1])
            val_origin_min = f_cutoff + 1
            val_years = (int(fold["val_min_year"]), int(fold["val_max_year"]))
            test_years: tuple[int, int] | None = None
            test_origin_min: int | None = None
            reason_all = "excluded_well_not_eligible"
        else:
            f_cutoff = train_cutoff
            val_origin_min = train_cutoff + 1
            val_years = (sc.val_min_year, sc.val_max_year)
            test_years = (sc.test_min_year, sc.test_max_year)
            test_origin_min = (val_cutoff + 1) if protocol in strict else (train_cutoff + 1)
            reason_all = ("excluded_well_not_eligible" if protocol == "temporal"
                          else "excluded_partition")

        part = m.set_index("example_id")["split"]
        split_of = examples["example_id"].map(part).fillna("").to_numpy(dtype=object)

        # --- independent scope-eligibility predicates ---------------------
        if protocol == "temporal" or fold is not None:
            if f_cutoff not in eligible_cache:
                eligible_cache[f_cutoff] = set(
                    obs.loc[obs["period_index"] <= f_cutoff, "canonical_well_id"]
                    .astype(str).unique())
            ok_train = ok_val = ok_test = well_ids_str.isin(
                eligible_cache[f_cutoff]).to_numpy()
        else:
            if protocol == "spatial_block":
                block_of = parts["well_block"]
                block_part = parts["block_partition"]
                scope = well_ids_str.map(
                    lambda w: block_part.get(block_of.get(w, ""), "")).to_numpy()
            else:
                group_part = parts["group_partition"]
                scope = group_ids_str.map(lambda g: group_part.get(g, "")).to_numpy()
            ok_train = scope == "train"
            ok_val = scope == "val"
            ok_test = scope == "test"

        # --- window membership (target-side windows are disjoint) ---------
        in_train_window = tp <= f_cutoff
        in_val_window = (ty >= val_years[0]) & (ty <= val_years[1]) & ~in_train_window
        in_test_window = (np.zeros(n_total, dtype=bool) if test_years is None
                          else ((ty >= test_years[0]) & (ty <= test_years[1])
                                & ~in_train_window & ~in_val_window))
        outside = ~in_train_window & ~in_val_window & ~in_test_window

        cat = np.full(n_total, "excluded_outside_windows", dtype=object)

        def _assign(window: np.ndarray, ok: np.ndarray, cat_name: str,
                    man_name: str, embargo: str, origin_min: int | None) -> None:
            sel = window
            cat[sel & (split_of == man_name)] = cat_name
            would = sel & ok & (split_of != man_name)
            if origin_min is not None:
                cat[would & (orig < origin_min)] = embargo
                cat[would & (orig >= origin_min)] = "excluded_other"
            else:
                cat[would] = "excluded_other"
            cat[sel & ~ok] = reason_all

        _assign(in_train_window, ok_train, "train", "train",
                "embargoed_train_window", None)
        _assign(in_val_window, ok_val, "validation", "val",
                "embargoed_t1_val_window", val_origin_min)
        if test_years is not None:
            _assign(in_test_window, ok_test, "test", "test",
                    "embargoed_t2_test_window", test_origin_min)
        cat[outside] = "excluded_outside_windows"

        counts = pd.Series(cat).value_counts().to_dict()
        counts = {str(k): int(v) for k, v in counts.items()}
        # structural check: categories must reconcile to the total
        if sum(counts.values()) != n_total:
            raise SplitError(f"{protocol}: reconciliation sum {sum(counts.values())} "
                             f"!= {n_total}")
        n_other = counts.get("excluded_other", 0)
        if n_other:
            raise SplitError(f"{protocol}: {n_other} examples are eligible but in no "
                             "manifest split — selection/reconciliation disagree")

        by_horizon: dict[str, dict[str, int]] = {}
        for h in sorted(examples["horizon"].unique()):
            sub = pd.Series(cat[examples["horizon"].to_numpy() == h])
            by_horizon[f"h{int(h)}"] = {str(k): int(v)
                                        for k, v in sub.value_counts().items()}
            for k, v in sub.value_counts().items():
                rows.append({"protocol": protocol, "horizon": int(h),
                             "category": str(k), "n_examples": int(v)})

        in_manifest = int((cat == "train").sum() + (cat == "validation").sum()
                          + (cat == "test").sum())
        protocols_out[protocol] = {
            "n_examples_total": n_total,
            "counts": counts,
            "counts_by_horizon": by_horizon,
            "n_in_manifest": in_manifest,
            "n_excluded_or_embargoed": n_total - in_manifest,
            "reconciles_to_total": True,
        }

    return {
        "n_examples_total": n_total,
        "rows": rows,
        "categories": {
            "train": "example is a training example of this protocol",
            "validation": "example is a validation example of this protocol",
            "test": "example is a test example of this protocol (never evaluated in GW2/GW2.5)",
            "embargoed_t1_val_window": "validation-window target whose forecast origin is "
                                       "too early (training labels would reach it) — T1",
            "embargoed_t2_test_window": "test-window target whose forecast origin is too "
                                        "early for this protocol's embargo — T2",
            "excluded_well_not_eligible": "temporal/fold scope: the well has no observation "
                                          "at or before the scope's training cutoff",
            "excluded_partition": "spatial scope: the example's leakage group / block is "
                                  "not assigned to the window's partition",
            "excluded_outside_windows": "target year outside every window of this scope "
                                        "(folds only: later development/test years)",
            "excluded_other": "eligible but unassigned — must be zero (asserted)",
        },
        "denominator_note": ("the denominator is the COMPLETE eligible example "
                             "population (every example with an exact-period target), "
                             "not a QC-filtered subset"),
        "protocols": protocols_out,
    }


def seasonal_missingness(cfg: Config, examples: pd.DataFrame,
                         obs: pd.DataFrame) -> dict[str, Any]:
    """Explicit denominators for every 'missingness' number we report.

    Two distinct denominators are documented (GW2.5 A7):

    * **structural seasonal missingness** — denominator = seasonal slots
      inside each well's own observed span (the timeseries index rows);
    * **prediction-availability missingness** — denominator = eligible
      examples with an exact-period target (native baseline coverage).
    """
    grp = obs.groupby("canonical_well_id", observed=True)["period_index"]
    first = grp.min().to_numpy(dtype=np.int64)
    last = grp.max().to_numpy(dtype=np.int64)
    spans = (last - first + 1)
    n_expected = int(spans.sum())
    n_observed = int(len(obs))

    by_season = {}
    for s in range(4):
        kmin = np.maximum(0, (first - s + 3) // 4)
        kmax = np.where(last >= s, (last - s) // 4, -1)
        expected_s = np.maximum(0, kmax - kmin + 1).sum()
        observed_s = int((obs["season_index"].to_numpy() == s).sum())
        by_season[SEASONS[s]] = {
            "n_expected_slots_within_well_spans": int(expected_s),
            "n_observed": observed_s,
            "n_missing": int(expected_s) - observed_s,
            "missing_fraction": (float(expected_s - observed_s) / expected_s
                                 if expected_s else float("nan")),
        }

    by_horizon = {}
    for h in sorted(examples["horizon"].unique()):
        sub = examples[examples["horizon"] == h]
        by_horizon[f"h{int(h)}"] = {
            "denominator_n_eligible_examples_with_exact_target": int(len(sub)),
            "denominator_definition": "examples whose exact-period target exists "
                                      "(no nearest-observation substitution)",
            "note": "native baseline coverage uses this denominator; see "
                    "development_metrics.json -> baselines.<name>.native.coverage",
        }

    return {
        "structural_seasonal_missingness": {
            "denominator": "seasonal slots inside each well's own observed span "
                           "(= rows of the explicit timeseries index)",
            "n_wells": int(len(first)),
            "n_expected_slots": n_expected,
            "n_observed": n_observed,
            "n_missing": n_expected - n_observed,
            "missing_fraction": (float(n_expected - n_observed) / n_expected
                                 if n_expected else float("nan")),
            "by_target_season": by_season,
            "note": "missing seasons are preserved as missing (never back-filled, "
                    "never interpolated); a well's span starts at its first and ends "
                    "at its last observation, so short records have small denominators",
        },
        "prediction_availability_missingness": {
            "denominator": "eligible examples with an exact-period target, per horizon",
            "by_horizon": by_horizon,
        },
    }


# ---------------------------------------------------------------------------
def run_splits(cfg: Config, examples: pd.DataFrame, obs: pd.DataFrame,
               wells: pd.DataFrame) -> dict[str, Any]:
    """Stage: coverage check -> partitions -> manifests -> validation -> summaries."""
    out = cfg.output_dir / "splits"
    out.mkdir(parents=True, exist_ok=True)

    # GW2.5 A4: verify the previously frozen fingerprints BEFORE anything is
    # overwritten, and refuse to replace a locked evaluation population.
    previous_lock, frozen_membership, verification = verify_previous_manifest_lock(cfg, out)

    coverage = coverage_check(cfg, examples, obs)
    write_json(out / "coverage_check.json", coverage)
    log(f"coverage: {coverage['decision'][:80]}")

    missingness = seasonal_missingness(cfg, examples, obs)
    write_json(out / "missingness_denominators.json", missingness)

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

    # GW2.5 A2: statistical QC rules fitted separately for every protocol and
    # fold, on THAT scope's training observations only (spatial scopes never
    # read their held-out wells; folds never read past their own cutoff).
    from gw2.qc import fit_protocol_statistical_qc
    qc_fits = fit_protocol_statistical_qc(cfg, obs, parts)
    write_json(cfg.output_dir / "audit" / "qc_protocol_rules.json", {
        "policy": "one statistical QC fit per protocol/fold scope; no shared "
                  "thresholds across scopes; held-out wells never contribute",
        "n_scopes": len(qc_fits),
        "scopes": {name: fit["rules"] for name, fit in qc_fits.items()},
        "perturbation_guarantee": "changing observations outside a scope's training "
                                  "mask cannot change that scope's fitted thresholds "
                                  "(tests/test_hardening.py)",
    })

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

    # GW2.5 A7: every eligible example is accounted for, per protocol
    reconciliation = reconcile_populations(cfg, examples, obs, manifests, parts)
    recon_rows = pd.DataFrame(reconciliation.pop("rows"))
    write_json(out / "population_reconciliation.json", reconciliation)
    recon_rows.to_csv(out / "population_reconciliation.csv", index=False)
    log(f"reconciliation: {reconciliation['n_examples_total']} eligible examples "
        f"x {len(manifests)} protocols, all categories reconcile")

    # --- freeze manifests with fingerprints (GW2.5 A4) ------------------
    # 1. the previously frozen files were already hash-verified at stage start;
    # 2. membership fingerprints (immutable columns only) must match the frozen
    #    evaluation population — QC annotation changes alone are allowed but
    #    must be recorded as a documented, versioned replacement;
    # 3. an intentional membership change requires cfg.splits.allow_membership_
    #    change and still preserves the previous lock + manifests.
    new_membership = {name: membership_fingerprint(m)
                      for name, m in manifests.items()}
    mismatches = {name: {"frozen": frozen_membership[name],
                         "current": new_membership.get(name)}
                  for name in frozen_membership
                  if new_membership.get(name) != frozen_membership[name]}
    missing_after = sorted(set(frozen_membership) - set(new_membership))
    membership_unchanged = not mismatches and not missing_after

    # GW2.5 A4: durable comparison against the preserved ORIGINAL GW2 evidence
    # (outputs/splits/v1 + manifest_lock_v1.json), independent of which lock
    # version happens to be on disk.
    preserved_original = verify_preserved_original(cfg, out, new_membership)
    if (preserved_original.get("present")
            and not preserved_original.get(
                "evaluation_population_unchanged_since_original_gw2")
            and not cfg.splits.allow_membership_change):
        raise SplitError(
            "Membership differs from the preserved ORIGINAL GW2 manifests "
            f"({preserved_original['original_manifests_dir']}): "
            + "; ".join(f"{k}: original={v['original_gw2'][:16]}... "
                        f"current={(v['current'] or 'MISSING')[:16]}..."
                        for k, v in preserved_original[
                            "membership_mismatches_vs_original_gw2"].items())
            + "\nSet splits.allow_membership_change=true ONLY for an intentional, "
              "documented population revision.")
    if not membership_unchanged and not cfg.splits.allow_membership_change:
        raise SplitError(
            "Refusing to replace a locked evaluation population. Membership "
            "fingerprints differ from the frozen manifests:\n  - "
            + "\n  - ".join(f"{k}: frozen={v['frozen'][:16]}... "
                            f"current={(v['current'] or 'MISSING')[:16]}..."
                            for k, v in mismatches.items())
            + ("\n  - missing manifests: " + ", ".join(missing_after) if missing_after else "")
            + "\nSet splits.allow_membership_change=true ONLY for an intentional, "
              "documented population revision (the previous lock and manifest "
              "files are preserved as a versioned replacement).")

    # write to temporary files first so the frozen files can be preserved
    # before they are ever replaced
    tmp_paths: dict[str, Path] = {}
    for name, m in manifests.items():
        tmp = out / f"manifest_{name}.csv.gz.new"
        write_csv_gz(m, tmp)
        tmp_paths[name] = tmp

    old_lock_entries = (previous_lock or {}).get("manifests", {})
    changed = [name for name, tmp in tmp_paths.items()
               if name not in old_lock_entries
               or sha256_file(tmp) != old_lock_entries[name].get("sha256")]

    preserved_info: dict[str, Any] | None = None
    if previous_lock is not None:
        preserved_info = preserve_previous_lock(cfg, out, previous_lock,
                                                preserve_files=bool(changed))

    lock: dict[str, Any] = {
        "lock_version": 2,
        "membership_definition": "SHA-256 over the normalised immutable membership "
                                 f"columns {MANIFEST_COLUMNS} sorted by example_id; "
                                 "QC annotations (has_history, qc_clean_example) are "
                                 "excluded — they are mutable labels, not population",
        "config_fingerprint_inputs": {
            "seed": cfg.splits.seed, "horizons": list(cfg.splits.horizons),
            "train_max_year": cfg.splits.train_max_year,
            "val_window": [cfg.splits.val_min_year, cfg.splits.val_max_year],
            "test_window": [cfg.splits.test_min_year, cfg.splits.test_max_year],
            "strict_test_embargo_protocols": sorted(strict),
            "folds": list(cfg.splits.folds),
        },
        "manifests": {},
    }
    for name, m in manifests.items():
        tmp = tmp_paths[name]
        path = out / f"manifest_{name}.csv.gz"
        new_sha = sha256_file(tmp)
        tmp.replace(path)                       # atomic-ish replacement
        old_sha = old_lock_entries.get(name, {}).get("sha256")
        try:
            shown = str(path.relative_to(cfg.root))
        except ValueError:          # output dir lives outside the repo (tests)
            shown = str(path)
        lock["manifests"][name] = {
            "path": shown,
            "sha256": new_sha,
            "membership_sha256": new_membership[name],
            "rows": int(len(m)),
            "annotation_columns": ANNOTATION_COLUMNS,
            "frozen_before_model_development": True,
            "previous_sha256": old_sha,
        }

    if previous_lock is not None:
        lock["previous_lock"] = {
            "version": int(previous_lock.get("lock_version", 1)),
            "preserved_at": preserved_info["previous_lock_preserved_at"],
            "manifests_preserved_at": preserved_info["previous_manifests_preserved_at"],
            "n_manifests_preserved": preserved_info["n_manifests_preserved"],
            "sha256_by_manifest": {k: v.get("sha256")
                                   for k, v in previous_lock.get("manifests", {}).items()},
        }
        lock["revision"] = {
            "membership_unchanged": membership_unchanged,
            "annotation_columns_changed": sorted(changed),
            "reason": ("GW2.5 A2 QC scope separation: qc_clean_example is now built "
                       "only from protocol-independent physical + origin-safe "
                       "per-well flags (no shared statistical thresholds fitted on "
                       "held-out wells). The example membership is unchanged."
                       if changed else "byte-identical regeneration"),
            "evaluation_population_replaced": not membership_unchanged,
        }
    lock["verification"] = {
        **verification,
        "current_membership_sha256": new_membership,
        "frozen_membership_sha256": frozen_membership,
        "membership_unchanged": membership_unchanged,
        "membership_mismatches": mismatches,
        "file_sha256_changed": sorted(changed),
        "preserved_original": preserved_original,
        "ok": bool(membership_unchanged
                   and not verification.get("frozen_file_mismatches")
                   and preserved_original.get(
                       "evaluation_population_unchanged_since_original_gw2",
                       True)),
    }
    write_json(out / "manifest_lock.json", lock)
    write_json(out / "manifest_verification.json", lock["verification"])

    summary, breakdown = summarize_manifests(manifests)
    summary.to_csv(out / "split_summary.csv", index=False)
    breakdown.to_csv(out / "split_breakdown.csv", index=False)

    log(f"splits: {len(manifests)} manifests frozen; validation ok={validation['ok']}; "
        f"membership_unchanged={membership_unchanged}; "
        f"files_with_annotation_changes={len(changed)}")
    return {"coverage": coverage, "validation": validation,
            "summary": summary.to_dict("records"), "lock": lock,
            "manifests": manifests, "partitions": parts,
            "qc_fits": qc_fits, "reconciliation": reconciliation,
            "missingness": missingness}
