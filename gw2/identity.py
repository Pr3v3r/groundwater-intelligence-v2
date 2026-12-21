"""GW2 Task 3 — well identity resolution.

Station codes in this dataset are demonstrably *not* unique (scientific
notation in the source file has collapsed many distinct codes, and the same
code string appears across states).  This module therefore never merges wells
solely because their station codes match, and never assumes coordinates alone
identify a well.

Resolution rules (deterministic, applied in order)
--------------------------------------------------
R1  Exact duplicate rows (all columns identical) are deduplicated: the row
    with the lowest ``source_row`` is kept; later copies are recorded as
    ``deduplicated_exact_duplicate``.
R2  A *canonical well* is the set of rows agreeing on the full identity key
    ``station code | station name | district | tehsil | lat(4dp) | lon(4dp)``.
    Rows differing in *any* identity component stay distinguishable — they are
    never merged just because a station code matches.
R3  Seasonal cells repeated inside one canonical well with *identical* values
    are deduplicated later in the transform stage (first row wins).  Cells
    repeated with *differing* values are an unresolved conflict: every raw
    record holding a value at a conflicting well-period is quarantined
    (``quarantined_conflicting_measurement``) and excluded from the primary
    forecasting dataset; both values are preserved in the audit.
R4  Metadata disagreements inside one canonical well (well depth, aquifer,
    well type) are recorded as ``metadata_conflict`` flags on the well.  They
    do not block identity resolution and do not quarantine observations.
R5  Leakage-prevention groups are union-find over canonical wells with edges
    for (a) a shared station code and (b) colocated coordinates (within
    ``identity.colocation_tol_deg`` in both latitude and longitude).
    Colocated wells with distinguishable metadata remain separate canonical
    wells but share a leakage group.

Canonical well identifiers are deterministic hashes of source metadata — they
are **not** verified physical wells (no external registry was consulted and
scientific-notation precision loss in the source codes cannot be undone).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config
from gw2.schema import SEASON_COL_RE  # noqa: F401
from gw2.utils import log, stable_hash, write_csv_gz, write_json


class IdentityError(RuntimeError):
    pass


@dataclass
class IdentityResult:
    wells: pd.DataFrame              # one row per canonical well
    mapping: pd.DataFrame            # source_row -> canonical well + decision
    observations_rows: pd.DataFrame  # kept raw rows (post dedup/quarantine)
    quarantined: pd.DataFrame        # quarantined raw rows with reasons
    audit: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _isna(v: Any) -> bool:
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _norm_text(v: Any) -> str:
    """Normalise free text for identity comparison without inventing content."""
    if _isna(v):
        return ""
    return " ".join(str(v).strip().lower().split())


def _norm_code(v: Any) -> str:
    if _isna(v):
        return ""
    return str(v).strip().upper()


def _coord_token(v: Any, decimals: int) -> str:
    if _isna(v) or str(v).strip() == "":
        return "NA"
    try:
        return f"{round(float(v), decimals):.{decimals}f}"
    except (TypeError, ValueError):
        return "NA"


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _season_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if SEASON_COL_RE.match(c)]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def resolve_identity(raw: pd.DataFrame, cfg: Config) -> IdentityResult:
    season_cols = _season_columns(raw)
    if not season_cols:
        raise IdentityError("No seasonal measurement columns found; run schema validation first.")

    n_raw = len(raw)
    dec = cfg.identity.coord_decimals
    tol = cfg.identity.colocation_tol_deg

    # --- R1: exact duplicate rows --------------------------------------
    id_cols = [c for c in raw.columns if c not in ("source_row", "source_line")]
    is_dup = raw.duplicated(subset=id_cols, keep="first")
    dedup_source_rows = sorted(int(r) for r in raw.loc[is_dup, "source_row"].tolist())
    df = raw.loc[~is_dup].copy()

    # --- R2: identity key -> canonical well -----------------------------
    key_df = pd.DataFrame({
        "_code": df["Station Code"].map(_norm_code),
        "_name": df["Station Name"].map(_norm_text),
        "_district": df["District"].map(_norm_text),
        "_tehsil": df["Tehsil"].map(_norm_text),
        "_lat": df["Latitude"].map(lambda v: _coord_token(v, dec)),
        "_lon": df["Longitude"].map(lambda v: _coord_token(v, dec)),
    }, index=df.index)
    key_str = key_df.agg("|".join, axis=1)
    key_to_well = {k: f"W{stable_hash(k, 10)}" for k in sorted(key_str.unique())}
    df["_key"] = key_str
    df["_well"] = key_str.map(key_to_well)
    df["_code"] = key_df["_code"]

    # --- R3: detect repeated / conflicting seasonal cells ---------------
    values = df[season_cols].to_numpy(dtype=np.float32, copy=True)
    well_arr = df["_well"].to_numpy()
    src_arr = df["source_row"].to_numpy(dtype=np.int64)

    r_idx, c_idx = np.nonzero(~np.isnan(values))
    long_well = well_arr[r_idx]
    long_period = c_idx.astype(np.int32)
    long_src = src_arr[r_idx]
    long_val = values[r_idx, c_idx]

    order = np.lexsort((long_src, long_period, long_well))  # well, period, source_row
    long_well, long_period, long_src, long_val = (
        long_well[order], long_period[order], long_src[order], long_val[order])

    n_cells = len(long_well)
    # ``continues[i]`` is True when position i repeats the (well, period) of
    # position i-1 — it is ALREADY aligned to the full array, so the duplicate
    # positions are exactly flatnonzero(continues) (no extra +1).
    continues = np.concatenate(([False],
                                (long_well[1:] == long_well[:-1]) & (long_period[1:] == long_period[:-1])))
    starts = np.flatnonzero(~continues)
    group_first = np.repeat(starts, np.diff(np.append(starts, n_cells)))  # first pos of each (well,period)
    dup_pos = np.flatnonzero(continues)                                  # 2nd+ occurrence of a (well,period)
    conflict_pos = dup_pos[long_val[dup_pos] != long_val[group_first[dup_pos]]] if dup_pos.size else dup_pos
    identical_dup_pos = dup_pos[~np.isin(dup_pos, conflict_pos)] if dup_pos.size else dup_pos

    n_identical_dup_cells = int(identical_dup_pos.size)
    n_conflict_cells = int(conflict_pos.size)

    conflict_pairs = {(str(long_well[i]), int(long_period[i])) for i in conflict_pos}
    conflict_source_rows = set()
    if conflict_pairs:
        for i in range(n_cells):
            if (str(long_well[i]), int(long_period[i])) in conflict_pairs:
                conflict_source_rows.add(int(long_src[i]))
    conflict_periods_by_well: dict[str, list[int]] = {}
    for w, p in conflict_pairs:
        conflict_periods_by_well.setdefault(w, []).append(p)
    conflict_periods_by_well = {w: sorted(ps) for w, ps in conflict_periods_by_well.items()}

    # --- quarantine -----------------------------------------------------
    quarantine_mask = df["source_row"].isin(conflict_source_rows)
    quarantined = df.loc[quarantine_mask].copy()
    kept = df.loc[~quarantine_mask].copy()

    # --- well registry --------------------------------------------------
    def _first(s: pd.Series) -> Any:
        return s.iloc[0]

    wells = kept.groupby("_well", sort=True).agg(
        n_source_rows=("source_row", "size"),
        station_code=("Station Code", _first),
        station_name=("Station Name", _first),
        station_type=("Station Type", _first),
        agency=("Agency Name", _first),
        state=("State", _first),
        district=("District", _first),
        tehsil=("Tehsil", _first),
        block=("Block", _first),
        village=("Village", _first),
        latitude=("Latitude", _first),
        longitude=("Longitude", _first),
        well_type=("Type of Well", _first),
        aquifer_type=("Aquifer Type", _first),
        well_depth_m=("Well Depth", _first),
        data_acquisition=("Data Acquisition", _first),
        first_source_row=("source_row", "min"),
        last_source_row=("source_row", "max"),
    ).reset_index().rename(columns={"_well": "canonical_well_id"})

    # R4: metadata conflict flags (never quarantined for metadata alone)
    meta_conflict: dict[str, list[str]] = {}
    for col, label in (("Well Depth", "well_depth"), ("Aquifer Type", "aquifer_type"),
                       ("Type of Well", "well_type")):
        nun = kept.groupby("_well")[col].nunique(dropna=False)
        for w in nun[nun > 1].index:
            meta_conflict.setdefault(str(w), []).append(label)
    wells["metadata_conflict"] = wells["canonical_well_id"].map(
        lambda w: ";".join(meta_conflict.get(str(w), []))).fillna("")

    wells["latitude_num"] = pd.to_numeric(wells["latitude"], errors="coerce")
    wells["longitude_num"] = pd.to_numeric(wells["longitude"], errors="coerce")
    wells["well_depth_num"] = pd.to_numeric(
        wells["well_depth_m"].map(lambda v: None if _isna(v) or str(v).strip() in ("", "-") else v),
        errors="coerce")

    # --- R5: leakage-prevention groups ---------------------------------
    wells = wells.sort_values("canonical_well_id").reset_index(drop=True)
    n_wells = len(wells)
    uf = _UnionFind(n_wells)

    if cfg.identity.group_by_shared_code:
        by_code: dict[str, int] = {}
        for i, c in enumerate(wells["station_code"].map(_norm_code).tolist()):
            if not c:
                continue
            if c in by_code:
                uf.union(i, by_code[c])
            else:
                by_code[c] = i

    lat_v = wells["latitude_num"].to_numpy(dtype=np.float64)
    lon_v = wells["longitude_num"].to_numpy(dtype=np.float64)
    buckets: dict[tuple[int, int], list[int]] = {}
    n_colocation_pairs = 0
    for i in range(n_wells):
        if np.isnan(lat_v[i]) or np.isnan(lon_v[i]):
            continue
        cell = (int(np.floor(lat_v[i] / tol)), int(np.floor(lon_v[i] / tol)))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((cell[0] + dx, cell[1] + dy), ()):
                    if abs(lat_v[i] - lat_v[j]) <= tol and abs(lon_v[i] - lon_v[j]) <= tol:
                        uf.union(i, j)
                        n_colocation_pairs += 1
        buckets.setdefault(cell, []).append(i)

    roots = [uf.find(i) for i in range(n_wells)]
    members: dict[int, list[str]] = {}
    for i, r in enumerate(roots):
        members.setdefault(r, []).append(wells.at[i, "canonical_well_id"])
    group_of: dict[str, str] = {}
    for mem in members.values():
        gid = "LG" + stable_hash("|".join(sorted(mem)), 10)
        for m in mem:
            group_of[m] = gid
    wells["leakage_group"] = wells["canonical_well_id"].map(group_of)

    # --- decision mapping (every raw record accounted for) --------------
    mapping = pd.DataFrame({
        "source_row": df["source_row"].to_numpy(),
        "source_line": df["source_line"].to_numpy(),
        "station_code_raw": df["Station Code"].to_numpy(),
        "canonical_well_id": df["_well"].to_numpy(),
        "identity_key": df["_key"].to_numpy(),
        "leakage_group": df["_well"].map(group_of).to_numpy(),
        "decision": np.where(quarantine_mask.to_numpy(),
                             "quarantined_conflicting_measurement", "kept"),
        "reason": np.where(quarantine_mask.to_numpy(),
                           "same canonical well + same seasonal period with differing values",
                           "unique identity key"),
    })
    if dedup_source_rows:
        dup_raw = raw.loc[raw["source_row"].isin(dedup_source_rows)].copy()
        dup_keys = dup_raw["Station Code"].map(_norm_code) + "|" + dup_raw["Station Name"].map(_norm_text) \
            + "|" + dup_raw["District"].map(_norm_text) + "|" + dup_raw["Tehsil"].map(_norm_text) + "|" \
            + dup_raw["Latitude"].map(lambda v: _coord_token(v, dec)) + "|" \
            + dup_raw["Longitude"].map(lambda v: _coord_token(v, dec))
        dup_rows = pd.DataFrame({
            "source_row": dup_raw["source_row"].to_numpy(),
            "source_line": dup_raw["source_line"].to_numpy(),
            "station_code_raw": dup_raw["Station Code"].to_numpy(),
            "canonical_well_id": dup_keys.map(key_to_well).to_numpy(),
            "identity_key": dup_keys.to_numpy(),
            "leakage_group": dup_keys.map(key_to_well).map(group_of).fillna("").to_numpy(),
            "decision": "deduplicated_exact_duplicate",
            "reason": "all columns identical to an earlier row",
        })
        mapping = pd.concat([mapping, dup_rows], ignore_index=True)
    mapping = mapping.sort_values("source_row").reset_index(drop=True)

    # --- observation / quarantine tables --------------------------------
    obs_rows = kept.copy()
    obs_rows["canonical_well_id"] = obs_rows["_well"]
    obs_rows["leakage_group"] = obs_rows["_well"].map(group_of)
    quar_out = quarantined.copy()
    quar_out["canonical_well_id"] = quar_out["_well"]
    quar_out["leakage_group"] = quar_out["_well"].map(group_of)
    quar_out["quarantine_reason"] = "conflicting_duplicate_measurement"
    quar_out["quarantine_detail"] = quar_out["_well"].map(
        lambda w: "conflicting periods: " + ",".join(
            str(p) for p in conflict_periods_by_well.get(str(w), [])))

    # --- audits ---------------------------------------------------------
    norm_code_col = wells["station_code"].map(_norm_code)
    code_wells = wells.groupby(norm_code_col)["canonical_well_id"].nunique()
    code_states = wells.groupby(norm_code_col)["state"].nunique()
    coord_groups = pd.DataFrame({
        "lat4": wells["latitude_num"].round(4),
        "lon4": wells["longitude_num"].round(4),
        "well": wells["canonical_well_id"],
        "code": norm_code_col,
    }).groupby(["lat4", "lon4"], observed=True).agg(
        wells=("well", "nunique"), codes=("code", "nunique"))
    group_sizes = wells.groupby("leakage_group").size()
    multi_well_groups = group_sizes[group_sizes > 1]

    audit: dict[str, Any] = {
        "rules": {
            "R1": "exact duplicate rows deduplicated (all columns identical, lowest source_row kept)",
            "R2": "canonical well = identical identity key "
                  "(code|name|district|tehsil|lat(4dp)|lon(4dp)); station codes never merge alone",
            "R3": "repeated seasonal cells: identical values deduplicated at transform; "
                  "differing values quarantine every raw record holding that well-period",
            "R4": "metadata disagreements inside a well are flagged, never quarantined alone",
            "R5": "leakage groups = union-find over shared station code "
                  f"or coordinates within ±{tol}° in both axes",
        },
        "counts": {
            "raw_well_records": int(n_raw),
            "deduplicated_records": len(dedup_source_rows),
            "quarantined_records": int(len(conflict_source_rows)),
            "records_used_for_observations": int(len(kept)),
            "canonical_well_identifiers": int(n_wells),
            "leakage_prevention_groups": int(wells["leakage_group"].nunique()),
            "duplicate_seasonal_cells_identical": n_identical_dup_cells,
            "conflicting_seasonal_cells": n_conflict_cells,
            "conflicting_well_periods": len(conflict_pairs),
        },
        "deduplicated_source_rows": dedup_source_rows,
        "quarantined_source_rows": [
            {"source_row": int(r),
             "station_code": str(raw.loc[raw["source_row"] == r, "Station Code"].iloc[0]),
             "station_name": str(raw.loc[raw["source_row"] == r, "Station Name"].iloc[0]),
             "reason": "conflicting_duplicate_measurement",
             "conflicting_periods": conflict_periods_by_well.get(
                 str(df.loc[df["source_row"] == r, "_well"].iloc[0]), [])}
            for r in sorted(conflict_source_rows)
        ],
        "station_code_collisions": {
            "n_unique_codes": int(norm_code_col.nunique()),
            "n_codes_mapping_to_multiple_canonical_wells": int((code_wells > 1).sum()),
            "max_canonical_wells_per_code": int(code_wells.max()),
            "n_codes_spanning_multiple_states": int((code_states > 1).sum()),
            "interpretation": "codes collide (scientific-notation precision loss); "
                              "codes are therefore never sufficient to merge wells",
        },
        "coordinate_collisions": {
            "n_unique_coordinates_4dp": int(len(coord_groups)),
            "n_coordinates_holding_multiple_canonical_wells": int((coord_groups["wells"] > 1).sum()),
            "n_coordinates_holding_multiple_station_codes": int((coord_groups["codes"] > 1).sum()),
            "n_colocation_pairs_within_tolerance": int(n_colocation_pairs),
        },
        "metadata_conflicts": {
            "n_wells_with_metadata_conflict": int(len(meta_conflict)),
            "by_field": {
                "well_depth": int(sum(1 for v in meta_conflict.values() if "well_depth" in v)),
                "aquifer_type": int(sum(1 for v in meta_conflict.values() if "aquifer_type" in v)),
                "well_type": int(sum(1 for v in meta_conflict.values() if "well_type" in v)),
            },
            "handling": "flagged on the well record; observations retained (R4)",
        },
        "leakage_groups": {
            "n_groups": int(len(group_sizes)),
            "n_groups_with_multiple_wells": int(len(multi_well_groups)),
            "size_min": int(group_sizes.min()),
            "size_max": int(group_sizes.max()),
            "size_mean": round(float(group_sizes.mean()), 4),
            "size_quantiles": {str(q): float(group_sizes.quantile(q)) for q in (0.5, 0.9, 0.99)},
            "largest_groups": [
                {"leakage_group": str(g), "n_wells": int(n)}
                for g, n in group_sizes.sort_values(ascending=False).head(10).items()
            ],
        },
        "caveat": (
            "Canonical well identifiers are deterministic hashes of source metadata. "
            "They are NOT verified physical wells: no external registry was consulted, "
            "and scientific-notation precision loss in the source station codes cannot be undone."
        ),
    }
    return IdentityResult(wells=wells, mapping=mapping, observations_rows=obs_rows,
                          quarantined=quar_out, audit=audit)


def verify_source_row_accounting(raw: pd.DataFrame, result: IdentityResult) -> dict[str, Any]:
    """GW2.5 A7 — explicit raw-row / canonical-identity reconciliation.

    Proves that every raw source row has exactly one decision, that the
    kept/quarantined/deduplicated partitions are disjoint and exhaustive,
    and that the canonical well registry matches the kept rows exactly.
    """
    mapping = result.mapping
    raw_rows = set(int(r) for r in raw["source_row"].tolist())
    map_rows = mapping["source_row"].astype(int)
    decisions = mapping["decision"].astype(str)

    checks: dict[str, Any] = {}
    errors: list[str] = []

    checks["n_raw_rows"] = int(len(raw))
    checks["n_mapping_rows"] = int(len(mapping))
    checks["every_raw_row_exactly_once"] = bool(
        len(mapping) == len(raw) and map_rows.nunique() == len(raw)
        and set(map_rows) == raw_rows)
    if not checks["every_raw_row_exactly_once"]:
        errors.append("mapping does not cover every raw row exactly once")

    counts = {d: int((decisions == d).sum())
              for d in sorted(decisions.unique())}
    checks["decision_counts"] = counts
    checks["decisions_sum_to_raw_rows"] = bool(sum(counts.values()) == len(raw))
    if not checks["decisions_sum_to_raw_rows"]:
        errors.append("decision counts do not sum to the raw row count")

    kept_rows = set(int(r) for r in mapping.loc[decisions == "kept", "source_row"])
    quar_rows = set(int(r) for r in mapping.loc[
        decisions == "quarantined_conflicting_measurement", "source_row"])
    dup_rows = set(int(r) for r in mapping.loc[
        decisions == "deduplicated_exact_duplicate", "source_row"])
    checks["partitions_disjoint"] = bool(
        not (kept_rows & quar_rows) and not (kept_rows & dup_rows)
        and not (quar_rows & dup_rows))
    if not checks["partitions_disjoint"]:
        errors.append("kept/quarantined/deduplicated partitions overlap")
    checks["partitions_exhaustive"] = bool(
        kept_rows | quar_rows | dup_rows == raw_rows)
    if not checks["partitions_exhaustive"]:
        errors.append("kept/quarantined/deduplicated partitions do not cover all rows")

    obs_rows = set(int(r) for r in result.observations_rows["source_row"].tolist())
    checks["observation_rows_equal_kept_rows"] = bool(obs_rows == kept_rows)
    if not checks["observation_rows_equal_kept_rows"]:
        errors.append("observation source rows differ from the kept partition")

    kept_wells = set(mapping.loc[decisions == "kept", "canonical_well_id"].astype(str))
    registry_wells = set(result.wells["canonical_well_id"].astype(str))
    checks["registry_matches_kept_wells"] = bool(registry_wells == kept_wells)
    if not checks["registry_matches_kept_wells"]:
        errors.append("canonical well registry does not match kept rows")
    checks["n_canonical_wells"] = int(len(registry_wells))
    checks["n_leakage_groups"] = int(result.wells["leakage_group"].nunique())
    checks["every_well_has_leakage_group"] = bool(
        result.wells["leakage_group"].astype(str).str.len().gt(0).all())

    quar_wells = set(result.quarantined["canonical_well_id"].astype(str))
    checks["n_wells_fully_quarantined"] = int(len(quar_wells - registry_wells))
    checks["n_wells_partially_quarantined"] = int(len(quar_wells & registry_wells))

    # seasonal cell accounting on the kept rows (pre-dedup)
    season_cols = [c for c in result.observations_rows.columns
                   if len(c) == 6 and c[:3] in ("Jan", "May", "Aug", "Nov")]
    values = result.observations_rows[season_cols].to_numpy(dtype=np.float32)
    checks["n_non_missing_cells_in_kept_rows"] = int(np.count_nonzero(~np.isnan(values)))

    out = {
        "ok": not errors,
        "errors": errors,
        "checks": checks,
        "accounting_identity": (
            f"{len(raw)} raw rows = {counts.get('kept', 0)} kept + "
            f"{counts.get('deduplicated_exact_duplicate', 0)} exact duplicates + "
            f"{counts.get('quarantined_conflicting_measurement', 0)} quarantined"),
        "note": ("identity-level accounting; the transform stage adds "
                 "observation-level cell accounting in transform_summary.json"),
    }
    return out


def run_identity(cfg: Config, raw: pd.DataFrame | None = None) -> IdentityResult:
    """Stage: identity resolution. Writes identity artifacts and returns them."""
    if raw is None:
        from gw2.ingest import load_raw_research
        raw, _ = load_raw_research(cfg)
    result = resolve_identity(raw, cfg)

    out = cfg.output_dir / "identity"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "identity_audit.json", result.audit)
    accounting = verify_source_row_accounting(raw, result)
    write_json(out / "source_row_accounting.json", accounting)
    if not accounting["ok"]:
        raise IdentityError("source-row accounting failed: "
                            + "; ".join(accounting["errors"]))
    write_csv_gz(result.mapping, out / "identity_mapping.csv.gz")
    reg_cols = ["canonical_well_id", "leakage_group", "n_source_rows", "station_code",
                "station_name", "agency", "state", "district", "tehsil", "latitude_num",
                "longitude_num", "well_type", "aquifer_type", "well_depth_num",
                "metadata_conflict", "first_source_row", "last_source_row"]
    result.wells[reg_cols].to_csv(out / "well_registry.csv", index=False)
    result.quarantined[["source_row", "source_line", "Station Code", "Station Name", "State",
                        "quarantine_reason", "quarantine_detail"]].to_csv(
        out / "quarantined_records.csv", index=False)
    c = result.audit["counts"]
    log(f"identity: {c['raw_well_records']} raw records -> "
        f"{c['canonical_well_identifiers']} canonical wells, "
        f"{c['leakage_prevention_groups']} leakage groups, "
        f"dedup={c['deduplicated_records']} quarantined={c['quarantined_records']}")
    return result
