"""GW2.5 A5 — identity quarantine sensitivity (retrospective, development only).

The primary population is produced by **whole-row** conflict quarantine (R3):
if any seasonal cell of a raw record disagrees with another record of the
same canonical well and period, *every* raw record holding that well-period is
quarantined.  That rule is conservative — it also removes cells of the
quarantined rows that were never in conflict.

This module quantifies, without ever changing the primary population:

1. **Structural accounting of the whole-row quarantine** — how many raw rows,
   seasonal cells, wells and (state, year) combinations the rule removed, and
   how many of those cells were actually conflicting versus collateral
   ("innocent") loss.
2. **Cell-level conflict quarantine as a sensitivity variant** — keep every
   cell *except* the genuinely conflicting (well, period) cells, rebuild the
   observation/target tables from that variant, and report how much *more*
   development data would exist.  No model is retrained, no metric is
   re-evaluated, and the primary population/manifests are untouched.

Limitations are recorded explicitly in the output JSON (GW2.5 A5): the
variant is a structural upper bound on recoverable data, wells that were
fully quarantined re-enter without registry metadata or a leakage group, and
no conclusion about forecast accuracy is drawn from it.
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config, period_index, SEASONS
from gw2.utils import log, write_json


def _season_columns(df: pd.DataFrame) -> list[str]:
    return sorted((c for c in df.columns
                   if len(c) == 6 and c[:3] in ("Jan", "May", "Aug", "Nov")),
                  key=lambda c: (int(c.split("-")[1]),
                                 ["Jan", "May", "Aug", "Nov"].index(c[:3])))


def conflict_pairs_from_result(identity_result: Any) -> set[tuple[str, int]]:
    """Reconstruct the conflicting (well, period) pairs from the quarantine table.

    Every quarantined record carries the full list of conflicting periods of
    its canonical well (``quarantine_detail``), so the union over quarantined
    records is exactly the set of conflicting (well, period) pairs.
    """
    pairs: set[tuple[str, int]] = set()
    q = identity_result.quarantined
    if q.empty:
        return pairs
    for well, detail in zip(q["canonical_well_id"].astype(str).to_numpy(),
                            q["quarantine_detail"].astype(str).to_numpy()):
        if "conflicting periods:" not in detail:
            continue
        payload = detail.split("conflicting periods:", 1)[1]
        for tok in payload.split(","):
            tok = tok.strip()
            if tok:
                pairs.add((well, int(tok)))
    return pairs


# ---------------------------------------------------------------------------
# 1. structural accounting of the whole-row quarantine
# ---------------------------------------------------------------------------
def whole_row_quarantine_accounting(cfg: Config, raw: pd.DataFrame,
                                    identity_result: Any) -> dict[str, Any]:
    """Quantify what whole-row conflict quarantine removed from the source data."""
    season_cols = _season_columns(raw)
    mapping = identity_result.mapping
    kept_rows = mapping.loc[mapping["decision"] == "kept", "source_row"].to_numpy()
    quar_rows = mapping.loc[
        mapping["decision"] == "quarantined_conflicting_measurement", "source_row"].to_numpy()

    raw_idx = raw.set_index("source_row")
    cells = raw_idx[season_cols].to_numpy(dtype=np.float32)
    src = raw_idx.index.to_numpy()
    non_missing = ~np.isnan(cells)
    n_cells_per_row = non_missing.sum(axis=1)
    row_pos = {int(r): i for i, r in enumerate(src)}

    def _cell_count(rows: np.ndarray) -> int:
        return int(sum(int(n_cells_per_row[row_pos[int(r)]]) for r in rows))

    pairs = conflict_pairs_from_result(identity_result)
    well_of_row = mapping.set_index("source_row")["canonical_well_id"].astype(str)

    # cells of quarantined rows that were genuinely conflicting
    quar_frame = raw_idx.loc[quar_rows, season_cols]
    n_conflict_cells_in_quarantined = 0
    for r, row in quar_frame.iterrows():
        well = str(well_of_row.loc[int(r)])
        for j, c in enumerate(season_cols):
            if not np.isnan(row[c]) and (well, j) in pairs:
                n_conflict_cells_in_quarantined += 1

    n_quar_cells = _cell_count(quar_rows)
    n_kept_cells = _cell_count(kept_rows)
    quar_wells = set(identity_result.quarantined["canonical_well_id"].astype(str))
    kept_wells = set(identity_result.wells["canonical_well_id"].astype(str))
    n_wells_fully = len(quar_wells - kept_wells)
    n_wells_partial = len(quar_wells & kept_wells)

    quar = raw_idx.loc[quar_rows]
    by_state = {str(k): int(v) for k, v in quar["State"].value_counts().items()}
    # year spread of the collateral (non-conflicting) cells
    collateral_years: dict[str, int] = {}
    for r, row in quar_frame.iterrows():
        well = str(well_of_row.loc[int(r)])
        for j, c in enumerate(season_cols):
            v = row[c]
            if np.isnan(v) or (well, j) in pairs:
                continue
            year = str(2000 + int(c.split("-")[1]))
            collateral_years[year] = collateral_years.get(year, 0) + 1

    return {
        "rule": "R3 whole-row conflict quarantine: every raw record holding a "
                "conflicting (canonical well, seasonal period) pair is quarantined",
        "n_raw_source_rows": int(len(raw)),
        "n_quarantined_rows": int(len(quar_rows)),
        "n_kept_rows": int(len(kept_rows)),
        "n_seasonal_cells_in_quarantined_rows": n_quar_cells,
        "n_seasonal_cells_in_kept_rows": n_kept_cells,
        "n_genuinely_conflicting_cells_in_quarantined_rows": n_conflict_cells_in_quarantined,
        "n_collateral_cells_removed_by_whole_row_rule": int(
            n_quar_cells - n_conflict_cells_in_quarantined),
        "collateral_share_of_quarantined_cells": (
            float((n_quar_cells - n_conflict_cells_in_quarantined) / n_quar_cells)
            if n_quar_cells else float("nan")),
        "n_wells_touching_quarantine": len(quar_wells),
        "n_wells_fully_quarantined": n_wells_fully,
        "n_wells_partially_quarantined": n_wells_partial,
        "quarantined_rows_by_state": by_state,
        "collateral_cells_by_year": dict(sorted(collateral_years.items())),
        "conflicting_well_periods": len(pairs),
        "note": ("Structural accounting only: whole-row quarantine is retained as "
                 "the primary rule because a conflicting pair means the two source "
                 "records disagree about the well's history, so the record as a "
                 "whole is untrustworthy for that period. The collateral loss is "
                 "quantified here and bounded by the cell-level variant below."),
    }


# ---------------------------------------------------------------------------
# 2. cell-level conflict quarantine (sensitivity variant only)
# ---------------------------------------------------------------------------
def cell_level_variant(cfg: Config, raw: pd.DataFrame, identity_result: Any,
                       primary_targets: pd.DataFrame) -> dict[str, Any]:
    """Rebuild observations/targets with only the conflicting cells removed.

    Structural comparison only — the variant never replaces the primary
    population and no model output is recomputed from it.
    """
    season_cols = _season_columns(raw)
    pairs = conflict_pairs_from_result(identity_result)
    mapping = identity_result.mapping
    usable = mapping.loc[mapping["decision"].isin(
        ["kept", "quarantined_conflicting_measurement"]), ["source_row",
                                                           "canonical_well_id"]]
    frame = raw.set_index("source_row").loc[usable["source_row"]]
    well_of = usable.set_index("source_row")["canonical_well_id"]

    values = frame[season_cols].to_numpy(dtype=np.float32, copy=True)
    # blank out only the genuinely conflicting cells
    for i, r in enumerate(frame.index):
        well = str(well_of.loc[r])
        for j, c in enumerate(season_cols):
            if (well, j) in pairs:
                values[i, j] = np.nan

    r_idx, c_idx = np.nonzero(~np.isnan(values))
    period = c_idx.astype(np.int16)
    depth = values[r_idx, c_idx]
    row_wells = well_of.reindex(frame.index).to_numpy(dtype=object)
    well = row_wells[r_idx]

    # deduplicate identical (well, period) cells exactly like transform does
    if len(well) > 1:
        order = np.lexsort((period, well))
        well, period, depth = well[order], period[order], depth[order]
        same = (well[1:] == well[:-1]) & (period[1:] == period[:-1])
        dup_pos = np.flatnonzero(same) + 1
        if dup_pos.size:
            starts = np.flatnonzero(~np.concatenate(([False], same)))
            first_pos = np.repeat(starts, np.diff(np.append(starts, len(well))))
            equal = depth[dup_pos] == depth[first_pos[dup_pos]]
            if not bool(equal.all()):
                raise RuntimeError("cell-level variant produced conflicting duplicates")
            keep = np.ones(len(well), dtype=bool)
            keep[dup_pos] = False
            well, period, depth = well[keep], period[keep], depth[keep]

    n_variant_obs = int(len(well))
    n_variant_wells = int(len(set(well.tolist())))

    # exact-period targets for horizons 1/2/4 (same rule as transform)
    wcode, uniques = pd.factorize(well, sort=True)
    by_well = {i: np.sort(period[wcode == i]) for i in range(len(uniques))}

    # primary population keys (canonical id, origin period, horizon)
    prim_by_key: set[tuple[str, int, int]] = set()
    pt = primary_targets
    for w, op, h in zip(pt["canonical_well_id"].astype(str).to_numpy(),
                        pt["origin_period"].to_numpy(),
                        pt["horizon"].to_numpy()):
        prim_by_key.add((w, int(op), int(h)))
    primary_counts = {f"h{int(h)}": int(n)
                      for h, n in pt["horizon"].value_counts().sort_index().items()}

    train_cutoff = cfg.train_cutoff_period
    val_cutoff = period_index(cfg.splits.val_max_year, SEASONS[-1])
    target_counts = {f"h{h}": 0 for h in (1, 2, 4)}
    gained = {f"h{h}": 0 for h in (1, 2, 4)}
    gained_windows = {f"h{h}": {"train_window": 0, "val_window": 0, "test_window": 0}
                      for h in (1, 2, 4)}

    for i in range(len(uniques)):
        arr = by_well[i]
        wname = str(uniques[i])
        if arr.size < 2:
            continue
        for h in (1, 2, 4):
            tgt = arr + h
            j = np.searchsorted(arr, tgt)
            j = np.clip(j, 0, arr.size - 1)
            has_target = arr[j] == tgt
            origins = arr[has_target]
            key = f"h{h}"
            target_counts[key] += int(origins.size)
            for p in origins:
                if (wname, int(p), h) in prim_by_key:
                    continue
                gained[key] += 1
                tp = int(p) + h
                if tp <= train_cutoff:
                    gained_windows[key]["train_window"] += 1
                elif tp <= val_cutoff:
                    gained_windows[key]["val_window"] += 1
                else:
                    gained_windows[key]["test_window"] += 1

    return {
        "variant": "cell-level conflict quarantine: only the genuinely conflicting "
                   "(well, period) cells are removed; every other cell of a "
                   "quarantined row is retained",
        "n_variant_observations": n_variant_obs,
        "n_variant_wells": n_variant_wells,
        "n_variant_targets_by_horizon": target_counts,
        "n_primary_targets_by_horizon": primary_counts,
        "n_gained_targets_by_horizon": gained,
        "gained_targets_by_window": gained_windows,
        "primary_population_changed": False,
        "retrained_or_recomputed": False,
    }


def run_sensitivity(cfg: Config, raw: pd.DataFrame, identity_result: Any,
                    obs: pd.DataFrame, primary_targets: pd.DataFrame) -> dict[str, Any]:
    """Stage: quarantine sensitivity (A5).  Structural accounting only."""
    accounting = whole_row_quarantine_accounting(cfg, raw, identity_result)
    variant = cell_level_variant(cfg, raw, identity_result, primary_targets)
    gc.collect()

    report = {
        "stage": "sensitivity",
        "purpose": "GW2.5 A5: quantify the retrospective whole-row quarantine "
                   "effect and investigate cell-level conflict quarantine as a "
                   "sensitivity only",
        "primary_population_unchanged": True,
        "whole_row_quarantine_accounting": accounting,
        "cell_level_variant": variant,
        "limitations": [
            "The cell-level variant is a structural upper bound on recoverable "
            "development data; it is never used to train, tune or evaluate any model.",
            "Wells that were fully quarantined under the whole-row rule re-enter "
            "the variant without registry metadata (state, agency, well depth, "
            "leakage group), so a leakage-safe spatial split over the variant "
            "would need an identity re-resolution that is deliberately not done here.",
            "Conflicting cells are excluded from the variant entirely (not "
            "adjudicated): no source record is trusted over another, so no "
            "measurement is fabricated or averaged.",
            "Only counts and window placement are compared. No metric, manifest "
            "or evaluation population is altered, and no conclusion about "
            "forecast accuracy is drawn from the variant.",
            "Retrospective: the quarantine decision uses the full source file; "
            "the accounting therefore describes the whole dataset, not an "
            "origin-available rule.",
        ],
    }
    out = cfg.output_dir / "audit"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "quarantine_sensitivity.json", report)
    log(f"sensitivity: whole-row quarantine removed {accounting['n_quarantined_rows']} rows "
        f"({accounting['n_collateral_cells_removed_by_whole_row_rule']} collateral cells); "
        f"cell-level variant would add "
        f"{sum(variant['n_gained_targets_by_horizon'].values())} targets")
    return report
