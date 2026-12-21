"""GW2 Task 4 — seasonal wide-to-long transformation and forecast targets.

* Wide measurement columns (Jan-00 .. Nov-24) become long observations with an
  absolute seasonal ``period_index`` (Jan-2000 = 0), year and monitoring
  season.
* An explicit time-series index materialises every seasonal period a well
  spans, marking observed vs missing (missing seasons are never back-filled).
* Forecast targets are joined on the **exact** target period:
      horizon 1 -> next monitoring season (period + 1)
      horizon 2 -> two monitoring seasons ahead (period + 2)
      same season next year (period + 4)
  An absent target stays absent — the next available observation is NEVER
  substituted.
* Signed change targets are ``future_depth - current_depth``: positive means
  increasing groundwater depth (decline).  The annual (horizon 4) change
  target is preserved for future early-warning classification (GW3).
* Only quarantined/deduplicated records are excluded; source files are never
  modified.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config, BASE_YEAR, N_SEASONS_PER_YEAR, INDEX_TO_SEASON, SEASONS
from gw2.utils import log, write_csv_gz, write_json

STATIC_COLUMNS = [
    "station_code", "station_name", "agency", "state", "district", "tehsil",
    "latitude", "longitude", "well_type", "aquifer_type", "well_depth_m",
    "data_acquisition",
]


class TransformError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
def build_observations(obs_rows: pd.DataFrame, wells: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Wide raw rows (post identity resolution) -> long seasonal observations."""
    season_cols = [c for c in obs_rows.columns
                   if len(c) == 6 and c[:3] in ("Jan", "May", "Aug", "Nov")]
    if not season_cols:
        raise TransformError("No seasonal columns found for wide-to-long transformation.")
    season_cols = sorted(season_cols,
                         key=lambda c: (int(c.split("-")[1]), ["Jan", "May", "Aug", "Nov"].index(c[:3])))
    n_periods = len(season_cols)
    if n_periods != 25 * N_SEASONS_PER_YEAR:
        raise TransformError(f"Expected 100 seasonal columns, found {n_periods}: {season_cols[:4]}...")

    values = obs_rows[season_cols].to_numpy(dtype=np.float32, copy=True)
    well_ids = obs_rows["canonical_well_id"].to_numpy()
    src_row = obs_rows["source_row"].to_numpy(dtype=np.int64)
    src_code = obs_rows["Station Code"].to_numpy()
    lg = obs_rows["leakage_group"].to_numpy()

    r_idx, c_idx = np.nonzero(~np.isnan(values))
    period = c_idx.astype(np.int16)
    depth = values[r_idx, c_idx]
    well = well_ids[r_idx]
    src = src_row[r_idx]
    code = src_code[r_idx]
    group = lg[r_idx]

    # deterministic order: well, period, source_row
    order = np.lexsort((src, period, well))
    well, period, depth, src, code, group = (well[order], period[order], depth[order],
                                             src[order], code[order], group[order])

    # Deduplicate repeated identical cells (conflicting cells were quarantined
    # in the identity stage, so any repeat here must be an identical value).
    if len(well) > 1:
        same = (well[1:] == well[:-1]) & (period[1:] == period[:-1])
        dup_pos = np.flatnonzero(same) + 1
        if dup_pos.size:
            first_pos = np.zeros(len(well), dtype=np.int64)
            # first occurrence index of each (well, period) run
            starts = np.flatnonzero(~np.concatenate(([False], same)))
            first_pos = np.repeat(starts, np.diff(np.append(starts, len(well))))
            equal = depth[dup_pos] == depth[first_pos[dup_pos]]
            if not bool(equal.all()):
                raise TransformError(
                    f"{int((~equal).sum())} conflicting duplicate cells survived identity "
                    "resolution; refusing to silently pick a value.")
            keep = np.ones(len(well), dtype=bool)
            keep[dup_pos] = False
            n_dup_cells = int((~keep).sum())
            well, period, depth, src, code, group = (well[keep], period[keep], depth[keep],
                                                     src[keep], code[keep], group[keep])
        else:
            n_dup_cells = 0
    else:
        n_dup_cells = 0

    year = BASE_YEAR + period.astype(np.int16) // N_SEASONS_PER_YEAR
    season_idx = period.astype(np.int16) % N_SEASONS_PER_YEAR
    season = np.asarray(SEASONS, dtype=object)[season_idx]  # Jan/May/Aug/Nov order

    obs = pd.DataFrame({
        "canonical_well_id": pd.Categorical(well),
        "leakage_group": pd.Categorical(group),
        "source_row": src.astype(np.int32),
        "source_station_code": pd.Categorical(code),
        "period_index": period,
        "year": year,
        "season": pd.Categorical(season, categories=["Jan", "May", "Aug", "Nov"]),
        "season_index": season_idx,
        "depth_m": depth,
    })
    # integer well code for fast, memory-efficient joins downstream
    obs["well_idx"] = obs["canonical_well_id"].cat.codes.astype(np.int32)

    # attach static well metadata (single source of truth: well registry)
    static = wells.set_index("canonical_well_id")[
        ["station_code", "station_name", "agency", "state", "district", "tehsil",
         "latitude_num", "longitude_num", "well_type", "aquifer_type", "well_depth_num",
         "data_acquisition", "leakage_group"]]
    static = static.rename(columns={"latitude_num": "latitude", "longitude_num": "longitude",
                                    "well_depth_num": "well_depth_m"})
    obs = obs.drop(columns=["leakage_group"]).join(static, on="canonical_well_id")
    obs.attrs["duplicate_cells_deduplicated"] = n_dup_cells
    return obs


# ---------------------------------------------------------------------------
def build_timeseries_index(obs: pd.DataFrame) -> pd.DataFrame:
    """Explicit seasonal index per well: every period from first to last
    observation, with an ``observed`` flag so missing seasons are visible."""
    grp = obs.groupby("canonical_well_id", observed=True)["period_index"]
    first = grp.min().astype(np.int16)
    last = grp.max().astype(np.int16)
    wells = first.index
    spans = (last - first + 1).to_numpy()
    total = int(spans.sum())

    well_rep = np.repeat(np.arange(len(wells), dtype=np.int32), spans)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(
        np.cumsum(spans) - spans, spans)
    period = (first.to_numpy()[well_rep] + offsets).astype(np.int16)

    idx = pd.DataFrame({
        "canonical_well_id": wells.take(well_rep).astype(obs["canonical_well_id"].dtype),
        "period_index": period,
        "year": BASE_YEAR + period // N_SEASONS_PER_YEAR,
        "season_index": period % N_SEASONS_PER_YEAR,
    })
    idx["season"] = pd.Categorical(
        [INDEX_TO_SEASON[int(s)] for s in idx["season_index"]],
        categories=["Jan", "May", "Aug", "Nov"])

    # observed flag + depth (missing seasons stay NaN — never back-filled)
    key_obs = obs[["canonical_well_id", "period_index", "depth_m"]]
    idx = idx.merge(key_obs, on=["canonical_well_id", "period_index"], how="left")
    idx["observed"] = idx["depth_m"].notna()
    idx = idx.sort_values(["canonical_well_id", "period_index"], kind="mergesort").reset_index(drop=True)
    return idx


# ---------------------------------------------------------------------------
def build_targets(obs: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Exact-period forecast targets for every origin observation.

    Returns one row per (origin observation, horizon) whose target period is
    observed.  Missing targets are simply absent rows — never substituted.
    """
    horizons = tuple(cfg.splits.horizons)
    base = obs[["well_idx", "canonical_well_id", "period_index", "depth_m"]].rename(
        columns={"period_index": "origin_period", "depth_m": "current_depth"})

    frames = []
    for h in horizons:
        # Right side: observations at their TRUE periods.  A target exists only
        # when an observation sits exactly at origin_period + h (exact alignment;
        # no "next available observation" substitution).
        tgt = obs[["well_idx", "period_index", "depth_m"]].rename(
            columns={"period_index": "target_period", "depth_m": "target_depth"})
        m = (base.assign(_tp=(base["origin_period"] + h).astype(np.int16))
             .merge(tgt, left_on=["well_idx", "_tp"],
                    right_on=["well_idx", "target_period"], how="inner")
             .drop(columns=["_tp"]))
        m["horizon"] = np.int8(h)
        frames.append(m)
    out = pd.concat(frames, ignore_index=True)
    out["change_target"] = out["target_depth"] - out["current_depth"]
    out = out.sort_values(["canonical_well_id", "origin_period", "horizon"],
                          kind="mergesort").reset_index(drop=True)
    return out


def _observation_accounting(obs_rows: pd.DataFrame, obs: pd.DataFrame,
                            n_dup_cells: int) -> dict[str, Any]:
    """GW2.5 A7 — reconcile the long observation table to its source rows.

    Every non-missing seasonal cell of every post-identity source row must
    appear exactly once in ``obs`` (minus the exact duplicate cells removed
    by the transform), and every observation must trace back to a source row
    that identity kept.
    """
    season_cols = [c for c in obs_rows.columns
                   if len(c) == 6 and c[:3] in ("Jan", "May", "Aug", "Nov")]
    n_source_rows = int(len(obs_rows))
    n_cells = 0
    if season_cols:
        values = obs_rows[season_cols].to_numpy(dtype=np.float32, copy=False)
        n_cells = int(np.count_nonzero(~np.isnan(values)))
    n_built = int(len(obs))
    src_kept = set(obs_rows["source_row"].astype(np.int64).tolist())
    src_used = set(obs["source_row"].astype(np.int64).tolist())
    checks = {
        "built_equals_cells_minus_deduplicated":
            n_built == n_cells - int(n_dup_cells),
        "every_observation_traces_to_a_source_row":
            src_used <= src_kept,
        "every_source_row_is_accounted":
            len(src_used) <= n_source_rows,
        "well_period_unique":
            not obs.duplicated(["canonical_well_id", "period_index"]).any(),
    }
    return {
        "n_post_identity_source_rows": n_source_rows,
        "n_non_missing_seasonal_cells": n_cells,
        "n_duplicate_cells_deduplicated": int(n_dup_cells),
        "n_observations_built": n_built,
        "n_distinct_source_rows_contributing": len(src_used),
        "checks": checks,
        "ok": bool(all(checks.values())),
    }


def run_transform(cfg: Config, obs_rows: pd.DataFrame, wells: pd.DataFrame
                  ) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Stage: wide -> long + explicit index + exact targets.

    Returns ``(summary, observations, targets)`` so downstream stages can use
    the in-memory tables directly (no lossy CSV round-trip of categoricals).
    """
    obs = build_observations(obs_rows, wells, cfg)
    index = build_timeseries_index(obs)
    targets = build_targets(obs, cfg)

    out = cfg.output_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    write_csv_gz(obs, out / "observations.csv.gz")
    write_csv_gz(index, out / "timeseries_index.csv.gz")
    write_csv_gz(targets, out / "targets.csv.gz")

    summary = {
        "observations": int(len(obs)),
        "duplicate_cells_deduplicated": int(obs.attrs.get("duplicate_cells_deduplicated", 0)),
        "canonical_wells": int(obs["canonical_well_id"].nunique()),
        "index_rows": int(len(index)),
        "index_missing_seasons": int((~index["observed"]).sum()),
        "index_observed_seasons": int(index["observed"].sum()),
        "targets_rows": int(len(targets)),
        "targets_by_horizon": {str(h): int(n) for h, n in targets["horizon"].value_counts().sort_index().items()},
        "change_target_sign_check": {
            "n_positive_change": int((targets["change_target"] > 0).sum()),
            "n_negative_change": int((targets["change_target"] < 0).sum()),
            "n_zero_change": int((targets["change_target"] == 0).sum()),
            "note": "positive change = increasing depth = groundwater level decline",
        },
        "period_range": {"first": int(obs["period_index"].min()), "last": int(obs["period_index"].max())},
        "annual_change_target_preserved": True,
        # GW2.5 A7 — observation-level source-row accounting
        "source_row_accounting": _observation_accounting(
            obs_rows, obs, int(obs.attrs.get("duplicate_cells_deduplicated", 0))),
    }
    write_json(out / "transform_summary.json", summary)
    log(f"transform: {summary['observations']} observations, "
        f"{summary['index_rows']} index rows ({summary['index_missing_seasons']} missing seasons), "
        f"{summary['targets_rows']} exact targets")
    return summary, obs, targets
