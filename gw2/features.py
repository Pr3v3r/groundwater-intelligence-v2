"""GW2 Task 6 — historical feature construction (origin-safe).

Every feature for an example with forecast origin period ``p`` is computed
using **only** observations at periods strictly before ``p`` (plus the
current measurement at ``p`` itself, which is known at the origin):

* ``depth_current``              — measurement at the origin
* ``lag1..lag3``                 — exact seasonal-period lags (p-1, p-2, p-3);
                                   NaN when that season is missing (explicit,
                                   never back-filled or interpolated)
* ``lag4`` / ``lag8``            — same season one / two years earlier
* ``prev_obs_depth``             — most recent observation before p
* ``periods_since_prev_obs``     — time since that observation
* ``chg_prev_season``            — lag1 - lag2   (historical seasonal change)
* ``chg_same_season_yoy``        — lag4 - lag8   (historical annual change)
* ``chg_since_prev_obs``         — current - previous observation
* ``hist_mean`` / ``hist_std``   — trailing mean/variability over ALL history
                                   strictly before p (no full-history well
                                   averages: computed per origin)
* ``trailing4_mean`` / ``trailing4_std`` — last up-to-4 seasonal slots
* ``n_hist_obs``                 — number of historical observations before p
* ``hist_missing_frac``          — share of seasonal slots before p that are
                                   missing (from the well's first observation)
* ``season_sin`` / ``season_cos``— seasonal encoding
* static location/well metadata  — latitude, longitude, well depth, state,
                                   agency, well type, aquifer type

No feature uses future observations, future-derived statistics, or identifiers
that act as shortcuts (well ids are keys, never features).  Climate and
specific-yield integration are deferred until provenance, availability and
identity alignment are verified (see report).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config, N_SEASONS_PER_YEAR, SEASONS
from gw2.qc import BASE_FLAG_COLS, PHYSICAL_FLAG_COLS, WELL_HISTORY_FLAG_COL
from gw2.utils import log, write_csv_gz, write_json

LAG_PERIODS = (1, 2, 3, 4, 8)
STATIC_FEATURE_COLS = ["latitude", "longitude", "well_depth_m", "state", "agency",
                       "well_type", "aquifer_type"]
# QC columns are *labels* joined onto examples (origin/target side); they are
# deliberately NOT part of NUMERIC_FEATURES / CATEGORICAL_FEATURES — target QC
# flags and qc_clean_example must never become model inputs (GW2.5 A2).
QC_FLAG_COLS: list[str] = list(BASE_FLAG_COLS) + ["qc_clean"]

# Declared feature lists (preprocessing/statistics are fit on training data only).
NUMERIC_FEATURES: tuple[str, ...] = (
    "depth_current", "lag1", "lag2", "lag3", "lag4", "lag8", "prev_obs_depth",
    "periods_since_prev_obs", "hist_mean", "hist_std", "trailing4_mean", "trailing4_std",
    "chg_prev_season", "chg_same_season_yoy", "chg_since_prev_obs", "n_hist_obs",
    "hist_missing_frac", "season_sin", "season_cos", "latitude", "longitude", "well_depth_m",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("state", "agency", "well_type", "aquifer_type")


class FeatureError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
def compute_observation_features(obs: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Features per observation (each observation is a forecast origin)."""
    obs = obs.sort_values(["well_idx", "period_index"], kind="mergesort").reset_index(drop=True)
    g = obs.groupby("well_idx", sort=False)

    feat = obs[["well_idx", "canonical_well_id", "leakage_group", "period_index",
                "year", "season", "season_index", "depth_m", "source_row",
                "source_station_code"] + STATIC_FEATURE_COLS].copy()

    # --- history strictly before the origin -----------------------------
    n_hist = g.cumcount().astype(np.int32)
    prev_period = g["period_index"].shift(1)
    prev_depth = g["depth_m"].shift(1)
    first_period = g["period_index"].transform("min")

    feat["n_hist_obs"] = n_hist
    feat["prev_obs_depth"] = prev_depth.astype(np.float32)
    feat["periods_since_prev_obs"] = (obs["period_index"] - prev_period).astype(np.float32)
    span = (obs["period_index"] - first_period).astype(np.float32)
    feat["hist_missing_frac"] = np.where(
        span > 0, 1.0 - n_hist.astype(np.float32) / span.replace(0, np.nan), np.nan).astype(np.float32)

    # --- expanding (origin-wise) moments over strictly-earlier history --
    # (grouped cumsums on a float64 helper frame: pandas groupby __getitem__
    #  would misinterpret a raw Series as a column-name selector)
    helper = pd.DataFrame({"w": obs["well_idx"].to_numpy(),
                           "d": obs["depth_m"].to_numpy(dtype=np.float64)})
    helper["d2"] = helper["d"] * helper["d"]
    gh = helper.groupby("w", sort=False)
    cs = gh["d"].cumsum().to_numpy()
    cs2 = gh["d2"].cumsum().to_numpy()
    d = obs["depth_m"].to_numpy(dtype=np.float64)
    hist_sum = cs - d
    hist_n = n_hist.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        hist_mean = hist_sum / hist_n
        hist_var = (cs2 - d * d) - (hist_sum * hist_sum) / hist_n
        hist_std = np.sqrt(np.maximum(hist_var, 0.0) / hist_n)
    feat["hist_mean"] = np.where(hist_n >= 1, hist_mean, np.nan).astype(np.float32)
    feat["hist_std"] = np.where(hist_n >= 2, hist_std, np.nan).astype(np.float32)

    # --- exact seasonal-period lags (explicit missingness) --------------
    base = obs[["well_idx", "period_index", "depth_m"]]
    for k in LAG_PERIODS:
        right = base.rename(columns={"period_index": "_k", "depth_m": f"lag{k}"})
        left = obs[["well_idx", "period_index"]].copy()
        left["_k"] = (left["period_index"] - k).astype(np.int16)
        merged = left.merge(right, on=["well_idx", "_k"], how="left")
        feat[f"lag{k}"] = merged[f"lag{k}"].to_numpy(dtype=np.float32)

    # --- historical signed changes (from explicit lags) -----------------
    feat["chg_prev_season"] = (feat["lag1"] - feat["lag2"]).astype(np.float32)
    feat["chg_same_season_yoy"] = (feat["lag4"] - feat["lag8"]).astype(np.float32)
    feat["chg_since_prev_obs"] = (feat["depth_m"] - feat["prev_obs_depth"]).astype(np.float32)

    # --- trailing window (last up-to-4 seasonal slots) ------------------
    lags = feat[[f"lag{k}" for k in (1, 2, 3, 4)]].to_numpy(dtype=np.float32)
    cnt = np.sum(~np.isnan(lags), axis=1)
    total = np.nansum(lags, axis=1)
    tmean = np.where(cnt > 0, total / np.maximum(cnt, 1), np.nan)
    dev = lags - tmean[:, None]
    sq = np.nansum(np.where(np.isnan(lags), 0.0, dev * dev), axis=1)
    with np.errstate(invalid="ignore"):
        tstd = np.where(cnt >= 2, np.sqrt(sq / np.maximum(cnt, 1)), np.nan)
    feat["trailing4_mean"] = tmean.astype(np.float32)
    feat["trailing4_std"] = tstd.astype(np.float32)

    # --- seasonal encoding ---------------------------------------------
    ang = 2.0 * np.pi * obs["season_index"].to_numpy(dtype=np.float32) / N_SEASONS_PER_YEAR
    feat["season_sin"] = np.sin(ang).astype(np.float32)
    feat["season_cos"] = np.cos(ang).astype(np.float32)

    feat["depth_current"] = obs["depth_m"].astype(np.float32)
    feat["has_history"] = (n_hist > 0)
    return feat


# ---------------------------------------------------------------------------
def build_examples(cfg: Config, obs: pd.DataFrame, targets: pd.DataFrame,
                   flags: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join origin-safe features with exact-period targets and QC flags."""
    feats = compute_observation_features(obs, cfg)

    if "well_idx" not in targets.columns:
        raise FeatureError("targets table missing well_idx; re-run the transform stage.")

    # canonical_well_id comes from the targets side (identical values; avoid suffixing)
    feats = feats.drop(columns=["canonical_well_id"])
    ex = targets.merge(
        feats, left_on=["well_idx", "origin_period"],
        right_on=["well_idx", "period_index"], how="inner", validate="many_to_one")
    if ex.empty:
        raise FeatureError("No examples produced; check targets/feature join keys.")

    # origin QC flags
    f_origin = flags[["well_idx", "period_index"] + QC_FLAG_COLS].rename(
        columns={c: f"origin_{c}" for c in QC_FLAG_COLS} | {"period_index": "origin_period"})
    ex = ex.merge(f_origin, on=["well_idx", "origin_period"], how="left", validate="many_to_one")
    # target QC flags (drives the labelled sensitivity population)
    f_target = flags[["well_idx", "period_index"] + QC_FLAG_COLS].rename(
        columns={c: f"target_{c}" for c in QC_FLAG_COLS} | {"period_index": "target_period"})
    ex = ex.merge(f_target, on=["well_idx", "target_period"], how="left", validate="many_to_one")

    ex["example_id"] = (ex["canonical_well_id"].astype(str) + "|"
                        + ex["origin_period"].astype(str) + "|h"
                        + ex["horizon"].astype(str))
    if ex["example_id"].duplicated().any():
        raise FeatureError("Duplicate example_id detected — origin/horizon keys must be unique.")

    # Sensitivity population label (always reported *alongside* the complete
    # eligible population, never instead of it).  It combines only the
    # protocol-independent flag families: documented physical flags and the
    # origin-safe per-well historical rule, at the origin AND at the target.
    # Protocol/fold statistical QC is deliberately NOT folded in here (it is
    # scope-specific and fitted later, per protocol/fold — GW2.5 A2), and
    # this label is never a model feature.
    origin_clean = ex["origin_qc_clean"].fillna(False)
    target_clean = ex["target_qc_clean"].fillna(False)
    ex["qc_clean_example"] = (origin_clean & target_clean).astype(bool)

    ex["target_year"] = (ex["target_period"] // N_SEASONS_PER_YEAR) + 2000
    ex["target_season_index"] = (ex["target_period"] % N_SEASONS_PER_YEAR)
    ex["target_season"] = pd.Categorical(
        [SEASONS[i] for i in ex["target_season_index"].to_numpy()],
        categories=list(SEASONS))
    ex["origin_year"] = (ex["origin_period"] // N_SEASONS_PER_YEAR) + 2000
    ex["origin_season"] = pd.Categorical(
        [SEASONS[i] for i in (ex["origin_period"] % N_SEASONS_PER_YEAR).to_numpy()],
        categories=list(SEASONS))

    # memory-efficient dtypes for the wide example table
    for c in ex.columns:
        if ex[c].dtype == np.float64:
            ex[c] = ex[c].astype(np.float32)

    meta = {
        "n_examples": int(len(ex)),
        "n_wells": int(ex["canonical_well_id"].nunique()),
        "n_leakage_groups": int(ex["leakage_group"].nunique()),
        "by_horizon": {str(h): int(n) for h, n in ex["horizon"].value_counts().sort_index().items()},
        "origin_period_range": [int(ex["origin_period"].min()), int(ex["origin_period"].max())],
        "target_period_range": [int(ex["target_period"].min()), int(ex["target_period"].max())],
        "n_qc_clean_examples": int(ex["qc_clean_example"].sum()),
        "n_examples_without_history": int((~ex["has_history"]).sum()),
        "annual_change_target_preserved": bool((ex["horizon"] == 4).any()),
        "n_columns": int(ex.shape[1]),
        "feature_columns": [c for c in ex.columns],
    }
    return ex, meta


def run_features(cfg: Config, obs: pd.DataFrame, targets: pd.DataFrame,
                 flags: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage: features + example table."""
    ex, meta = build_examples(cfg, obs, targets, flags)
    out = cfg.output_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    write_csv_gz(ex, out / "examples_features.csv.gz")
    write_json(out / "features_summary.json", meta)
    log(f"features: {meta['n_examples']} examples from {meta['n_wells']} wells, "
        f"horizons={meta['by_horizon']}")
    return ex, meta
