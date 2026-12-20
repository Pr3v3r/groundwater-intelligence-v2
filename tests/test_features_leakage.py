"""Feature-construction leakage tests (GW2 Task 6).

The central guarantee: every feature of an example with forecast origin ``p``
depends only on observations at periods <= p.  The future-perturbation test
shifts every measurement AFTER a cut period and asserts that all features for
origins at or before the cut are bit-identical.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.conftest import perturb_future

NUMERIC_FEATURE_COLS = [
    "depth_current", "lag1", "lag2", "lag3", "lag4", "lag8", "prev_obs_depth",
    "periods_since_prev_obs", "hist_mean", "hist_std", "trailing4_mean",
    "trailing4_std", "chg_prev_season", "chg_same_season_yoy",
    "chg_since_prev_obs", "n_hist_obs", "hist_missing_frac",
    "season_sin", "season_cos", "latitude", "longitude", "well_depth_m",
]


def _features_for(obs, cfg):
    from gw2.features import compute_observation_features
    return compute_observation_features(obs, cfg)


def test_future_perturbation_leaves_past_features_untouched(cfg, obs):
    cut = 60
    base = _features_for(obs, cfg)
    pert = _features_for(perturb_future(obs, cut), cfg)

    past = base["period_index"] <= cut
    b = base.loc[past].sort_values(["well_idx", "period_index"]).reset_index(drop=True)
    p = pert.loc[past].sort_values(["well_idx", "period_index"]).reset_index(drop=True)
    assert len(b) > 0
    for col in NUMERIC_FEATURE_COLS:
        bv = b[col].to_numpy(dtype=np.float64)
        pv = p[col].to_numpy(dtype=np.float64)
        assert np.array_equal(bv, pv, equal_nan=True), \
            f"feature {col} changed for origins <= {cut} when the future was perturbed"


def test_future_perturbation_changes_future_features(cfg, obs):
    """Sanity: the perturbation must actually reach the feature table."""
    cut = 60
    base = _features_for(obs, cfg)
    pert = _features_for(perturb_future(obs, cut), cfg)
    fut = base["period_index"] > cut
    same = np.isclose(base.loc[fut, "depth_current"].to_numpy(dtype=float),
                      pert.loc[fut, "depth_current"].to_numpy(dtype=float),
                      equal_nan=True)
    assert not same.all(), "perturbation had no effect — test would be vacuous"


def test_hist_stats_use_only_strictly_earlier_history(cfg, obs):
    feats = _features_for(obs, cfg)
    g = obs.sort_values(["well_idx", "period_index"]).groupby("well_idx", sort=False)
    # n_hist_obs at an origin counts strictly earlier observations
    expected_n = g.cumcount().to_numpy()
    got = feats.sort_values(["well_idx", "period_index"])["n_hist_obs"].to_numpy()
    assert np.array_equal(expected_n, got)
    # first observation of every well carries no history
    first = feats["n_hist_obs"] == 0
    assert feats.loc[first, "prev_obs_depth"].isna().all()
    assert feats.loc[first, "hist_mean"].isna().all()


def test_missing_lags_are_nan_not_interpolated(cfg, obs, examples):
    """Wells missing a season must show NaN lag, never a back-filled value."""
    sparse = examples[examples["source_station_code"].astype(str) == "C2"]
    assert len(sparse) > 0
    # Gamma observes only Jan periods; lag1 (previous period) is always absent
    assert sparse["lag1"].isna().all()
    # lag4 (same season last year) is present for every origin except the
    # well's very first observation (no prior year exists — NaN, not filled)
    assert sparse["lag4"].iloc[1:].notna().all()
    assert sparse["lag4"].iloc[0] != sparse["lag4"].iloc[0]  # NaN


def test_examples_have_unique_ids_and_history_flag(cfg, examples):
    assert not examples["example_id"].duplicated().any()
    assert examples["has_history"].dtype == bool
    assert "qc_clean_example" in examples.columns


def test_no_identifier_leaks_into_feature_columns(cfg, examples):
    """Well identifiers are join keys, never model inputs."""
    from gw2.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
    forbidden = {"canonical_well_id", "leakage_group", "example_id",
                 "source_row", "source_station_code", "station_code",
                 "station_name", "target_depth", "change_target",
                 "target_period", "horizon"}
    assert not (set(NUMERIC_FEATURES) & forbidden)
    assert not (set(CATEGORICAL_FEATURES) & forbidden)
    # every declared feature actually exists in the example table
    assert set(NUMERIC_FEATURES) <= set(examples.columns)
    assert set(CATEGORICAL_FEATURES) <= set(examples.columns)
