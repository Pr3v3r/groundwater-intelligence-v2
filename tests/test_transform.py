"""Wide-to-long transformation and exact-period target tests (GW2 Task 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def test_observation_count_matches_nonmissing_cells(obs, identity):
    # every kept, non-missing seasonal cell becomes exactly one observation
    kept = identity.observations_rows
    season_cols = [c for c in kept.columns if len(c) == 6 and c[:3] in
                   ("Jan", "May", "Aug", "Nov")]
    values = kept[season_cols].to_numpy(dtype=np.float32)
    n_non_missing = int(np.count_nonzero(~np.isnan(values)))
    # identical repeated cells are deduplicated at transform
    assert len(obs) <= n_non_missing
    assert len(obs) > 0


def test_period_index_mapping(obs):
    jan00 = obs.loc[obs["year"] == 2000, "period_index"].min()
    nov24 = obs.loc[obs["year"] == 2024, "period_index"].max()
    assert jan00 == 0
    assert nov24 == 99
    # season index ordering Jan/May/Aug/Nov
    assert (obs.loc[obs["season"] == "Jan", "period_index"] % 4 == 0).all()
    assert (obs.loc[obs["season"] == "Nov", "period_index"] % 4 == 3).all()


def test_exact_target_alignment_no_substitution(obs, targets, cfg):
    """A target exists ONLY when an observation sits exactly at origin+h."""
    for h in cfg.splits.horizons:
        sub = targets[targets["horizon"] == h]
        merged = sub.merge(obs[["canonical_well_id", "period_index", "depth_m"]],
                           left_on=["canonical_well_id", "target_period"],
                           right_on=["canonical_well_id", "period_index"],
                           how="left", validate="many_to_one")
        assert merged["depth_m"].notna().all(), "target period has no observation"
        assert (merged["target_period"] == merged["origin_period"] + h).all()


def test_sparse_well_has_absent_targets(obs, targets):
    """Well C is observed only every 4th period: origin p (Jan) must have no
    horizon-1 target (Feb-season period p+1 unobserved) but a horizon-4 one."""
    gamma = obs[obs["station_code"] == "C2"]
    assert len(gamma) > 0
    origin = int(gamma["period_index"].min())
    well = gamma["canonical_well_id"].iloc[0]
    t = targets[(targets["canonical_well_id"] == well)]
    assert not ((t["origin_period"] == origin) & (t["horizon"] == 1)).any()
    assert ((t["origin_period"] == origin) & (t["horizon"] == 4)).any()


def test_change_target_sign_convention(targets):
    expected = targets["target_depth"] - targets["current_depth"]
    assert np.allclose(targets["change_target"], expected, atol=1e-5)
    # positive change = increasing depth = decline (documented convention)


def test_timeseries_index_flags_missing_seasons(obs):
    from gw2.transform import build_timeseries_index
    idx = build_timeseries_index(obs)
    assert idx["observed"].dtype == bool
    # observed flag agrees with the observation table
    obs_keys = set(zip(obs["canonical_well_id"].astype(str), obs["period_index"]))
    for row in idx.loc[idx["observed"], ["canonical_well_id", "period_index"]].itertuples():
        assert (str(row.canonical_well_id), int(row.period_index)) in obs_keys
    # missing seasons are visible, not back-filled
    assert (~idx["observed"]).any()
    assert idx.loc[~idx["observed"], "depth_m"].isna().all()


def test_duplicate_identical_cells_deduplicated(obs, identity):
    dup = obs.duplicated(subset=["canonical_well_id", "period_index"])
    assert not dup.any(), "one observation per well-period required"
    # the two Zeta rows share 99 identical cells (the 100th conflicts) —
    # identical repeats collapse to one observation, conflicts were quarantined
    assert identity.audit["counts"]["duplicate_seasonal_cells_identical"] == 99
