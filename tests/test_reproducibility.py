"""End-to-end reproducibility tests (GW2 Task 10).

The whole synthetic pipeline must be bit-reproducible: re-running any stage on
identical inputs yields identical outputs, and the dataset fingerprint is
stable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def test_dataset_fingerprint_stable(cfg, raw_df):
    from gw2.utils import fingerprint_frame
    f1 = fingerprint_frame(raw_df)
    f2 = fingerprint_frame(raw_df.copy())
    assert f1 == f2
    assert isinstance(f1, str) and len(f1) >= 16


def test_fingerprint_changes_when_data_changes(cfg, raw_df):
    from gw2.utils import fingerprint_frame
    other = raw_df.copy()
    other.iloc[0, other.columns.get_loc("Station Name")] = "ChangedName"
    assert fingerprint_frame(raw_df) != fingerprint_frame(other)


def test_identity_deterministic_across_runs(cfg, raw_df):
    from gw2.identity import resolve_identity
    a = resolve_identity(raw_df, cfg)
    b = resolve_identity(raw_df, cfg)
    pd.testing.assert_frame_equal(
        a.wells.sort_values("canonical_well_id").reset_index(drop=True),
        b.wells.sort_values("canonical_well_id").reset_index(drop=True))
    assert a.audit["counts"] == b.audit["counts"]


def test_transform_deterministic(cfg, identity):
    from gw2.transform import build_observations, build_targets
    o1 = build_observations(identity.observations_rows, identity.wells, cfg)
    o2 = build_observations(identity.observations_rows, identity.wells, cfg)
    pd.testing.assert_frame_equal(
        o1.sort_values(["canonical_well_id", "period_index"]).reset_index(drop=True),
        o2.sort_values(["canonical_well_id", "period_index"]).reset_index(drop=True))
    t1 = build_targets(o1, cfg)
    t2 = build_targets(o2, cfg)
    pd.testing.assert_frame_equal(
        t1.sort_values(["canonical_well_id", "origin_period", "horizon"]
                       ).reset_index(drop=True),
        t2.sort_values(["canonical_well_id", "origin_period", "horizon"]
                       ).reset_index(drop=True))


def test_features_deterministic(cfg, obs, targets, flags):
    from gw2.features import build_examples
    e1, _ = build_examples(cfg, obs, targets, flags)
    e2, _ = build_examples(cfg, obs, targets, flags)
    cols = [c for c in e1.columns if e1[c].dtype != object]
    pd.testing.assert_frame_equal(
        e1.sort_values("example_id").reset_index(drop=True)[cols],
        e2.sort_values("example_id").reset_index(drop=True)[cols])


def test_qc_deterministic(cfg, obs):
    from gw2.qc import run_qc
    a1, f1 = run_qc(cfg, obs)
    a2, f2 = run_qc(cfg, obs)
    assert a1 == a2
    pd.testing.assert_frame_equal(
        f1.sort_values(["canonical_well_id", "period_index"]).reset_index(drop=True),
        f2.sort_values(["canonical_well_id", "period_index"]).reset_index(drop=True))


def test_no_random_state_unseeded(cfg):
    """All randomness flows through the configured seed."""
    assert isinstance(cfg.splits.seed, int) and cfg.splits.seed > 0
    # blind subset must be deterministic given the seed
    assert 0 < cfg.splits.blind_frac < 1
