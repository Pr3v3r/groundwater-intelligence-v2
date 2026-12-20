"""Well identity resolution tests (GW2 Task 3)."""

from __future__ import annotations

import numpy as np


def test_every_raw_record_accounted_for(identity, raw_df):
    mapping = identity.mapping
    assert len(mapping) == len(raw_df)
    assert set(mapping["decision"]) <= {
        "kept", "deduplicated_exact_duplicate", "quarantined_conflicting_measurement"}


def test_exact_duplicates_removed(identity):
    c = identity.audit["counts"]
    assert c["deduplicated_records"] == 1
    assert c["raw_well_records"] - c["deduplicated_records"] - c["quarantined_records"] \
        == c["records_used_for_observations"]


def test_conflicting_measurements_quarantined(identity, obs):
    c = identity.audit["counts"]
    assert c["conflicting_seasonal_cells"] == 1
    assert c["quarantined_records"] == 2      # both rows holding the conflict
    # no conflicting well-period survives in the observation table
    key = obs.groupby(["canonical_well_id", "period_index"], observed=True)["depth_m"]
    assert (key.nunique() <= 1).all()


def test_station_code_alone_never_merges_wells(identity):
    """Rows sharing a station code but differing identity stay separate wells
    yet share a leakage-prevention group."""
    wells = identity.wells
    codes = wells["station_code"].astype(str)
    alpha = wells[codes == "C1"]
    assert len(alpha) == 2                                    # Alpha + Beta
    assert alpha["canonical_well_id"].nunique() == 2
    assert alpha["leakage_group"].nunique() == 1              # shared code -> same group


def test_colocation_shares_leakage_group(identity):
    wells = identity.wells.set_index("station_code")
    gamma, delta = wells.loc["C2"], wells.loc["C3"]
    assert gamma["canonical_well_id"] != delta["canonical_well_id"]   # separate wells
    assert gamma["leakage_group"] == delta["leakage_group"]           # but colocated


def test_leakage_groups_partition_wells(identity):
    wells = identity.wells
    assert wells["leakage_group"].notna().all()
    assert wells["canonical_well_id"].is_unique


def test_identity_is_deterministic(cfg, raw_df, identity):
    from gw2.identity import resolve_identity
    again = resolve_identity(raw_df, cfg)
    assert list(again.wells["canonical_well_id"]) == list(identity.wells["canonical_well_id"])
    assert list(again.wells["leakage_group"]) == list(identity.wells["leakage_group"])


def test_no_observation_removed_silently(identity):
    c = identity.audit["counts"]
    # dedup + quarantine are explicit, documented decisions (never silent)
    assert c["deduplicated_records"] >= 0 and c["quarantined_records"] >= 0
    assert identity.audit["counts"]["records_used_for_observations"] == len(
        identity.observations_rows)
