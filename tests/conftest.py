"""Shared fixtures: a deterministic synthetic dataset that exercises every
GW2 rule (exact duplicates, station-code collisions, colocation, conflicting
measurements, sparse history, late-start wells) without touching the real
data.  All tests are hermetic and fast.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gw2.config import Config                      # noqa: E402
from gw2.schema import META_COLUMNS, expected_season_columns  # noqa: E402

SEASON_COLS = expected_season_columns(2024)        # Jan-00 .. Nov-24 (100 cols)


def make_row(code: str, name: str, lat: float, lon: float,
             values: dict[int, float], state: str = "TestState",
             district: str = "TestDistrict", tehsil: str = "TestTehsil",
             well_depth: float = 30.0) -> dict:
    """One raw wide-format row; ``values`` maps period index -> depth (m)."""
    row = {c: "" for c in META_COLUMNS}
    row.update({
        "Station Code": code,
        "Station Name": name,
        "Station Type": "Observation",
        "Agency Name": "TestAgency",
        "State": state,
        "District": district,
        "Tehsil": tehsil,
        "Block": "TestBlock",
        "Village": "TestVillage",
        "Latitude": lat,
        "Longitude": lon,
        "Data Available From": "2000",
        "Latest  Data Available": "2024",
        "Type of Well": "Open",
        "Aquifer Type": "Unconfined",
        "Well Depth": well_depth,
        "Data Type Code": "GWL",
        "Data Type Description": "Groundwater Level",
        "Unit": "m",
    })
    for i, col in enumerate(SEASON_COLS):
        row[col] = values.get(i, np.nan)
    return row


def full_series(base: float, slope: float, periods: range | None = None) -> dict[int, float]:
    periods = periods if periods is not None else range(100)
    return {p: round(base + slope * p, 2) for p in periods}


@pytest.fixture(scope="session")
def cfg(tmp_path_factory) -> Config:
    c = Config()
    c.paths.output_dir = str(tmp_path_factory.mktemp("gw2_out") / "outputs")
    return c


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """Synthetic raw frame (12 rows) covering every identity rule."""
    rows = [
        # A: full record (trend), plus an exact duplicate row
        make_row("C1", "Alpha", 20.0, 78.0, full_series(10.0, 0.05)),
        make_row("C1", "Alpha", 20.0, 78.0, full_series(10.0, 0.05)),   # exact dup
        # B: shares station code with A but different identity -> separate well
        make_row("C1", "Beta", 21.0, 79.0, full_series(25.0, 0.03)),
        # C: sparse (Jan only)
        make_row("C2", "Gamma", 22.5, 80.0, full_series(12.0, 0.08,
                                                        range(0, 100, 4))),
        # D: colocated with C (within 0.001 deg), different code
        make_row("C3", "Delta", 22.5005, 79.9996, full_series(18.0, 0.04,
                                                              range(1, 100, 4))),
        # E: late start (period >= 60)
        make_row("C4", "Epsilon", 19.0, 77.0, full_series(30.0, 0.02,
                                                          range(60, 100))),
        # F: two rows with ONE conflicting cell (period 10) -> both quarantined
        make_row("C5", "Zeta", 23.0, 81.0, full_series(40.0, 0.01)),
        make_row("C5", "Zeta", 23.0, 81.0,
                 {**full_series(40.0, 0.01), 10: 55.0}),
        # G-J: distinct singleton wells (enough groups for spatial splits)
        make_row("C6", "Eta", 24.0, 82.0, full_series(15.0, 0.03)),
        make_row("C7", "Theta", 18.0, 76.0, full_series(22.0, 0.06)),
        make_row("C8", "Iota", 26.0, 84.0, full_series(9.0, 0.07)),
        make_row("C9", "Kappa", 16.0, 74.0,
                 {**full_series(28.0, 0.02), 5: -1.5, 6: -0.5, 7: 0.0}),
    ]
    df = pd.DataFrame(rows)
    df.insert(0, "source_line", np.arange(2, len(df) + 2, dtype=np.int32))
    df.insert(0, "source_row", np.arange(len(df), dtype=np.int32))
    return df


@pytest.fixture(scope="session")
def identity(cfg, raw_df):
    from gw2.identity import resolve_identity
    return resolve_identity(raw_df, cfg)


@pytest.fixture(scope="session")
def obs(identity, cfg):
    from gw2.transform import build_observations
    return build_observations(identity.observations_rows, identity.wells, cfg)


@pytest.fixture(scope="session")
def targets(obs, cfg):
    from gw2.transform import build_targets
    return build_targets(obs, cfg)


@pytest.fixture(scope="session")
def flags(cfg, obs):
    from gw2.qc import run_qc
    _, fl = run_qc(cfg, obs)
    return fl


@pytest.fixture(scope="session")
def examples(cfg, obs, targets, flags):
    from gw2.features import build_examples
    ex, _ = build_examples(cfg, obs, targets, flags)
    return ex


@pytest.fixture(scope="session")
def split_result(cfg, examples, obs, identity):
    from gw2.splits import run_splits
    return run_splits(cfg, examples, obs, identity.wells)


@pytest.fixture(scope="session")
def manifests(split_result):
    return split_result["manifests"]


def perturb_future(obs: pd.DataFrame, cut_period: int, delta: float = 7.77) -> pd.DataFrame:
    """Copy of ``obs`` with every measurement after ``cut_period`` shifted."""
    out = obs.copy()
    mask = out["period_index"] > cut_period
    out.loc[mask, "depth_m"] = out.loc[mask, "depth_m"] + np.float32(delta)
    return out
