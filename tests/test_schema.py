"""Schema validation tests (GW2 Task 2)."""

from __future__ import annotations

import pytest

from gw2.schema import (META_COLUMNS, SchemaValidationError, expected_season_columns,
                        validate_header, validate_or_raise, validate_units)


def test_full_header_validates():
    cols = list(META_COLUMNS) + expected_season_columns(2024)
    rep = validate_header(cols, final_year=2024)
    assert rep.ok, rep.errors
    assert rep.n_season_columns == 100
    assert rep.n_meta_columns == len(META_COLUMNS)


def test_missing_seasonal_column_rejected():
    cols = list(META_COLUMNS) + expected_season_columns(2024)
    cols.remove("Nov-24")
    rep = validate_header(cols, final_year=2024)
    assert not rep.ok
    assert "Nov-24" in rep.missing_season_columns


def test_missing_metadata_column_rejected():
    cols = [c for c in META_COLUMNS if c != "Latitude"] + expected_season_columns(2024)
    rep = validate_header(cols, final_year=2024)
    assert not rep.ok
    assert "Latitude" in rep.missing_meta


def test_bad_cadence_rejected():
    cols = list(META_COLUMNS) + expected_season_columns(2024)
    # substitute the Jan-00 column with a month outside the Jan/May/Aug/Nov cadence
    cols[cols.index("Jan-00")] = "Feb-00"
    rep = validate_header(cols, final_year=2024)
    assert not rep.ok


def test_units_must_be_metres():
    assert validate_units({"m": 100}).ok
    rep = validate_units({"m": 90, "feet": 10})
    assert not rep.ok
    with pytest.raises(SchemaValidationError):
        validate_or_raise(rep)


def test_validate_or_raise_passes_on_valid_report():
    cols = list(META_COLUMNS) + expected_season_columns(2024)
    validate_or_raise(validate_header(cols, final_year=2024))
