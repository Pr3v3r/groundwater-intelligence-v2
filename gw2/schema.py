"""Explicit schema validation for the raw research CSV (GW2 Task 2).

The schema is declared, not inferred: every required column must be present,
the seasonal columns must match the documented Jan/May/Aug/Nov cadence, and
measurement units must be the documented metres.  Failures raise
:class:`SchemaValidationError` with actionable messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from gw2.config import SEASONS, BASE_YEAR

# Columns that identify the well / its context (everything that is not a
# seasonal measurement column).
META_COLUMNS: tuple[str, ...] = (
    "Station Code",
    "Station Name",
    "Station Type",
    "Agency Name",
    "State",
    "District",
    "Tehsil",
    "Data Acquisition",
    "Block",
    "Village",
    "Latitude",
    "Longitude",
    "Data Available From",
    "Latest  Data Available",
    "Type of Well",
    "Aquifer Type",
    "Well Depth",
    "Data Type Code",
    "Data Type Description",
    "Unit",
)

SEASON_COL_RE = re.compile(r"^(Jan|May|Aug|Nov)-(\d{2})$")

ALLOWED_UNITS: tuple[str, ...] = ("m",)


class SchemaValidationError(ValueError):
    """Raised when the raw file does not match the declared schema."""


@dataclass
class SchemaReport:
    ok: bool = True
    n_meta_columns: int = 0
    n_season_columns: int = 0
    season_columns: list[str] = field(default_factory=list)
    missing_meta: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    bad_season_columns: list[str] = field(default_factory=list)
    missing_season_columns: list[str] = field(default_factory=list)
    units: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "n_meta_columns": self.n_meta_columns,
            "n_season_columns": self.n_season_columns,
            "season_columns_first": self.season_columns[:4],
            "season_columns_last": self.season_columns[-4:],
            "missing_meta": self.missing_meta,
            "unexpected_columns": self.unexpected_columns,
            "bad_season_columns": self.bad_season_columns,
            "missing_season_columns": self.missing_season_columns,
            "units": self.units,
            "errors": self.errors,
        }


def expected_season_columns(final_year: int) -> list[str]:
    """Jan-00 .. Nov-<final_year-2000> in chronological order."""
    cols: list[str] = []
    for year in range(BASE_YEAR, final_year + 1):
        yy = f"{year % 100:02d}"
        for s in SEASONS:
            cols.append(f"{s}-{yy}")
    return cols


def validate_header(columns: list[str], final_year: int = 2024) -> SchemaReport:
    """Validate a raw header against the declared schema. Never mutates data."""
    rep = SchemaReport()
    cols = list(columns)

    missing_meta = [c for c in META_COLUMNS if c not in cols]
    rep.missing_meta = missing_meta
    if missing_meta:
        rep.errors.append(f"missing required metadata columns: {missing_meta}")

    season_cols = [c for c in cols if SEASON_COL_RE.match(c)]
    rep.season_columns = season_cols
    rep.n_season_columns = len(season_cols)
    rep.n_meta_columns = len([c for c in cols if c in META_COLUMNS])

    expected = expected_season_columns(final_year)
    missing_season = [c for c in expected if c not in season_cols]
    extra_season = [c for c in season_cols if c not in expected]
    rep.missing_season_columns = missing_season
    if missing_season:
        rep.errors.append(
            f"missing {len(missing_season)} seasonal measurement columns "
            f"(first few: {missing_season[:6]}); expected the Jan/May/Aug/Nov cadence "
            f"{expected[0]}..{expected[-1]}"
        )
    if extra_season:
        rep.bad_season_columns = extra_season
        rep.errors.append(f"unexpected seasonal columns: {extra_season[:6]}")

    known = set(META_COLUMNS) | set(season_cols)
    unexpected = [c for c in cols if c not in known]
    rep.unexpected_columns = unexpected
    if unexpected:
        # Not fatal, but recorded so the audit is explicit.
        rep.errors.append(f"unexpected (undeclared) columns present: {unexpected[:6]}")

    rep.ok = not missing_meta and not missing_season and not extra_season
    return rep


def validate_units(unit_values: dict[str, int]) -> SchemaReport:
    """Units must be the documented metres.  Returns a report with errors."""
    rep = SchemaReport()
    rep.units = dict(unit_values)
    bad = {u: n for u, n in unit_values.items() if u not in ALLOWED_UNITS}
    if bad:
        rep.ok = False
        rep.errors.append(
            f"unsupported measurement unit(s) {bad}; GW2 documents metres ('m') "
            f"as the only accepted unit for this dataset"
        )
    return rep


def validate_or_raise(header_report: SchemaReport) -> None:
    if not header_report.ok:
        raise SchemaValidationError(
            "Raw dataset failed schema validation:\n  - " + "\n  - ".join(header_report.errors)
        )
