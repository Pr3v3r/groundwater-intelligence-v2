"""GW2 Task 2 — reproducible, configurable ingestion of the raw research CSV.

Guarantees
----------
* Paths are relative to the repository root (configurable via config JSON).
* SHA-256 fingerprints are computed for the delivered archive and the
  extracted CSV and recorded in the audit.
* Explicit schema validation (``gw2.schema``) before any analysis.
* Deterministic processing: identical input -> byte-identical derived tables.
* Memory-efficient dtypes (float32 measurements, string identifiers).
* Station codes are preserved verbatim as strings (never parsed as numbers);
  every row keeps its original row identifier (``source_row`` / ``source_line``).
* The source files are opened read-only and are never modified.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gw2 import schema as gw2_schema
from gw2.config import Config, SEASONS, SEASON_TO_INDEX, BASE_YEAR, period_index
from gw2.utils import log, sha256_file, write_json

# Metadata columns that must stay strings (identifiers / free text).
STRING_META = list(gw2_schema.META_COLUMNS)
# Numeric metadata that we read as float32 (not identifiers).
FLOAT_META = ["Latitude", "Longitude", "Well Depth"]


class IngestError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Extraction (read-only with respect to the archive)
# ---------------------------------------------------------------------------
def ensure_raw_csv(cfg: Config) -> Path:
    """Return the path to the raw research CSV, extracting it from the
    delivered zip if necessary.  The zip is only ever read, never rewritten.
    """
    csv_path = cfg.resolve(cfg.paths.raw_research_csv)
    if csv_path.exists():
        return csv_path
    zip_path = cfg.resolve(cfg.paths.raw_research_zip)
    if not zip_path.exists():
        raise IngestError(
            f"Raw research archive not found at '{zip_path}'. "
            f"Place the Figshare archive (DOI {cfg.dataset.doi}) there, or set "
            f"paths.raw_research_zip in the config."
        )
    member = cfg.paths.raw_research_zip_member
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if member not in names:
            raise IngestError(
                f"Member '{member}' not found in {zip_path.name}. Available CSV members: "
                f"{[n for n in names if n.endswith('.csv')][:10]}"
            )
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src, open(csv_path, "wb") as dst:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                dst.write(chunk)
    log(f"extracted raw CSV -> {csv_path.relative_to(cfg.root)} (archive opened read-only)")
    return csv_path


def fingerprints(cfg: Config) -> dict[str, Any]:
    out: dict[str, Any] = {}
    zip_path = cfg.resolve(cfg.paths.raw_research_zip)
    if zip_path.exists():
        out["research_archive_sha256"] = sha256_file(zip_path)
        out["research_archive_bytes"] = zip_path.stat().st_size
        out["research_archive_path"] = str(zip_path.relative_to(cfg.root))
    csv_path = cfg.resolve(cfg.paths.raw_research_csv)
    if csv_path.exists():
        out["research_csv_sha256"] = sha256_file(csv_path)
        out["research_csv_bytes"] = csv_path.stat().st_size
        out["research_csv_path"] = str(csv_path.relative_to(cfg.root))
    kag = cfg.resolve(cfg.paths.raw_kaggle_csv)
    if kag.exists():
        out["kaggle_csv_sha256"] = sha256_file(kag)
        out["kaggle_csv_bytes"] = kag.stat().st_size
        out["kaggle_csv_path"] = str(kag.relative_to(cfg.root))
    return out


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw_research(cfg: Config, csv_path: Path | None = None) -> tuple[pd.DataFrame, gw2_schema.SchemaReport]:
    """Load the raw wide-format research CSV with explicit schema validation."""
    path = csv_path or ensure_raw_csv(cfg)

    header = pd.read_csv(path, nrows=0).columns.tolist()
    report = gw2_schema.validate_header(header, final_year=2024)
    gw2_schema.validate_or_raise(report)

    season_cols = report.season_columns
    dtypes: dict[str, Any] = {c: "str" for c in STRING_META}
    for c in season_cols:
        dtypes[c] = "float32"

    df = pd.read_csv(
        path,
        dtype=dtypes,
        keep_default_na=False,   # never reinterpret literal text (e.g. "NA") as missing
        na_values=[""],          # empty cells -> NaN in numeric columns
        low_memory=False,
    )
    # Guard against columns that were not declared (they arrive as object/str).
    for c in df.columns:
        if c not in dtypes:
            df[c] = df[c].astype("str")

    # Traceability: original row identifiers (0-based data row, 1-based file line).
    df.insert(0, "source_line", np.arange(2, len(df) + 2, dtype=np.int32))
    df.insert(0, "source_row", np.arange(len(df), dtype=np.int32))

    # Units must be the documented metres.
    unit_counts = df["Unit"].value_counts(dropna=False).to_dict()
    unit_report = gw2_schema.validate_units({str(k): int(v) for k, v in unit_counts.items()})
    if not unit_report.ok:
        gw2_schema.validate_or_raise(unit_report)

    report.units = {str(k): int(v) for k, v in unit_counts.items()}
    return df, report


# ---------------------------------------------------------------------------
# Dataset audit (GW2 Task 2)
# ---------------------------------------------------------------------------
def _season_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if gw2_schema.SEASON_COL_RE.match(c)]


def build_dataset_audit(cfg: Config, df: pd.DataFrame, report: gw2_schema.SchemaReport) -> dict[str, Any]:
    """Full machine-readable audit of the raw research dataset."""
    season_cols = _season_columns(df)
    values = df[season_cols].to_numpy(dtype=np.float32, copy=True)  # (n_rows, 100)
    n_rows, n_cols = df.shape
    n_non_missing = int(np.count_nonzero(~np.isnan(values)))

    # Missingness by season and by year -------------------------------
    by_season: dict[str, dict[str, float]] = {}
    for s in SEASONS:
        idx = [i for i, c in enumerate(season_cols) if c.startswith(s + "-")]
        sub = values[:, idx]
        obs = int(np.count_nonzero(~np.isnan(sub)))
        by_season[s] = {"observations": obs, "cells": int(sub.size), "missing": int(sub.size - obs),
                        "missing_rate": round(1.0 - obs / sub.size, 6)}
    years = [BASE_YEAR + int(c.split("-")[1]) for c in season_cols]
    by_year: dict[str, dict[str, float]] = {}
    for y in sorted(set(years)):
        idx = [i for i, yy in enumerate(years) if yy == y]
        sub = values[:, idx]
        obs = int(np.count_nonzero(~np.isnan(sub)))
        by_year[str(y)] = {"observations": obs, "cells": int(sub.size),
                           "missing": int(sub.size - obs),
                           "missing_rate": round(1.0 - obs / sub.size, 6)}

    # Distributions ----------------------------------------------------
    agency_dist = {str(k): int(v) for k, v in df["Agency Name"].value_counts(dropna=False).items()}
    state_dist = {str(k): int(v) for k, v in df["State"].value_counts(dropna=False).items()}

    # Coordinates ------------------------------------------------------
    lat = pd.to_numeric(df["Latitude"], errors="coerce").to_numpy(dtype=np.float64)
    lon = pd.to_numeric(df["Longitude"], errors="coerce").to_numpy(dtype=np.float64)
    coord = {
        "n_missing_latitude": int(np.isnan(lat).sum()),
        "n_missing_longitude": int(np.isnan(lon).sum()),
        "latitude_min": float(np.nanmin(lat)), "latitude_max": float(np.nanmax(lat)),
        "longitude_min": float(np.nanmin(lon)), "longitude_max": float(np.nanmax(lon)),
        "n_outside_india_bbox": int(((lat < 6) | (lat > 38) | (lon < 68) | (lon > 98)).sum()),
        "n_zero_coords": int(((lat == 0) & (lon == 0)).sum()),
        "bbox_definition": "lat [6,38], lon [68,98] (India incl. offshore margin)",
    }

    # Duplicates -------------------------------------------------------
    id_cols = [c for c in df.columns if c not in ("source_row", "source_line")]
    n_exact_dup = int(df.duplicated(subset=id_cols).sum())

    code = df["Station Code"].astype("string").str.strip()
    code_counts = code.value_counts()
    shared_codes = code_counts[code_counts > 1]
    # Station-code collisions: same code, different physical identity evidence.
    work = pd.DataFrame({"code": code, "name": df["Station Name"].astype("string").str.strip().str.lower(),
                         "state": df["State"].astype("string").str.strip().str.lower(),
                         "lat": np.round(lat, 4), "lon": np.round(lon, 4)})
    per_code = work.groupby("code", observed=True).agg(
        rows=("code", "size"), distinct_names=("name", "nunique"),
        distinct_states=("state", "nunique"), distinct_lat=("lat", "nunique"),
        distinct_lon=("lon", "nunique"))
    collisions = per_code[per_code["rows"] > 1]
    station_code_collisions = {
        "n_unique_station_codes": int(code.nunique()),
        "n_codes_used_by_multiple_rows": int(len(shared_codes)),
        "n_rows_sharing_a_code_with_another_row": int(shared_codes.sum()),
        "max_rows_per_code": int(code_counts.max()),
        "n_codes_spanning_multiple_states": int((per_code["distinct_states"] > 1).sum()),
        "n_shared_codes_with_divergent_names": int((collisions["distinct_names"] > 1).sum()),
        "n_shared_codes_with_divergent_coordinates": int(
            ((collisions["distinct_lat"] > 1) | (collisions["distinct_lon"] > 1)).sum()),
        "scientific_notation_codes_rows": int(code.str.contains(r"[Ee]\+", regex=True, na=False).sum()),
    }

    # Coordinate collisions -------------------------------------------
    coord_key = pd.Series(list(zip(np.round(lat, 4), np.round(lon, 4))), index=df.index)
    cc = pd.DataFrame({"coord": coord_key, "code": code, "name": work["name"]})
    per_coord = cc.groupby("coord", observed=True).agg(
        rows=("code", "size"), codes=("code", "nunique"), names=("name", "nunique"))
    coordinate_collisions = {
        "n_unique_coordinates_4dp": int(per_coord.shape[0]),
        "n_coordinates_with_multiple_rows": int((per_coord["rows"] > 1).sum()),
        "n_coordinates_shared_by_multiple_codes": int((per_coord["codes"] > 1).sum()),
        "n_coordinates_shared_by_multiple_names": int((per_coord["names"] > 1).sum()),
        "max_rows_at_one_coordinate": int(per_coord["rows"].max()),
    }

    # Measurement value distributions ---------------------------------
    flat = values[~np.isnan(values)]
    neg = flat[flat < 0]
    zero = flat[flat == 0]
    q = np.quantile(flat, [0.001, 0.01, 0.5, 0.99, 0.999])
    extremes = {
        "n_negative": int(neg.size), "n_zero": int(zero.size),
        "min": float(flat.min()), "max": float(flat.max()),
        "quantiles": {"p0.1": float(q[0]), "p1": float(q[1]), "p50": float(q[2]),
                      "p99": float(q[3]), "p99.9": float(q[4])},
        "n_below_documented_min": int((flat < cfg.qc.documented_min_depth_m).sum()),
        "n_above_documented_max": int((flat > cfg.qc.documented_max_depth_m).sum()),
        "note": ("Negative and extreme values are investigated (see QC audit), "
                 "never silently removed at ingestion."),
    }

    # Missingness of measurement cells by state (top 10) ---------------
    miss_by_state = {}
    for st, sub in df.groupby(df["State"].astype("string"), observed=True):
        i = sub.index.to_numpy()
        cells = values[i]
        obs = int(np.count_nonzero(~np.isnan(cells)))
        miss_by_state[str(st)] = {"rows": int(len(i)), "observations": obs,
                                  "missing_rate": round(1.0 - obs / cells.size, 6)}

    audit: dict[str, Any] = {
        "dataset": {
            "name": cfg.dataset.name,
            "doi": cfg.dataset.doi,
            "license": cfg.dataset.license,
            "publisher": cfg.dataset.publisher,
            "url": cfg.dataset.url,
            "measurement_unit": cfg.dataset.measurement_unit,
            "measurement_convention": cfg.dataset.measurement_convention,
            "seasonal_cadence": cfg.dataset.seasonal_cadence,
            "primary_development_dataset": cfg.dataset.primary_development_dataset,
            "notes": cfg.dataset.notes,
        },
        "fingerprints": fingerprints(cfg),
        "schema": report.to_dict(),
        "shape": {"raw_rows": int(n_rows), "raw_columns": int(n_cols),
                  "metadata_columns": int(report.n_meta_columns),
                  "seasonal_measurement_columns": int(report.n_season_columns)},
        "measurements": {
            "non_missing_measurements": n_non_missing,
            "total_measurement_cells": int(values.size),
            "overall_missing_rate": round(1.0 - n_non_missing / values.size, 6),
            "missingness_by_season": by_season,
            "missingness_by_year": by_year,
            "value_distribution": extremes,
        },
        "distributions": {"agency": agency_dist, "state": state_dist,
                          "units": report.units},
        "coordinates": coord,
        "duplicates": {"exact_duplicate_rows": n_exact_dup},
        "station_code_collisions": station_code_collisions,
        "coordinate_collisions": coordinate_collisions,
        "missingness_by_state": miss_by_state,
        "period_range": {"first_period": season_cols[0], "last_period": season_cols[-1],
                         "first_year": BASE_YEAR, "last_year": years[-1],
                         "n_periods": len(season_cols)},
    }
    return audit


def audit_kaggle(cfg: Config) -> dict[str, Any] | None:
    """Independent verification of the legacy Kaggle dataset audit numbers.

    The Kaggle dataset is NOT merged with the research dataset; it is only
    fingerprinted and counted so the historical claims stay verifiable.
    """
    path = cfg.resolve(cfg.paths.raw_kaggle_csv)
    if not path.exists():
        return None
    df = pd.read_csv(path, usecols=["station_id", "datetime", "target"], dtype="str")
    target = pd.to_numeric(df["target"], errors="coerce")
    dt = pd.to_datetime(df["datetime"], errors="coerce")
    return {
        "path": str(path.relative_to(cfg.root)),
        "sha256": sha256_file(path),
        "raw_rows": int(len(df)),
        "non_missing_target_rows": int(target.notna().sum()),
        "cleaned_rows_after_dropping_missing_target": int(target.notna().sum()),
        "n_station_ids": int(df["station_id"].nunique()),
        "min_date": str(dt.min().date()) if dt.notna().any() else None,
        "max_date": str(dt.max().date()) if dt.notna().any() else None,
        "n_negative_targets": int((target < 0).sum()),
        "merged_with_research_dataset": False,
        "note": "Legacy Kaggle data retained for historical reference only; never merged.",
    }


def run_ingest(cfg: Config) -> dict[str, Any]:
    """Stage: ingest + audit.  Returns the audit dictionary (also written out)."""
    csv_path = ensure_raw_csv(cfg)
    df, report = load_raw_research(cfg, csv_path)
    audit = build_dataset_audit(cfg, df, report)
    audit["kaggle_reference_audit"] = audit_kaggle(cfg)

    out_dir = cfg.output_dir / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "dataset_audit.json", audit)
    log(f"dataset audit written: rows={audit['shape']['raw_rows']} "
        f"measurements={audit['measurements']['non_missing_measurements']}")
    return audit
