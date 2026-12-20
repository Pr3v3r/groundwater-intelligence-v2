"""GW2 Task 5 — leakage-aware quality control.

Four strictly separated layers (nothing is silently removed):

1. **Structural validation** — schema, units, period bounds, coordinate
   validity, finiteness.  Failures are errors, not filters.
2. **Documented physical validity checks** — negative depths, zero depths and
   values beyond documented investigation bounds are *flagged* and their
   distribution investigated; they are never automatically treated as invalid
   (the dataset documents depth in metres with increasing positive depth =
   decline, but gives no per-observation validity range).
3. **Training-fitted statistical quality rules** — robust per-well z-scores
   and global quantile bounds fitted **only on training target periods**
   (period <= train cutoff).  Perturbing validation/test periods cannot change
   these thresholds (covered by tests).
4. **Historical feature eligibility** — reported, never used to exclude wells
   based on future or sparse history.

The researchers' retrospective full-history filtering (the QC'd subsets in the
archive's ``Output/`` folder) is deliberately NOT applied to the primary
forecasting dataset.  A quality-filtered sensitivity population is defined
separately and must always be labelled as such.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config
from gw2.utils import log, write_csv_gz, write_json


class QCError(RuntimeError):
    pass


def fit_train_rules(obs: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """Fit statistical QC rules on training-period observations only."""
    cutoff = cfg.train_cutoff_period
    train_obs = obs.loc[obs["period_index"] <= cutoff,
                        ["canonical_well_id", "depth_m"]].copy()
    if train_obs.empty:
        raise QCError(f"No observations at or before training cutoff (period {cutoff}).")

    depths = train_obs["depth_m"].to_numpy(dtype=np.float64)
    lo = float(np.quantile(depths, cfg.qc.extreme_quantile_low))
    hi = float(np.quantile(depths, cfg.qc.extreme_quantile_high))

    grp = train_obs.groupby("canonical_well_id", observed=True)["depth_m"]
    med = grp.median()
    n_train = grp.size()

    train_obs["_median"] = train_obs["canonical_well_id"].map(med)
    train_obs["_dev"] = (train_obs["depth_m"] - train_obs["_median"]).abs()
    mad = train_obs.groupby("canonical_well_id", observed=True)["_dev"].median()

    valid = (n_train >= cfg.qc.min_train_obs_for_well_z) & (mad > 0)
    med, mad = med[valid], mad[valid]

    rules = {
        "fitted_on": f"observations with period_index <= {cutoff} "
                     f"(target periods through {cfg.qc.train_max_year})",
        "n_train_observations": int(len(train_obs)),
        "global_quantile_low": lo,
        "global_quantile_high": hi,
        "global_quantile_probs": [cfg.qc.extreme_quantile_low, cfg.qc.extreme_quantile_high],
        "robust_z_threshold": cfg.qc.robust_z_threshold,
        "min_train_obs_for_well_z": cfg.qc.min_train_obs_for_well_z,
        "n_wells_with_robust_rule": int(len(med)),
        "documented_bounds_flag_only": {
            "min_depth_m": cfg.qc.documented_min_depth_m,
            "max_depth_m": cfg.qc.documented_max_depth_m,
        },
        "note": "Rules are fitted on training periods only; validation/test "
                "periods never influence thresholds.",
    }
    return {"rules": rules, "_well_median": med, "_well_mad": mad}


def apply_flags(obs: pd.DataFrame, fit: dict[str, Any], cfg: Config) -> pd.DataFrame:
    """Attach QC flags to every observation (flags never delete rows)."""
    rules = fit["rules"]
    out = obs[["canonical_well_id", "period_index", "depth_m"]].copy()
    if "well_idx" in obs.columns:
        out["well_idx"] = obs["well_idx"].to_numpy()

    out["flag_negative"] = out["depth_m"] < 0
    out["flag_zero"] = out["depth_m"] == 0
    out["flag_below_documented_min"] = out["depth_m"] < cfg.qc.documented_min_depth_m
    out["flag_above_documented_max"] = out["depth_m"] > cfg.qc.documented_max_depth_m
    out["flag_extreme_train_range"] = (
        (out["depth_m"] < rules["global_quantile_low"]) |
        (out["depth_m"] > rules["global_quantile_high"]))

    med = out["canonical_well_id"].map(fit["_well_median"])
    mad = out["canonical_well_id"].map(fit["_well_mad"])
    has_rule = med.notna() & mad.notna() & (mad > 0)
    z = (out["depth_m"] - med).abs() / mad.where(has_rule)
    out["flag_well_robust_outlier"] = (z > cfg.qc.robust_z_threshold).fillna(False).astype(bool)

    flag_cols = sorted(c for c in out.columns if c.startswith("flag_"))
    out["qc_clean"] = ~out[flag_cols].any(axis=1)
    mask = np.zeros(len(out), dtype=np.uint8)
    for i, c in enumerate(flag_cols):
        mask |= out[c].to_numpy(dtype=bool).astype(np.uint8) << i
    out["qc_flag_mask"] = mask
    out.attrs["flag_columns"] = flag_cols
    return out


def run_qc(cfg: Config, obs: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Stage: quality control. Writes flags + audit; removes nothing.

    Returns ``(audit, flags)`` — flags are needed downstream to label the
    QC-clean sensitivity population on examples.
    """
    # ---- layer 1: structural re-validation on the long table -----------
    structural_errors: list[str] = []
    if not obs["period_index"].between(0, 99).all():
        structural_errors.append("period_index outside [0, 99]")
    if not np.isfinite(obs["depth_m"].to_numpy(dtype=np.float64)).all():
        structural_errors.append("non-finite depth values present")
    if obs["depth_m"].isna().any():
        structural_errors.append("NaN depths in observation table")
    lat = pd.to_numeric(obs["latitude"], errors="coerce")
    lon = pd.to_numeric(obs["longitude"], errors="coerce")
    n_bad_coords = int(((lat < 6) | (lat > 38) | (lon < 68) | (lon > 98)).sum())
    if n_bad_coords:
        structural_errors.append(f"{n_bad_coords} observations outside the India bbox")
    if structural_errors:
        raise QCError("Structural validation failed: " + "; ".join(structural_errors))

    # ---- layers 2 & 3: flags ------------------------------------------
    fit = fit_train_rules(obs, cfg)
    flags = apply_flags(obs, fit, cfg)
    flag_cols = flags.attrs["flag_columns"]

    out = cfg.output_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    write_csv_gz(flags, out / "qc_flags.csv.gz")

    # ---- audit ---------------------------------------------------------
    joined = obs[["canonical_well_id", "state", "year", "season",
                  "period_index", "depth_m"]].join(
        flags.set_index(["canonical_well_id", "period_index"])[flag_cols + ["qc_clean"]],
        on=["canonical_well_id", "period_index"])

    neg = joined[joined["flag_negative"]]
    zero = joined[joined["flag_zero"]]

    def _by_year(frame: pd.DataFrame) -> dict[str, int]:
        return {str(k): int(v) for k, v in frame.groupby("year").size().items()}

    def _top_states(frame: pd.DataFrame, n: int = 10) -> dict[str, int]:
        return {str(k): int(v) for k, v in frame["state"].value_counts().head(n).items()}

    extremes_sorted = joined.sort_values("depth_m", ascending=False).head(20)
    n_first_obs = int((obs.groupby("canonical_well_id", observed=True).cumcount() == 0).sum())

    audit: dict[str, Any] = {
        "layers": {
            "1_structural": {
                "status": "passed",
                "checks": ["seasonal period bounds [0,99]", "finite depths",
                           "coordinates within India bbox", "schema/units (ingest stage)"],
                "errors": structural_errors,
            },
            "2_documented_physical": {
                "policy": "flag-only; no automatic removal of negative/zero/extreme values",
                "documented_convention": cfg.dataset.measurement_convention,
                "n_negative": int(len(neg)),
                "n_zero": int(len(zero)),
                "n_beyond_documented_min": int(joined["flag_below_documented_min"].sum()),
                "n_beyond_documented_max": int(joined["flag_above_documented_max"].sum()),
                "negative_by_year": _by_year(neg),
                "negative_top_states": _top_states(neg),
                "negative_wells": int(neg["canonical_well_id"].nunique()),
                "zero_by_year": _by_year(zero),
                "zero_top_states": _top_states(zero),
                "zero_wells": int(zero["canonical_well_id"].nunique()),
                "investigation": (
                    "Negatives occur in a minority of wells across the whole record "
                    "and may reflect local datums, artefacts or genuine above-datum "
                    "levels; zeros cluster in specific years (protocol/instrument "
                    "changes). Neither class is automatically invalid under the "
                    "documented convention, so both remain in the primary population "
                    "and are only flagged."
                ),
                "extreme_examples_top20": extremes_sorted[
                    ["canonical_well_id", "state", "year", "season", "depth_m"]].to_dict("records"),
            },
            "3_training_fitted_statistical": fit["rules"],
            "4_feature_eligibility": {
                "policy": "wells are never excluded for future or sparse history",
                "n_observations_that_are_a_wells_first": n_first_obs,
                "note": "first observations simply carry NaN history features at that origin",
            },
        },
        "flag_counts": {c: int(joined[c].sum()) for c in flag_cols},
        "n_observations": int(len(joined)),
        "n_qc_clean_observations": int(joined["qc_clean"].sum()),
        "removal_policy": (
            "No observation is removed by QC. Identity quarantines are handled "
            "separately in the identity stage. A quality-filtered sensitivity "
            "population (qc_clean at origin AND target) must be reported separately "
            "from the complete eligible evaluation population."
        ),
        "researchers_filtering_not_applied": (
            "The archive's retrospective Output/ filtered subsets were not used; "
            "primary data = raw research CSV."
        ),
    }

    write_json(cfg.output_dir / "audit" / "qc_audit.json", audit)
    log(f"qc: {len(joined)} observations, clean={audit['n_qc_clean_observations']}, "
        f"negative={audit['layers']['2_documented_physical']['n_negative']}, "
        f"zero={audit['layers']['2_documented_physical']['n_zero']}")
    return audit, flags
