"""GW2.5 quality control — four strictly separated QC scopes.

Nothing is ever silently removed: QC only *labels* observations and examples.

Scope separation (GW2.5 A2)
---------------------------
1. **Structural validation** — schema, units, period bounds, coordinate
   validity, finiteness.  Failures are errors, not filters.
2. **Physical flags** — documented, per-observation, *no fitting at all*:
   negative depths, zero depths and values beyond the documented
   investigation bounds.  They are identical for every protocol and fold.
3. **Origin-safe per-well historical QC** — a robust deviation from the
   *prefix* median/MAD of that same well, computed with observations at
   periods <= the observation's own period only.  It never reads the
   observation's future, never reads other wells, and is therefore identical
   for every protocol/fold (no shared cross-well thresholds).
4. **Protocol/fold-specific training-fitted statistical QC** — global
   quantile bounds + per-well robust z-scores fitted on **that protocol's
   training partition only** (spatial protocols never see their held-out
   validation/test wells; folds never see observations after their own
   training cutoff).  Fitted in the *splits* stage (partitions are known
   there) via :func:`fit_statistical_rules`; the fit metadata is written to
   ``outputs/audit/qc_protocol_rules.json``.
5. **Target-side evaluation-only QC** — target-period flags exist only to
   label the sensitivity population (``qc_clean_example``); they are never
   model features and are never available at forecast time.

The researchers' retrospective full-history filtering (the QC'd subsets in
the archive's ``Output/`` folder) is deliberately NOT applied to the primary
forecasting dataset.  A quality-filtered sensitivity population is defined
separately and must always be labelled as such; the complete eligible
population remains the headline population.
"""

from __future__ import annotations

import bisect
from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config
from gw2.utils import log, write_csv_gz, write_json

# --- flag families (explicit scope) ----------------------------------------
PHYSICAL_FLAG_COLS: tuple[str, ...] = (
    "flag_above_documented_max",
    "flag_below_documented_min",
    "flag_negative",
    "flag_zero",
)
WELL_HISTORY_FLAG_COL = "flag_well_history_outlier"
# Protocol-independent flags carried on every example (origin + target side).
BASE_FLAG_COLS: tuple[str, ...] = PHYSICAL_FLAG_COLS + (WELL_HISTORY_FLAG_COL,)


class QCError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Scope 2 — documented physical flags (no fitting)
# ---------------------------------------------------------------------------
def physical_flags(depth: np.ndarray, cfg: Config) -> dict[str, np.ndarray]:
    """Documented physical validity flags (flag-only, never a removal)."""
    d = np.asarray(depth, dtype=np.float64)
    return {
        "flag_negative": d < 0,
        "flag_zero": d == 0,
        "flag_below_documented_min": d < cfg.qc.documented_min_depth_m,
        "flag_above_documented_max": d > cfg.qc.documented_max_depth_m,
    }


# ---------------------------------------------------------------------------
# Scope 3 — origin-safe per-well historical QC (prefix statistics only)
# ---------------------------------------------------------------------------
def _prefix_robust_flags(values: np.ndarray, min_obs: int, z_threshold: float
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prefix (expanding) median / MAD flags for one well's ordered series.

    For position ``i`` only ``values[0..i]`` are read, so the flag at period
    ``p`` can never depend on an observation after ``p``.  The deviation at
    ``i`` is measured against the prefix median at ``i``; the scale is the
    median of those prefix deviations.
    """
    n = len(values)
    flag = np.zeros(n, dtype=bool)
    med = np.full(n, np.nan, dtype=np.float64)
    mad = np.full(n, np.nan, dtype=np.float64)
    acc: list[float] = []       # sorted prefix values
    dev: list[float] = []       # sorted prefix deviations
    for i in range(n):
        v = float(values[i])
        bisect.insort(acc, v)
        m = i + 1
        mid = m // 2
        m_v = acc[mid] if m % 2 else (acc[mid - 1] + acc[mid]) / 2.0
        med[i] = m_v
        bisect.insort(dev, abs(v - m_v))
        mid_d = m // 2
        mad[i] = dev[mid_d] if m % 2 else (dev[mid_d - 1] + dev[mid_d]) / 2.0
        if m >= min_obs and mad[i] > 0:
            flag[i] = (abs(v - med[i]) / mad[i]) > z_threshold
    return flag, med, mad


def well_history_flags(obs: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Origin-safe per-well historical outlier flags for every observation."""
    out = obs[["canonical_well_id", "period_index", "depth_m"]].copy()
    if "well_idx" in obs.columns:
        out["well_idx"] = obs["well_idx"].to_numpy()

    well = obs["well_idx"].to_numpy(np.int64)
    period = obs["period_index"].to_numpy(np.int64)
    depth = obs["depth_m"].to_numpy(np.float64)

    # group each well's observations in period order, compute prefix flags on
    # that ordered slice, then scatter back to the original row order
    order = np.lexsort((period, well))
    w_sorted = well[order]
    d_sorted = depth[order]
    starts = np.flatnonzero(np.concatenate(([True], w_sorted[1:] != w_sorted[:-1])))
    ends = np.concatenate((starts[1:], [len(obs)]))
    flags_sorted = np.zeros(len(obs), dtype=bool)
    for a, b in zip(starts, ends):
        f, _, _ = _prefix_robust_flags(d_sorted[a:b],
                                       cfg.qc.min_train_obs_for_well_z,
                                       cfg.qc.robust_z_threshold)
        flags_sorted[a:b] = f
    flags = np.zeros(len(obs), dtype=bool)
    flags[order] = flags_sorted
    out[WELL_HISTORY_FLAG_COL] = flags
    return out


# ---------------------------------------------------------------------------
# Scope 4 — protocol/fold-specific training-fitted statistical QC
# ---------------------------------------------------------------------------
def fit_statistical_rules(obs: pd.DataFrame, cfg: Config, mask: np.ndarray,
                          scope: str) -> dict[str, Any]:
    """Fit statistical QC rules on ``obs[mask]`` only.

    ``mask`` selects the *training* observations of one protocol/fold:
    spatial protocols mask out every held-out leakage group / block, folds
    mask out every observation after their own training cutoff.  Perturbing
    any observation outside ``mask`` cannot change the returned fit.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(obs),):
        raise QCError(f"statistical QC mask shape {mask.shape} != ({len(obs)},)")
    train_obs = obs.loc[mask, ["canonical_well_id", "depth_m"]].copy()
    if train_obs.empty:
        raise QCError(f"No training observations for QC scope '{scope}'.")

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
        "scope": scope,
        "fitted_on": f"{int(mask.sum())} training observations of scope '{scope}'",
        "n_train_observations": int(len(train_obs)),
        "global_quantile_low": lo,
        "global_quantile_high": hi,
        "global_quantile_probs": [cfg.qc.extreme_quantile_low,
                                  cfg.qc.extreme_quantile_high],
        "robust_z_threshold": cfg.qc.robust_z_threshold,
        "min_train_obs_for_well_z": cfg.qc.min_train_obs_for_well_z,
        "n_wells_with_robust_rule": int(len(med)),
        "held_out_wells_excluded": True,
        "note": ("Scope-local fit: observations outside this scope "
                 "(other partitions / later periods) never influence these "
                 "thresholds."),
    }
    return {"rules": rules, "_well_median": med, "_well_mad": mad}


def statistical_flags(depth: np.ndarray, well_ids: np.ndarray, fit: dict[str, Any],
                      cfg: Config) -> pd.Series:
    """Boolean *clean* mask (True = no statistical flag) for aligned arrays."""
    d = np.asarray(depth, dtype=np.float64)
    rules = fit["rules"]
    extreme = ((d < rules["global_quantile_low"]) |
               (d > rules["global_quantile_high"]))
    wells = pd.Series(np.asarray(well_ids), dtype="object")
    med = wells.map(fit["_well_median"]).to_numpy(dtype=np.float64)
    mad = wells.map(fit["_well_mad"]).to_numpy(dtype=np.float64)
    has_rule = np.isfinite(med) & np.isfinite(mad) & (mad > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(has_rule, np.abs(d - med) / np.where(has_rule, mad, 1.0),
                     np.nan)
    outlier = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0) > cfg.qc.robust_z_threshold
    return ~(extreme | outlier)


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------
def run_qc(cfg: Config, obs: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Stage: quality control. Writes flags + audit; removes nothing.

    Returns ``(audit, flags)`` — flags carry the protocol-independent flag
    families (physical + origin-safe per-well history) that label the
    sensitivity population on examples.  Protocol/fold statistical fits are
    produced later (splits stage) once partitions exist.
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

    # ---- scope 2: documented physical flags (no fitting) ---------------
    out = obs[["canonical_well_id", "period_index", "depth_m"]].copy()
    if "well_idx" in obs.columns:
        out["well_idx"] = obs["well_idx"].to_numpy()
    phys = physical_flags(obs["depth_m"].to_numpy(dtype=np.float64), cfg)
    for col, vals in phys.items():
        out[col] = vals

    # ---- scope 3: origin-safe per-well historical flags ----------------
    hist = well_history_flags(obs, cfg)
    out[WELL_HISTORY_FLAG_COL] = hist[WELL_HISTORY_FLAG_COL].to_numpy()

    flag_cols = sorted(c for c in out.columns if c.startswith("flag_"))
    out["qc_clean"] = ~out[flag_cols].any(axis=1)
    mask_bits = np.zeros(len(out), dtype=np.uint8)
    for i, c in enumerate(flag_cols):
        mask_bits |= out[c].to_numpy(dtype=bool).astype(np.uint8) << i
    out["qc_flag_mask"] = mask_bits
    out.attrs["flag_columns"] = flag_cols
    out.attrs["flag_scopes"] = {
        **{c: "physical (per observation, no fitting)" for c in PHYSICAL_FLAG_COLS},
        WELL_HISTORY_FLAG_COL: "origin-safe per-well historical (prefix statistics)",
    }

    out_dir = cfg.output_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_gz(out, out_dir / "qc_flags.csv.gz")

    # ---- audit ---------------------------------------------------------
    joined = obs[["canonical_well_id", "state", "year", "season",
                  "period_index", "depth_m"]].join(
        out.set_index(["canonical_well_id", "period_index"])[flag_cols + ["qc_clean"]],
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
            "2_physical": {
                "policy": "flag-only; no automatic removal of negative/zero/extreme values",
                "scope": "per observation; identical for every protocol and fold; no fitting",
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
            "3_origin_safe_per_well_historical": {
                "policy": "flag-only",
                "rule": ("deviation of the observation from its own well's prefix "
                         "median, scaled by the prefix median absolute deviation; "
                         f"min observations = {cfg.qc.min_train_obs_for_well_z}, "
                         f"robust z threshold = {cfg.qc.robust_z_threshold}"),
                "scope": ("per well, prefix statistics only: the flag at period p "
                          "reads observations of that well at periods <= p and "
                          "nothing else (no cross-well thresholds, no future data)"),
                "n_flagged": int(joined[WELL_HISTORY_FLAG_COL].sum()),
                "n_wells_with_flag": int(
                    joined.loc[joined[WELL_HISTORY_FLAG_COL], "canonical_well_id"].nunique()),
                "invariant": ("changing an observation after period p can never "
                              "change the flag at period p (tested)"),
            },
            "4_protocol_training_fitted_statistical": {
                "policy": "flag-only; fitted per protocol and per fold",
                "fit_location": "splits stage -> outputs/audit/qc_protocol_rules.json",
                "scopes": ["temporal", "spatial", "spatial_block", "spatiotemporal",
                           "fold_fold1", "fold_fold2", "fold_fold3"],
                "rule": ("global quantile bounds + per-well robust z-scores computed "
                         "only from that scope's training observations"),
                "exclusions": (
                    "spatial protocols never fit on their held-out validation/test "
                    "leakage groups or blocks; folds never fit on observations after "
                    "their own training cutoff"),
                "shared_thresholds_across_scopes": False,
            },
            "5_target_side_evaluation_only": {
                "policy": "target-period flags exist only to label the sensitivity "
                          "population (qc_clean_example); never model features",
                "note": ("target-side well history may extend beyond the forecast "
                         "origin by construction; that is why it is evaluation-only "
                         "and never an input"),
            },
            "6_feature_eligibility": {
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
            "separately in the identity stage. The QC-clean sensitivity population "
            "(protocol-independent physical + origin-safe flags at origin AND "
            "target, optionally combined with the scope's statistical flags at "
            "evaluation time) must always be reported separately from the complete "
            "eligible evaluation population."
        ),
        "researchers_filtering_not_applied": (
            "The archive's retrospective Output/ filtered subsets were not used; "
            "primary data = raw research CSV."
        ),
    }

    write_json(cfg.output_dir / "audit" / "qc_audit.json", audit)
    log(f"qc: {len(joined)} observations, clean={audit['n_qc_clean_observations']}, "
        f"negative={audit['layers']['2_physical']['n_negative']}, "
        f"zero={audit['layers']['2_physical']['n_zero']}, "
        f"well-history flagged={audit['layers']['3_origin_safe_per_well_historical']['n_flagged']}")
    return audit, out


# ---------------------------------------------------------------------------
# Protocol / fold scope masks (used by the splits stage)
# ---------------------------------------------------------------------------
def statistical_scope_masks(cfg: Config, obs: pd.DataFrame,
                            parts: dict[str, Any]) -> dict[str, np.ndarray]:
    """Training-observation masks for every protocol and fold scope."""
    period = obs["period_index"].to_numpy()
    train_cutoff = cfg.train_cutoff_period
    well_str = obs["canonical_well_id"].astype(str).to_numpy()
    train_wells = set(obs.loc[period <= train_cutoff, "canonical_well_id"]
                      .astype(str).unique())
    # pandas .isin(set) instead of np.isin on strings: 0.02 s vs >5 min (GW2.5)
    is_train_well = obs["canonical_well_id"].isin(train_wells).to_numpy()

    obs_group = obs["leakage_group"].astype(str).to_numpy()
    group_part = parts["group_partition"]
    in_train_group = np.array([group_part.get(g) == "train" for g in obs_group], dtype=bool)
    block_of = parts["well_block"]
    block_part = parts["block_partition"]
    in_train_block = np.array(
        [block_part.get(block_of.get(w, "")) == "train" for w in well_str], dtype=bool)

    masks: dict[str, np.ndarray] = {
        "temporal": is_train_well & (period <= train_cutoff),
        "spatial": in_train_group & (period <= train_cutoff),
        "spatiotemporal": in_train_group & (period <= train_cutoff),
        "spatial_block": in_train_block & (period <= train_cutoff),
    }
    from gw2.config import period_index, SEASONS
    for fold in cfg.splits.folds:
        fold_cutoff = period_index(int(fold["train_max_year"]), SEASONS[-1])
        masks[f"fold_{fold['name']}"] = period <= fold_cutoff
    return masks


def fit_protocol_statistical_qc(cfg: Config, obs: pd.DataFrame,
                                parts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Fit the statistical QC rules for every protocol and fold scope."""
    masks = statistical_scope_masks(cfg, obs, parts)
    return {scope: fit_statistical_rules(obs, cfg, mask, scope)
            for scope, mask in masks.items()}
