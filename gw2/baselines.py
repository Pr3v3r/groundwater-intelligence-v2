"""GW2 Task 8 — deterministic forecasting baselines and evaluation.

Baselines (no learned models — advanced ML is deferred to GW3):

1. ``persistence``               predict future depth = current depth.
2. ``seasonal_persistence``      latest historical observation *of the target
                                 season* available at the origin.
3. ``seasonal_median``           median of prior observations of the target
                                 season available at the origin.
4. ``historical_trend``          OLS trend over all observations available at
                                 the origin, extrapolated to the target
                                 period; deterministic fallback chain
                                 seasonal_median -> persistence.
5. ``train_regional_median``      state median (fallback: global median) over
                                 TRAINING-period observations of the
                                 protocol's training partition only.
                                 **Every expanding fold fits its own
                                 regional/global medians on its own
                                 permitted training observations** (GW2.5 A1)
                                 — fold predictions never read observations
                                 after that fold's training cutoff.

Every baseline uses only information available at the forecast origin; exact
target alignment comes from the manifest (never "next available observation").
Predictions are computed once for all examples; evaluation joins them with a
frozen manifest.

GW2.5 A3 — coverage: ``seasonal_persistence`` and ``seasonal_median`` are
reported three ways: on their **native support** (unchanged), on the
**common support** shared by all native baselines, and on the **full
eligible population** through an explicit persistence fallback
(``pred_seasonal_persistence_fallback`` / ``pred_seasonal_median_fallback``).
Native predictions and native coverage metrics are preserved untouched;
fallback counts are reported per protocol and horizon.
"""

from __future__ import annotations

import bisect
from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config, period_index, SEASONS
from gw2.metrics import (evaluate_prediction_frame, per_well_metrics,
                         regression_metrics, well_weighted_metrics)
from gw2.qc import statistical_flags
from gw2.utils import log, write_csv_gz, write_json

PRED_COLS = {
    "persistence": "pred_persistence",
    "seasonal_persistence": "pred_seasonal_persistence",
    "seasonal_median": "pred_seasonal_median",
    "historical_trend": "pred_historical_trend",
}
GMEDIAN_COLS = {
    "temporal": "pred_train_regional_median",
    "spatial": "pred_train_regional_median_groups",
    "spatial_block": "pred_train_regional_median_blocks",
    "spatiotemporal": "pred_train_regional_median_groups",
}
# Expanding folds each get their OWN regional/global median column, fitted on
# that fold's permitted training observations only (GW2.5 A1).
def gmedian_col(protocol: str, cfg: Config) -> str:
    """Prediction column holding the train-only regional median of ``protocol``."""
    if protocol in GMEDIAN_COLS:
        return GMEDIAN_COLS[protocol]
    # expanding folds (and any future protocol) use the uniform naming scheme
    return f"pred_train_regional_median_{protocol}"

# Full-population fallback columns (GW2.5 A3): native column -> fallback column
FALLBACK_COLS = {
    "seasonal_persistence": ("pred_seasonal_persistence",
                             "pred_seasonal_persistence_fallback"),
    "seasonal_median": ("pred_seasonal_median", "pred_seasonal_median_fallback"),
}
# Audit-provided full-coverage references (independent GW2 audit, temporal
# validation split).  They are *verified* by the evaluation stage, never used
# as an input to any metric (GW2.5 A3).
AUDIT_FULL_COVERAGE_MAE = {"h1": 1.9759, "h2": 2.2592, "h4": 1.9621}
AUDIT_REFERENCE_TOLERANCE = 1e-4


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def _seasonal_group_index(obs: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per (well, target-season): periods, values and prefix medians.

    Prefix medians are built in period order, so a lookup at origin ``p`` uses
    only observations with period <= p (origin-available information).
    """
    well = obs["well_idx"].to_numpy(np.int64)
    season = obs["season_index"].to_numpy(np.int64)
    period = obs["period_index"].to_numpy(np.int16)
    depth = obs["depth_m"].to_numpy(np.float32)
    keys = well * 4 + season

    order = np.lexsort((period, keys))
    keys, period, depth = keys[order], period[order], depth[order]
    bounds = np.flatnonzero(np.diff(keys)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(keys)]))

    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for s, e in zip(starts, ends):
        pp = period[s:e]
        vv = depth[s:e]
        acc: list[float] = []
        med = np.empty(len(vv), dtype=np.float32)
        for i, val in enumerate(vv):
            bisect.insort(acc, float(val))
            m = len(acc)
            med[i] = acc[m // 2] if m % 2 else (acc[m // 2 - 1] + acc[m // 2]) / 2.0
        out[int(keys[s])] = (pp, vv, med)
    return out


def _predict_seasonal(ex_keys: np.ndarray, origins: np.ndarray,
                      groups: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised-per-group lookup of latest same-season obs + prefix median."""
    n = len(ex_keys)
    pred_sp = np.full(n, np.nan, dtype=np.float32)
    pred_sm = np.full(n, np.nan, dtype=np.float32)
    order = np.lexsort((origins, ex_keys))
    keys_sorted = ex_keys[order]
    bounds = np.flatnonzero(np.diff(keys_sorted)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [n]))
    for s, e in zip(starts, ends):
        g = groups.get(int(keys_sorted[s]))
        if g is None:
            continue
        periods, values, med = g
        rows = order[s:e]
        j = np.searchsorted(periods, origins[rows], side="right") - 1
        ok = j >= 0
        rr = rows[ok]
        pred_sp[rr] = values[j[ok]]
        pred_sm[rr] = med[j[ok]]
    return pred_sp, pred_sm


def _trend_from_prefix(obs: pd.DataFrame, ex_well: np.ndarray, ex_origin: np.ndarray,
                       ex_target: np.ndarray, min_obs: int) -> np.ndarray:
    """OLS trend per origin using prefix sums over origin-available data."""
    well = obs["well_idx"].to_numpy(np.int64)
    x = obs["period_index"].to_numpy(np.float64)
    y = obs["depth_m"].to_numpy(np.float64)

    df = pd.DataFrame({"w": well, "x": x, "y": y, "xy": x * y, "x2": x * x})
    g = df.groupby("w", sort=False)
    sx = g["x"].cumsum().to_numpy()
    sy = g["y"].cumsum().to_numpy()
    sxy = g["xy"].cumsum().to_numpy()
    sx2 = g["x2"].cumsum().to_numpy()
    n = (g.cumcount() + 1).to_numpy().astype(np.float64)

    # lookup: (well, origin period) -> observation row
    max_key = int(well.max()) * 128 + 128 if len(well) else 128
    lookup = np.full(max_key, -1, dtype=np.int64)
    lookup[well * 128 + obs["period_index"].to_numpy(np.int64)] = np.arange(len(well))
    row = lookup[ex_well * 128 + ex_origin]

    pred = np.full(len(ex_well), np.nan, dtype=np.float64)
    ok = row >= 0
    idx = np.where(ok, row, 0)
    n_v, sx_v, sy_v, sxy_v, sx2_v = n[idx], sx[idx], sy[idx], sxy[idx], sx2[idx]
    denom = n_v * sx2_v - sx_v * sx_v
    valid = ok & (n_v >= min_obs) & (denom != 0)
    slope = np.where(valid, (n_v * sxy_v - sx_v * sy_v) / np.where(valid, denom, 1.0), 0.0)
    intercept = np.where(valid, (sy_v - slope * sx_v) / n_v, 0.0)
    pred[valid] = intercept[valid] + slope[valid] * ex_target[valid].astype(np.float64)
    return pred.astype(np.float32)


def compute_predictions(cfg: Config, obs: pd.DataFrame, examples: pd.DataFrame,
                        parts: dict[str, Any]) -> pd.DataFrame:
    """Compute every baseline prediction for every example (deterministic)."""
    obs = obs.sort_values(["well_idx", "period_index"], kind="mergesort").reset_index(drop=True)

    out = pd.DataFrame({"example_id": examples["example_id"].to_numpy()})
    out["pred_persistence"] = examples["depth_current"].to_numpy(dtype=np.float32)

    # --- seasonal baselines --------------------------------------------
    groups = _seasonal_group_index(obs)
    ex_keys = (examples["well_idx"].to_numpy(np.int64) * 4
               + examples["target_season_index"].to_numpy(np.int64))
    origins = examples["origin_period"].to_numpy(np.int64)
    pred_sp, pred_sm = _predict_seasonal(ex_keys, origins, groups)
    out["pred_seasonal_persistence"] = pred_sp
    out["pred_seasonal_median"] = pred_sm

    # --- GW2.5 A3: explicit persistence fallback for full coverage -------
    # Native columns above are untouched; the *_fallback columns keep the
    # native value where it exists and substitute the persistence prediction
    # (always available: current depth at the origin) where it does not.
    persistence = out["pred_persistence"].to_numpy(dtype=np.float32)
    out["pred_seasonal_persistence_fallback"] = np.where(
        np.isnan(pred_sp), persistence, pred_sp).astype(np.float32)
    out["pred_seasonal_median_fallback"] = np.where(
        np.isnan(pred_sm), persistence, pred_sm).astype(np.float32)
    out.attrs["seasonal_fallback_counts"] = {
        "seasonal_persistence": int(np.isnan(pred_sp).sum()),
        "seasonal_median": int(np.isnan(pred_sm).sum()),
    }

    # --- historical trend (fallback: seasonal median -> persistence) ----
    trend = _trend_from_prefix(obs, examples["well_idx"].to_numpy(np.int64),
                               origins, examples["target_period"].to_numpy(np.int64),
                               cfg.baselines.trend_min_obs)
    need_fallback = np.isnan(trend)
    n_trend_fallback = int(need_fallback.sum())
    use_seasonal = need_fallback & ~np.isnan(pred_sm)
    n_seasonal_fallback = int(use_seasonal.sum())
    trend[need_fallback] = pred_sm[need_fallback]     # NaN stays NaN if no seasonal info
    still = np.isnan(trend)
    n_persistence_fallback = int(still.sum())
    trend[still] = out["pred_persistence"].to_numpy(np.float32)[still]
    out["pred_historical_trend"] = trend
    out.attrs["trend_fallbacks"] = {
        "to_seasonal_median": n_seasonal_fallback,
        "to_persistence": n_persistence_fallback,
        "n_trend_unavailable": n_trend_fallback,
    }

    # --- training-only regional medians (per protocol partition) --------
    train_wells = set(obs.loc[obs["period_index"] <= cfg.train_cutoff_period,
                              "canonical_well_id"].astype(str).unique())
    well_str = obs["canonical_well_id"].astype(str).to_numpy()
    # pandas .isin(set) hashes the keys: ~0.02 s where np.isin on an object
    # array of strings needs >5 min on this dataset (GW2.5 perf fix; identical
    # result — see tests/test_hardening.py::test_well_membership_masks_are_fast)
    is_train_well = obs["canonical_well_id"].isin(train_wells).to_numpy()

    group_part = parts["group_partition"]
    block_of = parts["well_block"]
    block_part = parts["block_partition"]
    obs_group = obs["leakage_group"].astype(str).to_numpy()
    in_train_group = np.array([group_part.get(g) == "train" for g in obs_group], dtype=bool)
    in_train_block = np.array(
        [block_part.get(block_of.get(w, "")) == "train" for w in well_str], dtype=bool)

    variants = {
        "pred_train_regional_median": is_train_well & (obs["period_index"].to_numpy()
                                                       <= cfg.train_cutoff_period),
        "pred_train_regional_median_groups": in_train_group & (obs["period_index"].to_numpy()
                                                               <= cfg.train_cutoff_period),
        "pred_train_regional_median_blocks": in_train_block & (obs["period_index"].to_numpy()
                                                               <= cfg.train_cutoff_period),
    }
    # --- GW2.5 A1: one regional/global median fit per expanding fold ----
    # Each fold fits on ITS OWN permitted training observations (periods at
    # or before that fold's training cutoff), so perturbing observations
    # after an earlier fold's cutoff cannot change that fold's predictions.
    period_arr = obs["period_index"].to_numpy()
    for fold in cfg.splits.folds:
        fold_cutoff = period_index(int(fold["train_max_year"]), SEASONS[-1])
        fold_wells = set(obs.loc[period_arr <= fold_cutoff, "canonical_well_id"]
                         .astype(str).unique())
        fold_mask = (obs["canonical_well_id"].isin(fold_wells).to_numpy()
                     & (period_arr <= fold_cutoff))
        variants[gmedian_col(f"fold_{fold['name']}", cfg)] = fold_mask

    ex_state = examples["state"].astype("string").fillna("__MISSING__")
    for col, mask in variants.items():
        state_med, global_med = _train_regional_medians_masked(obs, mask)
        pred = ex_state.map(state_med).astype(np.float32)
        pred = pred.fillna(np.float32(global_med))
        out[col] = pred.to_numpy(dtype=np.float32)

    out.attrs["regional_median_fits"] = {
        col: {"n_training_observations": int(mask.sum())} for col, mask in variants.items()}

    log(f"baselines: {len(out)} example predictions "
        f"(trend unavailable: {n_trend_fallback} -> seasonal median: {n_seasonal_fallback}, "
        f"-> persistence: {n_persistence_fallback})")
    return out


def _train_regional_medians_masked(obs: pd.DataFrame, mask: np.ndarray
                                   ) -> tuple[pd.Series, float]:
    sub = obs.loc[mask]
    if sub.empty:
        return pd.Series(dtype=np.float32), float("nan")
    state_med = sub.groupby("state", observed=True)["depth_m"].median()
    return state_med, float(sub["depth_m"].median())


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _join_for_evaluation(manifest: pd.DataFrame, examples: pd.DataFrame,
                         predictions: pd.DataFrame) -> pd.DataFrame:
    need = ["example_id", "target_depth", "change_target", "n_hist_obs", "depth_current"]
    ex = examples[need]
    j = manifest.merge(ex, on="example_id", how="left", validate="many_to_one")
    j = j.merge(predictions, on="example_id", how="left", validate="one_to_one")
    if j["target_depth"].isna().any():
        raise ValueError("manifest examples missing targets after join")
    return j


def subgroup_metrics(df: pd.DataFrame, pred_cols: dict[str, str],
                     thresholds: dict[str, Any],
                     qc_clean: pd.Series | None = None) -> pd.DataFrame:
    """Addendum #4/#5: subgroup evaluation with train-fitted/documented cuts.

    ``qc_clean`` (optional) is the scope-aware QC-clean mask for this
    protocol (physical + origin-safe history + that protocol's own
    statistical fit); it defaults to the manifest's protocol-independent
    ``qc_clean_example`` annotation.  It only ever *labels* a sensitivity
    subgroup — the primary population stays complete.
    """
    rows: list[dict[str, Any]] = []

    dims: list[tuple[str, pd.Series]] = []
    thr = thresholds.get("large_decline_threshold_m")
    if thr is not None and np.isfinite(thr):
        dims.append(("large_decline_vs_threshold",
                     pd.Series(np.where(df["change_target"] >= thr,
                                        "large_decline", "below_threshold"),
                               index=df.index)))
    sparse_max = int(thresholds.get("sparse_history_max_obs", 4))
    dims.append(("historical_coverage",
                 pd.Series(np.where(df["n_hist_obs"] < sparse_max,
                                    "sparse_history", "adequate_history"), index=df.index)))
    # GW2.5 A6: the observation at the origin is always available — an
    # example without *prior* history is simply a no-prior-history example,
    # not a prediction at an unmonitored location.
    dims.append(("history_availability_at_origin",
                 pd.Series(np.where(df["has_history"].fillna(False).astype(bool),
                                    "with_history", "no_prior_history"), index=df.index)))
    # qc_population partitions the (complete eligible) evaluation population
    # into the QC-clean sensitivity subset and the flagged remainder; the
    # complete eligible population itself is the overall (unsplit) metrics.
    clean_mask = (qc_clean if qc_clean is not None
                  else df["qc_clean_example"]).fillna(False).astype(bool)
    dims.append(("qc_population",
                 pd.Series(np.where(clean_mask,
                                    "qc_clean_sensitivity", "qc_flagged_remainder"),
                           index=df.index)))
    for col in ("target_season", "state", "agency"):
        dims.append((col, df[col].astype("string").fillna("__MISSING__")))

    for dim_name, dim_series in dims:
        for value, sub in df.groupby(dim_series, observed=True):
            for bname, pcol in pred_cols.items():
                ok = sub[pcol].notna()
                s = sub.loc[ok]
                if s.empty:
                    continue
                m = regression_metrics(s["target_depth"].to_numpy(),
                                       s[pcol].to_numpy())
                wm = well_weighted_metrics(s, "target_depth", pcol)
                rows.append({
                    "subgroup_dimension": dim_name, "subgroup_value": str(value),
                    "baseline": bname, "n_examples": m["n"], "n_wells": wm["n_wells"],
                    "mae": m["mae"], "rmse": m["rmse"], "median_ae": m["median_ae"],
                    "r2": m["r2"], "mean_signed_error": m["mean_signed_error"],
                    "mae_well_weighted": wm["mae_well_weighted"],
                    "rmse_well_weighted": wm["rmse_well_weighted"],
                })
    return pd.DataFrame(rows)


def scope_qc_clean(joined: pd.DataFrame, qc_fit: dict[str, Any] | None,
                   cfg: Config) -> pd.Series:
    """Scope-aware QC-clean mask for one protocol's evaluation population.

    = manifest annotation (documented physical + origin-safe per-well flags
    at origin AND target) AND this protocol's own training-fitted statistical
    rules applied at the origin and at the target.  When no scope fit is
    supplied (hermetic unit tests) the manifest annotation alone is used.
    """
    base = joined["qc_clean_example"].fillna(False).astype(bool)
    if qc_fit is None:
        return base
    stat_origin = np.asarray(statistical_flags(
        joined["depth_current"].to_numpy(dtype=np.float64),
        joined["canonical_well_id"].to_numpy(), qc_fit, cfg), dtype=bool)
    stat_target = np.asarray(statistical_flags(
        joined["target_depth"].to_numpy(dtype=np.float64),
        joined["canonical_well_id"].to_numpy(), qc_fit, cfg), dtype=bool)
    return pd.Series(base.to_numpy() & stat_origin & stat_target, index=joined.index)


def evaluate_split(cfg: Config, joined: pd.DataFrame, pred_cols: dict[str, str],
                   thresholds: dict[str, Any],
                   qc_fit: dict[str, Any] | None = None
                   ) -> tuple[dict[str, Any], pd.DataFrame,
                              pd.DataFrame, pd.DataFrame]:
    """Metrics for one (protocol, split): pooled + well-weighted + subgroups."""
    qc_clean = scope_qc_clean(joined, qc_fit, cfg)

    overall: dict[str, Any] = {}
    for horizon, sub in joined.groupby("horizon", observed=True):
        entry = evaluate_prediction_frame(sub, pred_cols)
        # GW2.5 A3 — full-population fallback views for the seasonal baselines
        fb_entry: dict[str, Any] = {}
        for name, (native_col, fb_col) in FALLBACK_COLS.items():
            n_fallback = int(sub[native_col].isna().sum())
            fb_entry[name] = {
                "n_predicted": int(len(sub)),
                "n_fallback_used": n_fallback,
                "coverage": float(len(sub) / len(sub)) if len(sub) else float("nan"),
                "fallback_rule": "persistence (current depth at origin) where the "
                                 "native seasonal prediction is unavailable",
                "native_n_predicted": int(sub[native_col].notna().sum()),
                "metrics_observation_weighted": regression_metrics(
                    sub["target_depth"].to_numpy(), sub[fb_col].to_numpy()),
                "metrics_well_weighted": well_weighted_metrics(sub, "target_depth", fb_col),
            }
        entry["full_population_fallback"] = fb_entry
        overall[f"h{int(horizon)}"] = entry

    # state-level and season-level errors (observation-weighted)
    rows = []
    for (dim, value), sub in [(("state", v), g) for v, g in joined.groupby("state", observed=True)] \
            + [(("target_season", v), g) for v, g in
               joined.groupby("target_season", observed=True)]:
        for bname, pcol in pred_cols.items():
            ok = sub[pcol].notna()
            s = sub.loc[ok]
            if s.empty:
                continue
            m = regression_metrics(s["target_depth"].to_numpy(), s[pcol].to_numpy())
            rows.append({"dimension": dim, "value": str(value), "baseline": bname,
                         "n_examples": m["n"], "mae": m["mae"], "rmse": m["rmse"],
                         "median_ae": m["median_ae"], "r2": m["r2"],
                         "mean_signed_error": m["mean_signed_error"]})
    state_season = pd.DataFrame(rows)

    # per-well MAE
    pw_frames = []
    for horizon, sub in joined.groupby("horizon", observed=True):
        for bname, pcol in pred_cols.items():
            pw = per_well_metrics(sub, "target_depth", pcol)
            if not pw.empty:
                pw.insert(0, "baseline", bname)
                pw.insert(0, "horizon", int(horizon))
                pw_frames.append(pw)
    per_well = pd.concat(pw_frames, ignore_index=True) if pw_frames else pd.DataFrame()

    subgroups = subgroup_metrics(joined, pred_cols, thresholds, qc_clean=qc_clean)
    return overall, state_season, per_well, subgroups


def run_evaluation(cfg: Config, examples: pd.DataFrame, predictions: pd.DataFrame,
                   manifests: dict[str, pd.DataFrame], artifacts: dict[str, Any],
                   qc_fits: dict[str, Any] | None = None,
                   final: bool = False) -> dict[str, Any]:
    """Stage: evaluation.

    Development run (``final=False``) evaluates validation splits (and the
    expanding-window folds).  ``final=True`` performs the single locked test
    evaluation; its output file is written once and guarded.

    ``qc_fits`` maps protocol/fold name -> statistical QC fit for that scope
    (fitted on that scope's training partition only; GW2.5 A2).
    """
    out = cfg.output_dir / "baselines"
    out.mkdir(parents=True, exist_ok=True)

    if final:
        lock_path = out / "final_test_lock.json"
        if lock_path.exists():
            raise RuntimeError(
                "Final test evaluation already executed and locked. Refusing to "
                "re-inspect test results (GW2 restriction: no repeated test inspection). "
                "Delete the lock only with explicit human approval.")
    all_pred_cols = dict(PRED_COLS)
    qc_fits = qc_fits or {}

    report: dict[str, Any] = {"final": final, "protocols": {},
                              "fallback_accounting": {}}

    eval_specs: list[tuple[str, str]] = []
    for protocol in cfg.splits.protocols:
        eval_specs.append((protocol, "val" if not final else "test"))
    if not final:
        for fold in cfg.splits.folds:
            eval_specs.append((f"fold_{fold['name']}", "val"))

    reference_check: dict[str, Any] = {
        "reference": AUDIT_FULL_COVERAGE_MAE,
        "tolerance_m": AUDIT_REFERENCE_TOLERANCE,
        "provenance": "independent GW2 audit: full-coverage (persistence-fallback) "
                      "seasonal_persistence MAE on the temporal validation split",
        "note": "references are verification targets only; every metric below is "
                "computed from the corrected pipeline outputs, never copied",
        "population": "temporal|val",
        "by_horizon": {},
    }

    for protocol, split in eval_specs:
        man = manifests[protocol]
        sub_man = man[man["split"] == split]
        if sub_man.empty:
            continue
        joined = _join_for_evaluation(sub_man, examples, predictions)

        # protocol-specific training-only regional median column (each
        # expanding fold has its own — GW2.5 A1)
        pred_cols = dict(all_pred_cols)
        gcol = gmedian_col(protocol, cfg)
        pred_cols["train_regional_median"] = gcol

        # thresholds fitted on THIS protocol's/fold's training split only
        thresholds = (artifacts.get(protocol) or {}).get("thresholds", {})
        qc_fit = qc_fits.get(protocol)

        overall, state_season, per_well, subgroups = evaluate_split(
            cfg, joined, pred_cols, thresholds, qc_fit=qc_fit)

        key = f"{protocol}|{split}"
        report["protocols"][key] = {
            "n_eligible_examples": int(len(joined)),
            "n_wells": int(joined["canonical_well_id"].nunique()),
            "blind_examples": int(joined["blind"].sum()) if "blind" in joined else 0,
            "metrics_by_horizon": overall,
            "thresholds_used": thresholds,
            "qc_scope": {
                "statistical_fit": protocol if qc_fit is not None else None,
                "fit_fitted_on": (qc_fit or {}).get("rules", {}).get("fitted_on"),
                "n_statistical_rules": (qc_fit or {}).get("rules", {}).get(
                    "n_wells_with_robust_rule"),
                "annotation": "qc_clean_example (physical + origin-safe per-well, "
                              "origin AND target)",
            },
            "population": "complete eligible evaluation population "
                          "(identity-quarantined records excluded upstream)",
        }
        report["fallback_accounting"][key] = {
            h: {name: v["n_fallback_used"]
                for name, v in entry["full_population_fallback"].items()}
            for h, entry in overall.items()
        }

        # GW2.5 A3: verify the audit's full-coverage references (temporal val)
        if protocol == "temporal" and split == "val":
            for h, entry in overall.items():
                got = entry["full_population_fallback"]["seasonal_persistence"][
                    "metrics_observation_weighted"]["mae"]
                exp = AUDIT_FULL_COVERAGE_MAE.get(h)
                reference_check["by_horizon"][h] = {
                    "computed_full_coverage_mae": got,
                    "audit_reference_mae": exp,
                    "abs_difference": (abs(got - exp) if exp is not None else None),
                    "within_tolerance": bool(exp is not None
                                             and abs(got - exp) <= AUDIT_REFERENCE_TOLERANCE),
                }

        write_csv_gz(joined[["example_id", "canonical_well_id", "horizon", "state", "agency",
                             "target_season", "target_depth", "change_target"]
                            + list(pred_cols.values())
                            + [FALLBACK_COLS[n][1] for n in FALLBACK_COLS]],
                     out / f"raw_predictions_{protocol}_{split}.csv.gz")
        state_season.to_csv(out / f"state_season_metrics_{protocol}_{split}.csv", index=False)
        per_well.to_csv(out / f"per_well_mae_{protocol}_{split}.csv.gz",
                        index=False, compression="gzip")
        subgroups.to_csv(out / f"subgroup_metrics_{protocol}_{split}.csv", index=False)

    if final:
        write_json(out / "final_test_metrics.json", report)
        write_json(out / "final_test_lock.json", {
            "note": "Single locked test evaluation. Do not re-run during development.",
            "n_protocol_evaluations": len(report["protocols"]),
        })
        log(f"final test evaluation locked: {len(report['protocols'])} protocol/split reports")
    else:
        write_json(out / "development_metrics.json", report)
        reference_check["all_within_tolerance"] = all(
            v.get("within_tolerance", False) for v in reference_check["by_horizon"].values())
        write_json(out / "coverage_reference_check.json", reference_check)
        log(f"development evaluation: {len(report['protocols'])} protocol/split reports "
            "(validation + folds); coverage reference check "
            f"all_within_tolerance={reference_check['all_within_tolerance']}")
    return report
