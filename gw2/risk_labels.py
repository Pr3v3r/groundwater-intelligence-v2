"""GW2.5 Part B — experimental groundwater *decline-event* risk labels.

Labels (same-season annual change, ``annual_change_m = future_depth_m -
current_depth_m``; positive = increasing depth = water-level decline):

* ``annual_decline_05m``  — annual decline >= 0.5 m
* ``annual_decline_10m``  — annual decline >= 1.0 m   (**provisional primary**)
* ``annual_decline_20m``  — annual decline >= 2.0 m

Missing outcomes stay **unknown** (never encoded as the negative class).
These are experimental physical decline-event thresholds defined for this
project — they are **not** official CGWB resource/extraction classifications
and must never be reported as such.

Stages written by :func:`run_risk`:

* ``risk_label_audit``           (B1) training-only label audit; validation is
                                 used only for the predefined robustness
                                 checks; the test splits are never inspected.
* ``classification_baselines``   (B2) development-only baselines with AP /
                                 ROC-AUC / Brier where meaningful plus
                                 thresholded precision / recall / F1 /
                                 balanced accuracy / confusion matrices, all
                                 on identical populations per scope.
* ``sustained_deterioration``    (B3) three-year same-season deterioration
                                 feasibility (cumulative change + Theil-Sen).
* ``risk_label_design``          (B4) decline vs sustained deterioration vs
                                 storage depletion vs extraction-based CGWB
                                 categories, with the no-fabricated-validation
                                 statement.
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config, period_index, SEASONS
from gw2.metrics import (average_precision, binary_classification_metrics,
                         brier_score, roc_auc)
from gw2.utils import log, write_csv_gz, write_json

ANNUAL_HORIZON = 4

# Scores that are genuine proportions in [0, 1] — the ONLY scores for which a
# Brier score (a proper score for probability forecasts) is reported.
PROBABILITY_LIKE_SCORES = ("train_prevalence", "historical_decline_frequency")

# Exclusive reasons an annual example cannot join the identical common
# population, evaluated in this exact order so the counts always reconcile
# (the first four are "this input is missing", the last is the label itself).
EXCLUSION_REASONS = ("missing_annual_outcome",
                     "missing_previous_same_season_status",
                     "missing_regression_derived_score",
                     "missing_historical_decline_frequency",
                     "missing_theil_sen_slope")

# Exact definition of every baseline score, emitted into the JSON so each
# AP / ROC-AUC number is traceable to one explicit continuous quantity.
SCORE_DEFINITIONS: dict[str, str] = {
    "train_prevalence": (
        "constant score = prevalence of the primary label in this protocol's "
        "TRAIN split (fit on train only, never on the evaluated split)"),
    "majority_class": (
        "constant hard label = 1{train prevalence >= 0.5}; no continuous score "
        "exists, so average_precision / roc_auc are undefined"),
    "previous_same_season_status": (
        "hard indicator 1{prev_same_season_change >= threshold}, where "
        "prev_same_season_change = depth(origin-4) - depth(origin-8) (the most "
        "recent completed same-season annual change; positive = deepening = "
        "decline); native only where both origin-4 and origin-8 exist"),
    "historical_decline_frequency": (
        "proportion of the well's aligned same-season annual changes ending at "
        "periods <= origin-4 that are >= 0 (depth non-decreasing = decline); a "
        "genuine [0,1] proportion, NaN until min_annual_changes_for_frequency "
        "changes exist"),
    "historical_trend_warning": (
        "hard indicator 1{theil_sen_slope > 0}, the Theil-Sen slope of the "
        "well's same-season depths over observations available at the origin "
        "(positive = deepening = decline)"),
    "regression_derived_warning": (
        "CONTINUOUS score = pred_historical_trend - depth_current (float32 "
        "inputs, float64 subtraction): the historical-trend baseline's OLS "
        "depth~period prediction extrapolated to the target period (origin+4) "
        "from the well's origin-available observations, minus the current "
        "depth at the origin — i.e. the predicted annual change in metres. "
        "average_precision and roc_auc use this raw continuous value; the "
        "hard label thresholds it at the label threshold"),
}

# Documented fallback for the complete-population view: a labeled row without
# a native score for a given baseline receives the scope's training prevalence
# as its ranking score and the training majority class as its hard label. Both
# are fit on this protocol's TRAIN split only (origin-available, never on the
# evaluated split), so the fallback is uninformative by construction;
# n_fallback_score reports exactly how many rows use it.
COMPLETE_POPULATION_FALLBACK = (
    "row without a native score -> ranking score = this scope's training "
    "prevalence, hard label = training majority class (both fit on this "
    "protocol's train split only, never on the evaluated split; "
    "uninformative by construction)")


# ---------------------------------------------------------------------------
# helpers: per-well aligned same-season series (origin-available by construction)
# ---------------------------------------------------------------------------
def aligned_annual_changes(obs: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per well: (periods q where q-4 is also observed, depth(q) - depth(q-4))."""
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    w = obs["well_idx"].to_numpy(np.int64)
    p = obs["period_index"].to_numpy(np.int64)
    d = obs["depth_m"].to_numpy(np.float64)
    order = np.argsort(w, kind="stable")
    w, p, d = w[order], p[order], d[order]
    starts = np.flatnonzero(np.concatenate(([True], w[1:] != w[:-1])))
    ends = np.concatenate((starts[1:], [len(w)]))
    for a, b in zip(starts, ends):
        pw, dw = p[a:b], d[a:b]
        pos = np.searchsorted(pw, pw - 4)
        ok = (pos < pw.size) & (pw[pos] == pw - 4)
        if not ok.any():
            out[int(w[a])] = (np.empty(0, np.int64), np.empty(0, np.float64))
            continue
        q = pw[ok]
        change = dw[ok] - dw[pos[ok]]
        out[int(w[a])] = (q, change)
    return out


def same_season_series(obs: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per well: (all observed periods, depths) sorted by period."""
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    w = obs["well_idx"].to_numpy(np.int64)
    p = obs["period_index"].to_numpy(np.int64)
    d = obs["depth_m"].to_numpy(np.float64)
    order = np.argsort(w, kind="stable")
    w, p, d = w[order], p[order], d[order]
    starts = np.flatnonzero(np.concatenate(([True], w[1:] != w[:-1])))
    ends = np.concatenate((starts[1:], [len(w)]))
    for a, b in zip(starts, ends):
        out[int(w[a])] = (p[a:b].copy(), d[a:b].copy())
    return out


def theil_sen_prefix_slopes(periods: np.ndarray, depths: np.ndarray
                             ) -> dict[int, float]:
    """Theil-Sen slope of the same-season prefix ending at each observed period.

    For the prefix ending at ``periods[k]`` the slope is the median of all
    pairwise slopes within ``periods[0..k]`` (undefined for a single point).
    """
    n = len(periods)
    slopes: dict[int, float] = {}
    for k in range(1, n):
        xs = periods[:k + 1]
        ys = depths[:k + 1]
        i, j = np.triu_indices(k + 1, k=1)
        dx = xs[j] - xs[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (ys[j] - ys[i]) / dx
        s = s[np.isfinite(s)]
        slopes[int(periods[k])] = float(np.median(s)) if s.size else float("nan")
    return slopes


def origin_history_features(obs: pd.DataFrame, examples: pd.DataFrame,
                            cfg: Config) -> pd.DataFrame:
    """Origin-available per-example history: previous same-season status,
    historical decline frequency (with fallback), Theil-Sen trend slope."""
    changes = aligned_annual_changes(obs)
    series = same_season_series(obs)
    min_ch = int(cfg.risk.min_annual_changes_for_frequency)

    well = examples["well_idx"].to_numpy(np.int64)
    origin = examples["origin_period"].to_numpy(np.int64)

    prev = np.full(len(examples), np.nan, dtype=np.float64)
    freq_n = np.zeros(len(examples), dtype=np.int64)
    freq = np.full(len(examples), np.nan, dtype=np.float64)
    trend = np.full(len(examples), np.nan, dtype=np.float64)

    order = np.argsort(well, kind="stable")
    sorted_well = well[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_well[1:] != sorted_well[:-1])))
    ends = np.concatenate((starts[1:], [len(examples)]))
    for a, b in zip(starts, ends):
        rows = order[a:b]
        w = int(sorted_well[a])
        q, ch = changes.get(w, (np.empty(0, np.int64), np.empty(0, np.float64)))
        if q.size:
            # previous same-season status: change ending exactly at origin-4
            j = np.searchsorted(q, origin[rows] - 4)
            hit = (j < q.size) & (q[np.clip(j, 0, q.size - 1)] == origin[rows] - 4)
            prev[rows[hit]] = ch[j[hit]]
            # frequency over changes ending at periods <= origin-4
            k = np.searchsorted(q, origin[rows] - 4, side="right")
            freq_n[rows] = k
            cum_pos = np.cumsum((ch >= 0).astype(np.int64))
            with np.errstate(invalid="ignore", divide="ignore"):
                f = np.where(k > 0, cum_pos[np.clip(k - 1, 0, ch.size - 1)]
                             / np.maximum(k, 1), np.nan)
            freq[rows] = np.where(k >= min_ch, f, np.nan)
        # Theil-Sen over the same-season observations available at the origin,
        # computed once per (well, season) prefix
        periods_w, depths_w = series.get(w, (np.empty(0, np.int64),
                                              np.empty(0, np.float64)))
        if periods_w.size >= 2:
            slopes_by_season: dict[int, dict[int, float]] = {}
            for s in range(4):
                mask = (periods_w % 4) == s
                sp, sd = periods_w[mask], depths_w[mask]
                if sp.size >= 2:
                    slopes_by_season[s] = theil_sen_prefix_slopes(sp, sd)
            if slopes_by_season:
                for r in rows:
                    trend[r] = slopes_by_season.get(int(origin[r]) % 4, {}).get(
                        int(origin[r]), np.nan)

    out = pd.DataFrame({
        "example_id": examples["example_id"].to_numpy(),
        "prev_same_season_change": prev,
        "n_aligned_annual_changes": freq_n,
        "historical_decline_frequency": freq,
        "theil_sen_slope": trend,
    })
    return out


# ---------------------------------------------------------------------------
# B1 — training-only label audit
# ---------------------------------------------------------------------------
def _distribution(x: np.ndarray) -> dict[str, float]:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    return {
        "n": int(len(x)),
        "mean": float(x.mean()), "std": float(x.std()),
        "min": float(x.min()), "max": float(x.max()),
        **{f"q{int(q * 100)}": float(np.quantile(x, q)) for q in qs},
    }


def _prevalence(y: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.float64)
    known = np.isfinite(y)
    n_known = int(known.sum())
    n_pos = int((y[known] >= 0.5).sum())
    return {
        "n_labeled": n_known,
        "n_positive": n_pos,
        "n_negative": n_known - n_pos,
        "prevalence": float(n_pos / n_known) if n_known else float("nan"),
    }


def _scope_label_frame(cfg: Config, examples: pd.DataFrame,
                       manifests: dict[str, pd.DataFrame], protocol: str,
                       split: str) -> pd.DataFrame | None:
    man = manifests.get(protocol)
    if man is None:
        return None
    ids = man.loc[man["split"] == split, "example_id"]
    if ids.empty:
        return None
    sub = examples[examples["example_id"].isin(ids) & (examples["horizon"] == ANNUAL_HORIZON)].copy()
    if sub.empty:
        return None
    sub["annual_change_m"] = sub["change_target"].astype(np.float64)
    for name, thr in cfg.risk.label_thresholds_m:
        # missing outcome -> NaN (unknown), never the negative class
        sub[name] = np.where(sub["annual_change_m"].notna(),
                             (sub["annual_change_m"] >= float(thr)).astype(np.float64),
                             np.nan)
    return sub


def label_audit(cfg: Config, obs: pd.DataFrame, examples: pd.DataFrame,
                manifests: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """B1: label audit on TRAINING partitions only (validation = robustness)."""
    thresholds = [(n, float(t)) for n, t in cfg.risk.label_thresholds_m]

    # ---- scopes: training-only primary + fold training + validation robustness
    scope_specs = [("temporal", "train", "primary"),
                   ("fold_fold1", "train", "training_only_reference"),
                   ("fold_fold2", "train", "training_only_reference"),
                   ("fold_fold3", "train", "training_only_reference"),
                   ("temporal", "val", "predefined_robustness_check")]
    scopes: dict[str, Any] = {}
    frames: dict[str, pd.DataFrame] = {}
    for protocol, split, role in scope_specs:
        f = _scope_label_frame(cfg, examples, manifests, protocol, split)
        if f is None:
            continue
        key = f"{protocol}|{split}"
        frames[key] = f
        scopes[key] = {
            "role": role,
            "n_examples": int(len(f)),
            "n_wells": int(f["canonical_well_id"].nunique()),
            "annual_change_m_distribution": _distribution(
                f["annual_change_m"].to_numpy(np.float64)),
            "by_threshold": {name: _prevalence(f[name].to_numpy(np.float64))
                             for name, _ in thresholds},
        }
        if role == "predefined_robustness_check":
            scopes[key]["note"] = ("predefined robustness check only: prevalence is "
                                   "compared against the training scope; no threshold "
                                   "is chosen from validation and the test splits are "
                                   "never inspected")

    primary_key = "temporal|train"
    if primary_key not in frames:
        raise RuntimeError("risk label audit: temporal|train scope unavailable")
    primary = frames[primary_key]

    # ---- prevalence by subgroup (training only) --------------------------
    def _by(dim: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        g = primary.groupby(dim, observed=True)
        for value, sub in g:
            out[str(value)] = {name: _prevalence(sub[name].to_numpy(np.float64))
                               for name, _ in thresholds}
        return out

    hist_sparse = primary["n_hist_obs"] < 4
    history_dim = np.where(hist_sparse, "sparse_history(<4 obs)",
                           "adequate_history(>=4 obs)")
    qc_dim = np.where(primary["qc_clean_example"].fillna(False).astype(bool),
                      "qc_clean", "qc_flagged")

    prevalence_by = {
        "target_year": _by("target_year"),
        "target_season": _by("target_season"),
        "state": _by("state"),
        "agency": _by("agency"),
        "history_at_origin": {
            str(k): {name: _prevalence(v[name].to_numpy(np.float64))
                     for name, _ in thresholds}
            for k, v in primary.groupby(pd.Series(history_dim, index=primary.index),
                                        observed=True)},
        "qc_population": {
            str(k): {name: _prevalence(v[name].to_numpy(np.float64))
                     for name, _ in thresholds}
            for k, v in primary.groupby(pd.Series(qc_dim, index=primary.index),
                                        observed=True)},
    }

    # ---- threshold sensitivity + extreme-observation contribution ---------
    change = primary["annual_change_m"].to_numpy(np.float64)
    finite = change[np.isfinite(change)]
    threshold_sensitivity: dict[str, Any] = {}
    extremes: dict[str, Any] = {}
    for name, thr in thresholds:
        near = np.abs(finite - thr) <= 0.10
        threshold_sensitivity[name] = {
            "threshold_m": thr,
            "n_within_0.10m_of_threshold": int(near.sum()),
            "share_within_0.10m": float(near.mean()) if near.size else float("nan"),
            **_prevalence(primary[name].to_numpy(np.float64)),
        }
        ordered = np.sort(finite)[::-1]
        top10 = ordered[:10]
        n_pos = int((finite >= thr).sum())
        cut = max(1, int(np.ceil(0.01 * finite.size)))
        trimmed = np.sort(finite)[:-cut] if cut < finite.size else finite.copy()
        extremes[name] = {
            "threshold_m": thr,
            "n_positive": n_pos,
            "n_positive_from_top10_largest_changes": int((top10 >= thr).sum()),
            "share_of_positives_from_top10": (
                float((top10 >= thr).sum() / n_pos) if n_pos else float("nan")),
            "largest_changes_m": [float(v) for v in top10[:10]],
            "prevalence_after_dropping_top1pct_changes": (
                float((trimmed >= thr).mean()) if trimmed.size else float("nan")),
            "n_after_dropping_top1pct": int(trimmed.size),
            "smallest_changes_m": [float(v) for v in np.sort(finite)[:5]],
        }

    # ---- missing outcomes on the FULL eligible origin population ---------
    p4 = obs["period_index"].to_numpy(np.int64) + ANNUAL_HORIZON
    w = obs["well_idx"].to_numpy(np.int64)
    pw = obs["period_index"].to_numpy(np.int64)
    # does an observation exist at (well, origin+4)?
    key = w * 1000 + p4
    have = np.unique(w * 1000 + pw)
    has_outcome = np.isin(key, have)
    n_origins = int(len(obs))
    n_known = int(has_outcome.sum())

    origin_year = (obs["period_index"].to_numpy(np.int64) // 4) + 2000
    origin_season = obs["period_index"].to_numpy(np.int64) % 4

    def _missing_by(values: np.ndarray) -> dict[str, Any]:
        df = pd.DataFrame({"v": values, "known": has_outcome})
        out: dict[str, Any] = {}
        for k, s in df.groupby("v", observed=True):
            out[str(k)] = {"n_origins": int(len(s)),
                           "n_with_outcome": int(s["known"].sum()),
                           "missing_rate": float(1.0 - s["known"].mean())}
        return out

    missing_outcomes = {
        "denominator": "full eligible origin population = every observation row "
                       "(each observation is a forecast origin)",
        "n_origins": n_origins,
        "n_with_annual_outcome": n_known,
        "n_missing_annual_outcome": n_origins - n_known,
        "missing_rate": float((n_origins - n_known) / n_origins) if n_origins else float("nan"),
        "policy": "a missing outcome is UNKNOWN and is excluded from every "
                  "prevalence denominator; it is never encoded as the negative class",
        "by_origin_year": _missing_by(origin_year),
        "by_origin_season": {SEASONS[int(s)]: v
                             for s, v in _missing_by(origin_season).items()},
        "by_state": _missing_by(obs["state"].to_numpy()),
    }

    # ---- recommendation ---------------------------------------------------
    band = (0.01, 0.25)
    candidates = {}
    for name, thr in thresholds:
        prev = threshold_sensitivity[name]["prevalence"]
        candidates[name] = {
            "threshold_m": thr,
            "prevalence": prev,
            "interpretable_round_threshold": True,
            "coverage_in_band_1pct_to_25pct": bool(np.isfinite(prev)
                                                   and band[0] <= prev <= band[1]),
        }
    in_band = [n for n, c in candidates.items() if c["coverage_in_band_1pct_to_25pct"]]
    recommended = cfg.risk.primary_label
    if recommended not in in_band and in_band:
        # keep the documented default unless it fails the coverage band
        recommended = in_band[len(in_band) // 2]

    return {
        "stage": "risk_labels",
        "part": "B1 label audit",
        "primary_scope": primary_key,
        "training_only": True,
        "test_splits_inspected": False,
        "label_definition": {
            "annual_change_m": "future_depth_m (origin + 4 periods) - current_depth_m "
                               "(origin); positive = increasing depth = decline",
            "missing_outcome": "unknown (NaN) — never the negative class",
            "thresholds_m": {n: t for n, t in thresholds},
            "primary_label": cfg.risk.primary_label,
            "status": cfg.risk.disclaimer,
        },
        "scopes": scopes,
        "primary_distribution": _distribution(change),
        "prevalence_by": prevalence_by,
        "threshold_sensitivity": threshold_sensitivity,
        "extreme_observation_contribution": extremes,
        "missing_outcomes_full_origin_population": missing_outcomes,
        "recommendation": {
            "recommended_primary_label": recommended,
            "threshold_m": dict(thresholds)[recommended],
            "rationale": ("round, physically legible metre thresholds (0.5 / 1 / 2 m) "
                          "are compared; the primary label must sit inside the 1%-25% "
                          "prevalence band on TRAINING data so both classes are "
                          "well represented, and 1.0 m is the most interpretable "
                          "round-metre decline event. Interpretability and coverage, "
                          "not validation performance, drive this choice."),
            "candidates": candidates,
            "coverage_band": list(band),
        },
    }


# ---------------------------------------------------------------------------
# B2 — development-only classification baselines
# ---------------------------------------------------------------------------
def _baseline_scores(cfg: Config, m: pd.DataFrame, train_prevalence: float,
                     pred_col: str) -> dict[str, tuple[np.ndarray | None, np.ndarray]]:
    """Return {name: (score, hard_prediction)} for one (already merged) population."""
    thr = float(cfg.risk.primary_threshold_m)

    prev_change = m["prev_same_season_change"].to_numpy(np.float64)
    freq = m["historical_decline_frequency"].to_numpy(np.float64)
    slope = m["theil_sen_slope"].to_numpy(np.float64)
    freq_filled = np.where(np.isfinite(freq), freq, train_prevalence)
    pred = m[pred_col].to_numpy(np.float64) if pred_col in m else np.full(len(m), np.nan)
    pred_change = pred - m["depth_current"].to_numpy(np.float64)

    prev_status = np.where(np.isfinite(prev_change),
                           (prev_change >= thr).astype(np.float64), np.nan)

    scores: dict[str, tuple[np.ndarray | None, np.ndarray]] = {
        "train_prevalence": (
            np.full(len(m), train_prevalence),
            np.full(len(m), float(train_prevalence >= 0.5), dtype=np.float64)),
        "majority_class": (
            None,
            np.full(len(m), float(train_prevalence >= 0.5), dtype=np.float64)),
        "previous_same_season_status": (
            prev_status, prev_status.copy()),
        "historical_decline_frequency": (
            freq_filled, (freq_filled >= 0.5).astype(np.float64)),
        "historical_trend_warning": (
            slope, np.where(np.isfinite(slope), (slope > 0).astype(np.float64), np.nan)),
        "regression_derived_warning": (
            pred_change, np.where(np.isfinite(pred_change),
                                  (pred_change >= thr).astype(np.float64), np.nan)),
    }
    return scores


def classification_baselines(cfg: Config, examples: pd.DataFrame,
                             manifests: dict[str, pd.DataFrame],
                             predictions: pd.DataFrame,
                             obs: pd.DataFrame) -> dict[str, Any]:
    """B2: development-only baselines on identical populations per scope."""
    thresholds = [(n, float(t)) for n, t in cfg.risk.label_thresholds_m]
    hist = origin_history_features(obs, examples[examples["horizon"] == ANNUAL_HORIZON],
                                   cfg)

    scope_specs = [("temporal", "train", "in_sample_reference"),
                   ("temporal", "val", "primary_development_evaluation"),
                   ("fold_fold1", "val", "development_evaluation"),
                   ("fold_fold2", "val", "development_evaluation"),
                   ("fold_fold3", "val", "development_evaluation")]

    scopes: dict[str, Any] = {}
    pred_frames: list[pd.DataFrame] = []
    for protocol, split, role in scope_specs:
        man = manifests.get(protocol)
        if man is None:
            continue
        ids = man.loc[man["split"] == split, "example_id"]
        if ids.empty:
            continue
        rows = examples[examples["example_id"].isin(ids)
                        & (examples["horizon"] == ANNUAL_HORIZON)].copy()
        if rows.empty:
            continue
        rows["annual_change_m"] = rows["change_target"].astype(np.float64)
        rows = rows.merge(predictions[["example_id", "pred_historical_trend"]],
                          on="example_id", how="left", validate="one_to_one")
        # training prevalence of THIS scope's training split (fit on train only)
        train_ids = man.loc[man["split"] == "train", "example_id"]
        train_rows = examples[examples["example_id"].isin(train_ids)
                              & (examples["horizon"] == ANNUAL_HORIZON)]
        train_change = train_rows["change_target"].astype(np.float64).to_numpy()
        train_prevalence = float((train_change >= cfg.risk.primary_threshold_m).mean()) \
            if len(train_change) else float("nan")

        m = rows.merge(hist, on="example_id", how="left", validate="one_to_one")
        n_scope = int(len(m))
        key = f"{protocol}|{split}"

        # ---- input availability + EXCLUSIVE exclusion accounting ------------
        # The common population needs every input of every baseline finite, so
        # the identical-rows guarantee holds without fills or silent zeros.
        annual_change = m["annual_change_m"].to_numpy(np.float64)
        prev_change = m["prev_same_season_change"].to_numpy(np.float64)
        pred_trend = (m["pred_historical_trend"].to_numpy(np.float64)
                      if "pred_historical_trend" in m
                      else np.full(n_scope, np.nan))
        pred_change = pred_trend - m["depth_current"].to_numpy(np.float64)
        freq = m["historical_decline_frequency"].to_numpy(np.float64)
        slope = m["theil_sen_slope"].to_numpy(np.float64)

        has_outcome = np.isfinite(annual_change)
        has_prev = has_outcome & np.isfinite(prev_change)
        has_reg = has_prev & np.isfinite(pred_change)
        has_freq = has_reg & np.isfinite(freq)
        usable = has_freq & np.isfinite(slope)
        exclusion_masks = {
            "missing_annual_outcome": ~has_outcome,
            "missing_previous_same_season_status":
                has_outcome & ~np.isfinite(prev_change),
            "missing_regression_derived_score":
                has_prev & ~np.isfinite(pred_change),
            "missing_historical_decline_frequency":
                has_reg & ~np.isfinite(freq),
            "missing_theil_sen_slope":
                has_freq & ~np.isfinite(slope),
        }
        exclusion_breakdown = {r: int(exclusion_masks[r].sum())
                              for r in EXCLUSION_REASONS}
        n_usable = int(usable.sum())
        n_excluded = n_scope - n_usable
        assert sum(exclusion_breakdown.values()) == n_excluded, (
            f"{key}: exclusion breakdown {exclusion_breakdown} does not "
            f"reconcile with n_excluded={n_excluded}")

        # native (unfilled) availability of each baseline's score, per row
        native_masks: dict[str, np.ndarray] = {
            "train_prevalence": np.ones(n_scope, dtype=bool),
            "majority_class": np.ones(n_scope, dtype=bool),
            "previous_same_season_status": np.isfinite(prev_change),
            "historical_decline_frequency": np.isfinite(freq),
            "historical_trend_warning": np.isfinite(slope),
            "regression_derived_warning": np.isfinite(pred_change),
        }

        pop = m.loc[usable].reset_index(drop=True)
        if pop.empty:
            continue
        y = (pop["annual_change_m"].to_numpy(np.float64)
             >= cfg.risk.primary_threshold_m).astype(np.int64)

        # ---- complete population: every LABELED row of this split ----------
        complete = has_outcome
        n_complete = int(complete.sum())
        y_complete = (annual_change[complete] >= cfg.risk.primary_threshold_m
                      ).astype(np.int64)
        rows_complete = m.loc[complete].reset_index(drop=True)
        scores_full = _baseline_scores(cfg, rows_complete, train_prevalence,
                                       "pred_historical_trend")
        within = usable[complete]      # common rows as a mask over complete rows
        scores = {name: (None if sc is None else sc[within], hd[within])
                  for name, (sc, hd) in scores_full.items()}

        baseline_reports: dict[str, Any] = {}
        for name, (score, hard) in scores.items():
            hard = np.nan_to_num(hard, nan=0.0).astype(np.int64)
            entry: dict[str, Any] = {
                "n": int(len(y)),
                "n_positive": int(y.sum()),
                "prevalence": float(y.mean()) if len(y) else float("nan"),
                "decision_rule": _decision_rule(name, cfg),
                "score_type": ("probability-like proportion" if name in
                               PROBABILITY_LIKE_SCORES
                               else "hard score / indicator (NOT a probability)"),
                "score_definition": SCORE_DEFINITIONS[name],
                "thresholded": binary_classification_metrics(y, hard),
            }
            if score is not None:
                s = np.asarray(score, dtype=np.float64)
                entry["score_range"] = [float(np.nanmin(s)), float(np.nanmax(s))]
                entry["average_precision"] = average_precision(y, s)
                entry["roc_auc"] = roc_auc(y, s)
                if name in PROBABILITY_LIKE_SCORES:
                    entry["brier_score"] = brier_score(y, s)
                    entry["brier_note"] = ("reported for proportion-like scores only; "
                                           "no calibration claim is made")
                else:
                    entry["brier_score"] = None
                    entry["brier_note"] = ("not reported: the score is a hard "
                                           "indicator/slope, not a probability")
            else:
                entry["average_precision"] = None
                entry["roc_auc"] = None
                entry["brier_score"] = None
                entry["ranking_metrics_note"] = ("not defined for a constant hard "
                                                 "class label")
            baseline_reports[name] = entry

        # ---- complete-population evaluation with documented fallbacks -------
        complete_reports: dict[str, Any] = {}
        majority_hard = float(train_prevalence >= 0.5)
        for name, (score, hard) in scores_full.items():
            nm = native_masks[name][complete]
            n_native = int(nm.sum())
            h = np.nan_to_num(np.asarray(hard, dtype=np.float64),
                              nan=majority_hard)
            hard_complete = np.where(nm, h, majority_hard).astype(np.int64)
            entry: dict[str, Any] = {
                "n": n_complete,
                "n_positive": int(y_complete.sum()),
                "prevalence": (float(y_complete.mean()) if n_complete
                               else float("nan")),
                "decision_rule": _decision_rule(name, cfg),
                "score_type": ("probability-like proportion" if name in
                               PROBABILITY_LIKE_SCORES
                               else "hard score / indicator (NOT a probability)"),
                "score_definition": SCORE_DEFINITIONS[name],
                "n_native_score": n_native,
                "n_fallback_score": n_complete - n_native,
                "fallback_policy": (COMPLETE_POPULATION_FALLBACK
                                    if n_complete > n_native else
                                    "none needed — native score available for "
                                    "every labeled row of this split"),
                "thresholded": binary_classification_metrics(y_complete,
                                                             hard_complete),
            }
            if score is not None:
                s_full = np.asarray(score, dtype=np.float64)
                s_complete = np.where(nm, s_full, train_prevalence
                                      ).astype(np.float64)
                entry["score_range"] = [float(s_complete.min()),
                                        float(s_complete.max())]
                entry["average_precision"] = average_precision(y_complete,
                                                               s_complete)
                entry["roc_auc"] = roc_auc(y_complete, s_complete)
                if name in PROBABILITY_LIKE_SCORES:
                    entry["brier_score"] = brier_score(y_complete, s_complete)
                    entry["brier_note"] = ("reported for proportion-like scores "
                                           "only; no calibration claim is made")
                else:
                    entry["brier_score"] = None
                    entry["brier_note"] = ("not reported: the score is a hard "
                                           "indicator/slope, not a probability")
            else:
                entry["average_precision"] = None
                entry["roc_auc"] = None
                entry["brier_score"] = None
                entry["ranking_metrics_note"] = ("not defined for a constant hard "
                                                 "class label")
            complete_reports[name] = entry

        scopes[key] = {
            "role": role,
            "label": cfg.risk.primary_label,
            "threshold_m": float(cfg.risk.primary_threshold_m),
            "train_prevalence_fitted_on": f"{protocol}|train",
            "train_prevalence": train_prevalence,
            "population": {
                "definition": "annual (horizon-4) examples of this split with an "
                              "observed outcome, a previous same-season status, a "
                              "regression-derived score, a historical decline "
                              "frequency and a Theil-Sen slope — identical rows "
                              "for every baseline",
                "n_examples_in_split": n_scope,
                "n_labeled_complete_population": n_complete,
                "n_common_population": n_usable,
                "n_excluded": n_excluded,
                "exclusion_breakdown": exclusion_breakdown,
                "exclusion_breakdown_note": (
                    "exclusive partition: each excluded row is counted under the "
                    "first failing reason in EXCLUSION_REASONS order; the counts "
                    "sum exactly to n_excluded"),
                "input_availability": {
                    "n_annual_outcome_observed": int(has_outcome.sum()),
                    "n_previous_same_season_status":
                        int(np.isfinite(prev_change).sum()),
                    "n_regression_derived_score":
                        int(np.isfinite(pred_change).sum()),
                    "n_historical_decline_frequency":
                        int(np.isfinite(freq).sum()),
                    "n_theil_sen_slope": int(np.isfinite(slope).sum()),
                    "note": ("unconditional availability of each input on the "
                             "complete annual population (a row may miss several "
                             "inputs at once; exclusion_breakdown is the "
                             "exclusive partition)"),
                },
                "n_wells": int(pop["canonical_well_id"].nunique()),
            },
            "population_note": (
                "n_examples_in_split = complete annual population of the split; "
                "n_labeled_complete_population = rows with an observed outcome "
                "(the complete_population_evaluation population); "
                "n_common_population = the identical rows used by every baseline "
                "in 'baselines'"),
            "baselines": baseline_reports,
            "complete_population_evaluation": complete_reports,
        }

        keep = pop[["example_id", "canonical_well_id", "target_year", "target_season",
                    "state", "agency", "annual_change_m",
                    "prev_same_season_change", "historical_decline_frequency",
                    "theil_sen_slope", "pred_historical_trend"]].copy()
        keep["scope"] = key
        keep["y_primary"] = y
        for i, (name, (score, _)) in enumerate(scores.items()):
            keep[f"score_{name}"] = (np.asarray(score, dtype=np.float64)
                                     if score is not None else np.nan)
        pred_frames.append(keep)
        del m, pop, scores
        gc.collect()

    if pred_frames:
        all_pred = pd.concat(pred_frames, ignore_index=True)
        out_dir = cfg.output_dir / "risk"
        out_dir.mkdir(parents=True, exist_ok=True)
        write_csv_gz(all_pred, out_dir / "risk_predictions_development.csv.gz")
        del all_pred

    return {
        "stage": "risk_labels",
        "part": "B2 development-only classification baselines",
        "development_only": True,
        "test_splits_inspected": False,
        "calibrated_probability_claims": False,
        "note": ("baselines are evaluated on identical populations per scope "
                 "('baselines' = the common population) and additionally on the "
                 "complete labeled population with documented origin-available "
                 "fallbacks ('complete_population_evaluation'); AP / ROC-AUC / "
                 "Brier are reported only where meaningful and hard predictions "
                 "are never presented as calibrated probabilities"),
        "metrics": {
            "ranking": ["average_precision", "roc_auc"],
            "probability": ["brier_score (proportion-like scores only)"],
            "thresholded": ["precision", "recall", "f1", "balanced_accuracy",
                            "accuracy", "confusion_matrix [[tn, fp], [fn, tp]]"],
        },
        "scopes": scopes,
    }


def _decision_rule(name: str, cfg: Config) -> str:
    thr = float(cfg.risk.primary_threshold_m)
    return {
        "train_prevalence": "predict decline when train prevalence >= 0.5",
        "majority_class": "predict the majority training class",
        "previous_same_season_status": f"predict decline when the previous same-season "
                                       f"annual change >= {thr} m",
        "historical_decline_frequency": "predict decline when the well's historical "
                                        "same-season decline frequency >= 0.5",
        "historical_trend_warning": "warn when the origin-available Theil-Sen slope "
                                    "of same-season depths is > 0 (deepening)",
        "regression_derived_warning": f"warn when the regression-derived annual "
                                      f"change (predicted target depth - origin depth) "
                                      f">= {thr} m",
    }[name]


# ---------------------------------------------------------------------------
# B3 — three-year same-season deterioration feasibility
# ---------------------------------------------------------------------------
def sustained_deterioration_feasibility(cfg: Config, obs: pd.DataFrame) -> dict[str, Any]:
    """Eligibility/coverage counts for a 3-year same-season deterioration target."""
    window = int(cfg.risk.sustained_window_seasons)          # 12 periods = 3 years
    series = same_season_series(obs)
    thr = float(cfg.risk.sustained_cumulative_threshold_m)

    eligible_periods: list[int] = []
    eligible_wells: set[int] = set()
    eligible_well_ids: list[int] = []
    cumulative: list[float] = []
    n_window_points: list[int] = []
    for w, (periods, depths) in series.items():
        if periods.size < 2:
            continue
        j = np.searchsorted(periods, periods - window)
        ok = (j < periods.size) & (periods[np.clip(j, 0, periods.size - 1)]
                                   == periods - window)
        if not ok.any():
            continue
        for i in np.flatnonzero(ok):
            lo = j[i]
            # same-season observations inside the complete window (endpoints
            # included) — at least the two endpoints are required
            pts = int(np.count_nonzero((periods >= periods[lo]) & (periods <= periods[i])))
            if pts < 2:
                continue
            eligible_periods.append(int(periods[i]))
            eligible_wells.add(int(w))
            eligible_well_ids.append(int(w))
            n_window_points.append(pts)
            cumulative.append(float(depths[i] - depths[lo]))

    if not eligible_periods:
        return {"stage": "risk_labels", "part": "B3 three-year deterioration feasibility",
                "n_eligible_origins": 0, "n_eligible_wells": 0,
                "recommendation": "do not pursue: no origin has a complete "
                                  "three-year same-season window"}

    ep = np.asarray(eligible_periods, dtype=np.int64)
    cum = np.asarray(cumulative, dtype=np.float64)
    ew = np.asarray(eligible_well_ids, dtype=np.int64)
    npts = np.asarray(n_window_points, dtype=np.int64)

    cutoffs: dict[str, int] = {"temporal_train": cfg.train_cutoff_period}
    for f in cfg.splits.folds:
        cutoffs[f"fold_{f['name']}_train"] = period_index(int(f["train_max_year"]),
                                                          SEASONS[-1])

    by_cutoff: dict[str, Any] = {}
    for name, cut in cutoffs.items():
        sel = ep <= cut
        n_el = int(sel.sum())
        n_pos = int((cum[sel] >= thr).sum())
        by_cutoff[name] = {
            "cutoff_period": int(cut),
            "n_eligible_origins_with_complete_window": n_el,
            "n_wells": int(len(set(ew[sel].tolist()))),
            "n_deteriorating_ge_threshold": n_pos,
            "prevalence": float(n_pos / n_el) if n_el else float("nan"),
            "cumulative_3y_change_distribution_m": _distribution(cum[sel]),
            "same_season_points_in_window_distribution": _distribution(
                npts[sel].astype(np.float64)),
        }

    # coverage against the temporal training-window origins
    train_origins = int((obs["period_index"].to_numpy(np.int64)
                         <= cfg.train_cutoff_period).sum())
    n_train_eligible = by_cutoff["temporal_train"]["n_eligible_origins_with_complete_window"]
    frac = float(n_train_eligible / train_origins) if train_origins else 0.0
    adequate = bool(n_train_eligible >= 5000 and len(eligible_wells) >= 500 and frac >= 0.10)

    return {
        "stage": "risk_labels",
        "part": "B3 three-year same-season deterioration feasibility",
        "definition": {
            "cumulative_change_m": f"depth(p) - depth(p-{window}) over the same season "
                                   f"({window // 4} years)",
            "trend": "Theil-Sen slope over the same-season observations inside the "
                     "complete window",
            "threshold_m": thr,
            "window_periods": window,
        },
        "n_eligible_origins": int(len(ep)),
        "n_eligible_wells": int(len(eligible_wells)),
        "n_origin_observations_scanned": int(len(obs)),
        "by_training_cutoff": by_cutoff,
        "coverage_of_temporal_training_origins": {
            "n_training_window_origins": train_origins,
            "n_eligible": n_train_eligible,
            "fraction": frac,
            "adequacy_criteria": {"min_eligible_origins": 5000,
                                  "min_eligible_wells": 500,
                                  "min_fraction_of_training_origins": 0.10},
            "adequate": adequate,
        },
        "recommendation": (
            "coverage is adequate: a three-year same-season deterioration target "
            "can be defined and audited in a later phase"
            if adequate else
            "do not force the three-year deterioration target: coverage is below the "
            "documented adequacy criteria (see coverage_of_temporal_training_origins); "
            "report it as infeasible-with-current-record-length rather than "
            "fabricating a label"),
        "test_splits_inspected": False,
    }


# ---------------------------------------------------------------------------
# B4 — concept definitions (documentation payload)
# ---------------------------------------------------------------------------
def design_definitions(cfg: Config) -> dict[str, Any]:
    return {
        "stage": "risk_labels",
        "part": "B4 concept definitions",
        "concepts": {
            "annual_decline_event": (
                "A single same-season year-over-year increase in groundwater depth "
                "at or above a physical threshold (0.5 / 1.0 / 2.0 m). It describes "
                "one observed change, not a trend and not a cause."),
            "sustained_deterioration": (
                "A multi-year same-season deterioration: cumulative depth increase "
                "over a complete three-year window plus a positive Theil-Sen slope. "
                "Distinguished from a single-year decline event because it requires "
                "persistence across three observations of the same season."),
            "storage_depletion": (
                "A long-run reduction of aquifer storage. It is a physical, "
                "multi-year, spatially aggregated quantity that this dataset cannot "
                "measure directly: seasonal depths at scattered wells with no "
                "specific-yield, abstraction or recharge terms are not a storage "
                "measurement. Nothing in GW2/GW2.5 estimates storage depletion."),
            "extraction_based_cgwb_categories": (
                "Official CGWB classifications are derived from extraction "
                "(category / stage of groundwater development, extraction vs "
                "recharge, long-term monitoring assessment). They require "
                "abstraction and recharge data that this repository does not hold, "
                "so no CGWB category is computed, predicted or validated here."),
            "relationship": (
                "The experimental labels are decline-event indicators derived from "
                "observed water-level changes. They may be *consistent with* "
                "deterioration or with extraction pressure but they are neither "
                "necessary nor sufficient for any of the concepts above."),
        },
        "validation_statement": (
            "No external or fabricated validation was performed: no CGWB report "
            "figures, no district rankings and no official thresholds were "
            "reproduced, approximated or claimed. Any future comparison to official "
            "categories must use independently obtained official data and be "
            "labelled as such."),
        "disclaimer": cfg.risk.disclaimer,
    }


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------
def run_risk(cfg: Config, obs: pd.DataFrame, examples: pd.DataFrame,
             manifests: dict[str, pd.DataFrame],
             predictions: pd.DataFrame) -> dict[str, Any]:
    """Stage: risk labels (B1 audit -> B2 baselines -> B3 feasibility -> B4 docs)."""
    out = cfg.output_dir / "risk"
    out.mkdir(parents=True, exist_ok=True)

    audit = label_audit(cfg, obs, examples, manifests)
    write_json(out / "risk_label_audit.json", audit)

    baselines = classification_baselines(cfg, examples, manifests, predictions, obs)
    write_json(out / "classification_baselines.json", baselines)

    feasibility = sustained_deterioration_feasibility(cfg, obs)
    write_json(out / "sustained_deterioration_feasibility.json", feasibility)

    design = design_definitions(cfg)
    write_json(out / "risk_label_design.json", design)
    gc.collect()

    primary = audit["scopes"].get(audit["primary_scope"], {})
    log(f"risk: primary={audit['recommendation']['recommended_primary_label']} "
        f"prevalence(train)="
        f"{primary.get('by_threshold', {}).get(audit['label_definition']['primary_label'], {}).get('prevalence')}; "
        f"3y deterioration adequate={feasibility.get('coverage_of_temporal_training_origins', {}).get('adequate')}")
    return {"audit": audit, "baselines": baselines, "feasibility": feasibility,
            "design": design}
