"""GW2 evaluation metrics.

All metrics are reported two ways where meaningful (GW2 addendum #3):

* **observation-weighted** — pooled over every eligible example;
* **well-weighted** — compute the metric per well, then average across wells
  (each well counts equally regardless of how many examples it contributes).

Metrics: MAE (m), RMSE (m), median absolute error (m), R², mean signed error
(m; positive = prediction above actual depth), sample/well coverage.

GW2.5 adds pure-numpy binary-classification metrics (average precision,
ROC-AUC, Brier score, precision/recall/F1/balanced accuracy/confusion
matrix) used by the development-only risk-label evaluation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _r2_array(sse: np.ndarray, sst: np.ndarray) -> np.ndarray:
    """R² = 1 - SSE/SST with an *undefined* marker (NaN) where SST == 0.

    The denominator is sanitised **before** the division, so neither
    divide-by-zero nor invalid-division warnings are ever emitted, and every
    entry with SST > 0 returns bit-identical values to a plain division
    (GW2.5 A6 — warnings fixed without changing valid metric results).
    """
    sse = np.asarray(sse, dtype=np.float64)
    sst = np.asarray(sst, dtype=np.float64)
    denom = np.where(sst > 0.0, sst, np.nan)
    return 1.0 - sse / denom


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Pooled (observation-weighted) regression metrics in metres."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"),
                "median_ae": float("nan"), "r2": float("nan"),
                "mean_signed_error": float("nan")}
    err = p - y
    ae = np.abs(err)
    sst = float(((y - y.mean()) ** 2).sum())
    sse = float((err ** 2).sum())
    return {
        "n": int(n),
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "median_ae": float(np.median(ae)),
        "r2": float(1.0 - sse / sst) if sst > 0 else float("nan"),
        "mean_signed_error": float(err.mean()),
    }


def well_weighted_metrics(df: pd.DataFrame, y_col: str, p_col: str,
                          well_col: str = "canonical_well_id") -> dict[str, float]:
    """Metric-per-well, then unweighted mean across wells (addendum #3).

    Fully vectorised (groupby) so it stays fast on ~10k wells.
    """
    sub = df[[well_col, y_col, p_col]].dropna()
    if sub.empty:
        return {"n_wells": 0, "mae_well_weighted": float("nan"),
                "rmse_well_weighted": float("nan"), "median_ae_well_weighted": float("nan"),
                "mean_signed_error_well_weighted": float("nan"), "r2_well_weighted": float("nan")}
    y = sub[y_col].to_numpy(dtype=np.float64)
    p = sub[p_col].to_numpy(dtype=np.float64)
    err = p - y
    tmp = pd.DataFrame({
        well_col: sub[well_col].to_numpy(),
        "ae": np.abs(err), "se": err * err, "err": err, "y": y,
    })
    tmp["y_dev2"] = (tmp["y"] - tmp.groupby(well_col, observed=True)["y"].transform("mean")) ** 2
    g = tmp.groupby(well_col, observed=True)
    per_well = pd.DataFrame({
        "mae": g["ae"].mean(),
        "rmse": np.sqrt(g["se"].mean()),
        "median_ae": g["ae"].median(),
        "mse_signed": g["err"].mean(),
    })
    sst = g["y_dev2"].sum().to_numpy(dtype=np.float64)
    sse = g["se"].sum().to_numpy(dtype=np.float64)
    # R² is undefined when a well has no target variance (sst == 0).  The
    # denominator is replaced by NaN *before* the division so no division-by-
    # zero / invalid-division warning is ever raised, and every well with
    # sst > 0 keeps the exact same value as before (GW2.5 A6).
    per_well["r2"] = _r2_array(sse, sst)
    valid_r2 = per_well["r2"].dropna()
    return {
        "n_wells": int(len(per_well)),
        "mae_well_weighted": float(per_well["mae"].mean()),
        "rmse_well_weighted": float(per_well["rmse"].mean()),
        "median_ae_well_weighted": float(per_well["median_ae"].mean()),
        "mean_signed_error_well_weighted": float(per_well["mse_signed"].mean()),
        "r2_well_weighted": float(valid_r2.mean()) if len(valid_r2) else float("nan"),
    }


def per_well_metrics(df: pd.DataFrame, y_col: str, p_col: str,
                     well_col: str = "canonical_well_id") -> pd.DataFrame:
    sub = df[[well_col, y_col, p_col]].dropna()
    if sub.empty:
        return pd.DataFrame(columns=[well_col, "n", "mae", "rmse", "median_ae", "r2",
                                     "mean_signed_error"])
    y = sub[y_col].to_numpy(dtype=np.float64)
    p = sub[p_col].to_numpy(dtype=np.float64)
    err = p - y
    tmp = pd.DataFrame({well_col: sub[well_col].to_numpy(),
                        "ae": np.abs(err), "se": err * err, "err": err, "y": y})
    tmp["y_dev2"] = (tmp["y"] - tmp.groupby(well_col, observed=True)["y"].transform("mean")) ** 2
    g = tmp.groupby(well_col, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "mae": g["ae"].mean(),
        "rmse": np.sqrt(g["se"].mean()),
        "median_ae": g["ae"].median(),
        "mean_signed_error": g["err"].mean(),
    }).reset_index()
    sst = g["y_dev2"].sum().reindex(out[well_col]).to_numpy()
    sse = g["se"].sum().reindex(out[well_col]).to_numpy()
    # Preserve the historical denominator floor (max(sst, 1e-12)) for wells
    # with SST > 0 while returning NaN (never dividing) for zero-variance
    # wells — identical values, no division warnings (GW2.5 A6).
    denom = np.where(sst > 0, np.maximum(sst, 1e-12), np.nan)
    out["r2"] = 1.0 - sse / denom
    return out


def evaluate_prediction_frame(df: pd.DataFrame, pred_cols: dict[str, str],
                              y_col: str = "target_depth") -> dict[str, Any]:
    """Evaluate several baselines on one frame with native + common-support views.

    ``pred_cols`` maps baseline name -> column name holding its prediction.
    """
    total = len(df)
    notna = {name: df[col].notna().to_numpy() for name, col in pred_cols.items()}
    any_pred = np.zeros(total, dtype=bool)
    all_pred = np.ones(total, dtype=bool)
    for m in notna.values():
        any_pred |= m
        all_pred &= m

    out: dict[str, Any] = {"n_eligible": int(total),
                           "n_common_support": int(all_pred.sum()),
                           "baselines": {}}
    common = df.loc[all_pred]
    for name, col in pred_cols.items():
        mask = notna[name]
        native = df.loc[mask]
        out["baselines"][name] = {
            "native": {
                "n_predicted": int(mask.sum()),
                "coverage": float(mask.sum() / total) if total else float("nan"),
                "metrics_observation_weighted": regression_metrics(
                    native[y_col].to_numpy(), native[col].to_numpy()),
                "metrics_well_weighted": well_weighted_metrics(native, y_col, col),
            },
            "common_support": {
                "n_predicted": int(len(common)),
                "coverage": float(len(common) / total) if total else float("nan"),
                "metrics_observation_weighted": regression_metrics(
                    common[y_col].to_numpy(), common[col].to_numpy()),
                "metrics_well_weighted": well_weighted_metrics(common, y_col, col),
            },
        }
    out["n_any_prediction"] = int(any_pred.sum())
    return out


# ---------------------------------------------------------------------------
# Binary classification metrics (GW2.5 Part B — development-only evaluation)
#
# Pure-numpy implementations so the risk-label stage has no extra
# dependencies.  Ranking metrics (average precision, ROC-AUC) handle tied
# scores the same way as scikit-learn's non-interpolated variants; the test
# suite cross-checks them against scikit-learn when it is importable.
# ---------------------------------------------------------------------------
def average_precision(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """Non-interpolated average precision (area under the PR curve).

    Returns ``None`` when the positive class is absent (undefined).
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    n = len(y)
    n_pos = int(y.sum())
    if n == 0 or n_pos == 0:
        return None
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    # cumulative counts at the last position of each distinct score
    last = np.flatnonzero(np.diff(ss))          # boundaries between scores
    idx = np.concatenate((last, [n - 1]))
    tp = np.cumsum(ys)[idx]
    precision = tp / (idx + 1)
    recall = tp / n_pos
    prev_recall = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - prev_recall) * precision))


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """ROC-AUC via the rank statistic (average ranks for tied scores).

    Returns ``None`` when either class is absent (undefined).
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # average ranks within tied score groups
    sorted_s = s[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_s)) + 1))
    ends = np.concatenate((starts[1:], [len(s)]))
    for a, b in zip(starts, ends):
        if b - a > 1:
            avg = (a + 1 + b) / 2.0
            ranks[order[a:b]] = avg
    sum_pos_ranks = float(ranks[y == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def brier_score(y_true: np.ndarray, prob: np.ndarray) -> float | None:
    """Brier score (mean squared error of a probability forecast)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(prob, dtype=np.float64)
    if len(y) == 0:
        return None
    return float(np.mean((p - y) ** 2))


def binary_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Thresholded binary metrics + confusion matrix (rows=true, cols=pred).

    Undefined ratios (no predicted/actual positives) are reported as 0.0 and
    explicitly counted in ``n_undefined_ratios`` rather than being hidden.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    n = int(len(y))
    n_undef = 0
    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision, n_undef = 0.0, n_undef + 1
    if tp + fn > 0:
        recall = tp / (tp + fn)
    else:
        recall, n_undef = 0.0, n_undef + 1
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    recalls = []
    if tp + fn > 0:
        recalls.append(recall)                      # sensitivity
    if tn + fp > 0:
        recalls.append(tn / (tn + fp))              # specificity
    balanced = float(np.mean(recalls)) if recalls else float("nan")
    return {
        "n": n,
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "confusion_matrix": [[tn, fp], [fn,tp]],
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": balanced,
        "accuracy": float((tp + tn) / n) if n else float("nan"),
        "n_undefined_ratios": n_undef,
        "undefined_ratio_policy": "reported as 0.0 (never silently dropped)",
    }
