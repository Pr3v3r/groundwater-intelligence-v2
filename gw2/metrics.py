"""GW2 evaluation metrics.

All metrics are reported two ways where meaningful (GW2 addendum #3):

* **observation-weighted** — pooled over every eligible example;
* **well-weighted** — compute the metric per well, then average across wells
  (each well counts equally regardless of how many examples it contributes).

Metrics: MAE (m), RMSE (m), median absolute error (m), R², mean signed error
(m; positive = prediction above actual depth), sample/well coverage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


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
    sst = g["y_dev2"].sum()
    sse = g["se"].sum()
    r2 = np.where(sst > 0, 1.0 - sse.to_numpy() / sst.to_numpy(), np.nan)
    per_well["r2"] = r2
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
    out["r2"] = np.where(sst > 0, 1.0 - sse / np.maximum(sst, 1e-12), np.nan)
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
