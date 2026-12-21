"""GW2 preprocessing — fit ONLY on training data (addendum: training-only rules).

Artifacts produced per protocol:
* numeric feature mean/std (NaN-aware) over the protocol's TRAIN examples,
* categorical frequency maps over the TRAIN examples (unseen -> ``__UNK__``),
* subgroup thresholds (addendum #4):
    - ``large_decline_threshold_m``: quantile of annual (horizon-4) signed
      change targets among TRAIN examples (positive = decline),
    - ``deep_depth_threshold_m``: quantile of origin depths among TRAIN
      examples,
    - ``sparse_history_max_obs``: documented physical criterion (< one
      seasonal year of history), not fitted.

No validation/test value ever influences these artifacts (tested).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gw2.config import Config
from gw2.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from gw2.utils import log, write_json


def fit_protocol_preprocessing(cfg: Config, train_examples: pd.DataFrame) -> dict[str, Any]:
    art: dict[str, Any] = {"fit_on": "training split examples only",
                           "n_train_examples": int(len(train_examples)),
                           "numeric": {}, "categorical": {}, "thresholds": {}}

    for col in NUMERIC_FEATURES:
        if col not in train_examples.columns:
            continue
        v = pd.to_numeric(train_examples[col], errors="coerce").dropna().to_numpy(np.float64)
        art["numeric"][col] = {
            "mean": float(v.mean()) if len(v) else None,
            "std": float(v.std(ddof=0)) if len(v) else None,
            "n": int(len(v)),
        }

    n = max(len(train_examples), 1)
    for col in CATEGORICAL_FEATURES:
        if col not in train_examples.columns:
            continue
        vc = train_examples[col].astype("string").fillna("__MISSING__").value_counts()
        art["categorical"][col] = {
            "frequencies": {str(k): float(v / n) for k, v in vc.items()},
            "unseen_value_frequency": 0.0,
            "n_categories": int(len(vc)),
        }

    # --- subgroup thresholds (training data only) -----------------------
    annual = train_examples.loc[train_examples["horizon"] == 4, "change_target"].dropna()
    if len(annual):
        thr = float(np.quantile(annual.to_numpy(np.float64),
                                cfg.subgroups.large_decline_quantile))
    else:
        thr = float("nan")
    depths = pd.to_numeric(train_examples["depth_current"], errors="coerce").dropna()
    deep = float(np.quantile(depths.to_numpy(np.float64),
                             cfg.subgroups.deep_depth_quantile)) if len(depths) else float("nan")

    art["thresholds"] = {
        "large_decline_threshold_m": thr,
        "large_decline_quantile": cfg.subgroups.large_decline_quantile,
        "large_decline_fitted_on": "annual (horizon-4) signed change targets of TRAIN examples",
        "large_decline_sign_convention": "change_target = future_depth - current_depth; "
                                         "positive = increasing depth = decline",
        "deep_depth_threshold_m": deep,
        "deep_depth_quantile": cfg.subgroups.deep_depth_quantile,
        "deep_depth_fitted_on": "origin depths of TRAIN examples",
        "sparse_history_max_obs": cfg.subgroups.sparse_history_max_obs,
        "sparse_history_basis": "documented criterion: fewer than one seasonal year "
                                "(4 periods) of prior observations",
    }
    return art


def run_preprocess(cfg: Config, examples: pd.DataFrame,
                   manifests: dict[str, Any]) -> dict[str, Any]:
    """Stage: fit training-only preprocessing artifacts (one per protocol/fold).

    GW2.5 A1: every expanding fold gets its OWN artifacts (numeric/categorical
    statistics and subgroup thresholds fitted on that fold's training split
    only), so a fold's thresholds can never be influenced by observations
    after that fold's training cutoff.
    """
    out = cfg.output_dir / "preprocess"
    out.mkdir(parents=True, exist_ok=True)
    scopes = list(cfg.splits.protocols) + [f"fold_{f['name']}" for f in cfg.splits.folds]
    artifacts: dict[str, Any] = {}
    for protocol in scopes:
        man = manifests[protocol]
        train_ids = man.loc[man["split"] == "train", "example_id"]
        train_ex = examples[examples["example_id"].isin(train_ids)]
        art = fit_protocol_preprocessing(cfg, train_ex)
        art["fit_scope"] = protocol
        artifacts[protocol] = art
        write_json(out / f"preprocess_{protocol}.json", art)
    write_json(out / "thresholds.json", {
        p: a["thresholds"] for p, a in artifacts.items()})
    log(f"preprocess: fitted training-only artifacts for {len(artifacts)} scopes "
        f"({', '.join(scopes)})")
    return artifacts
