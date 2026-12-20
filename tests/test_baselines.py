"""Baseline tests (GW2 Task 8 + addendum #3/#4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.conftest import perturb_future


def _predictions(cfg, obs, examples, split_result):
    from gw2.baselines import compute_predictions
    return compute_predictions(cfg, obs, examples, split_result["partitions"])


def test_persistence_equals_current_depth(cfg, obs, examples, split_result):
    pred = _predictions(cfg, obs, examples, split_result)
    merged = examples[["example_id", "depth_current"]].merge(
        pred, on="example_id", validate="one_to_one")
    assert np.allclose(merged["pred_persistence"],
                       merged["depth_current"].astype(np.float64))


def test_seasonal_persistence_uses_only_origin_available_history(
        cfg, obs, examples, split_result):
    pred = _predictions(cfg, obs, examples, split_result)
    merged = examples[["example_id", "well_idx", "origin_period",
                       "target_season_index"]].merge(pred, on="example_id",
                                                      validate="one_to_one")
    sample = merged.dropna(subset=["pred_seasonal_persistence"]).sample(
        min(200, len(merged)), random_state=0)
    obs_arr = obs[["well_idx", "period_index", "season_index", "depth_m"]]
    for row in sample.itertuples():
        same_season = obs_arr[(obs_arr["well_idx"] == row.well_idx) &
                              (obs_arr["season_index"] == row.target_season_index) &
                              (obs_arr["period_index"] <= row.origin_period)]
        assert len(same_season) > 0
        expected = same_season.sort_values("period_index")["depth_m"].iloc[-1]
        assert np.isclose(row.pred_seasonal_persistence, expected, atol=1e-4)


def test_predictions_invariant_to_future_perturbation(
        cfg, obs, examples, split_result):
    """Baselines (incl. train-only regional medians) must not read the future:
    perturbing all periods AFTER the training cutoff changes no prediction for
    examples whose origin is within the training window."""
    cut = cfg.train_cutoff_period            # 75 = Nov-2018
    base = _predictions(cfg, obs, examples, split_result)
    pert = _predictions(cfg, perturb_future(obs, cut), examples, split_result)

    in_window = examples.loc[examples["origin_period"] <= cut,
                             ["example_id", "origin_period"]]
    b = base.merge(in_window, on="example_id", validate="one_to_one")
    p = pert.merge(in_window, on="example_id", validate="one_to_one")
    assert len(b) > 0
    for col in [c for c in base.columns if c != "example_id"]:
        bv = b[col].to_numpy(dtype=np.float64)
        pv = p[col].to_numpy(dtype=np.float64)
        assert np.array_equal(bv, pv, equal_nan=True), \
            f"prediction {col} changed when the future was perturbed"


def test_regional_median_uses_training_data_only(
        cfg, obs, examples, split_result):
    """Perturbing VAL/TEST-period observations must not change the
    train_regional_median predictions at all (they are train-fitted)."""
    cut = cfg.train_cutoff_period
    base = _predictions(cfg, obs, examples, split_result)
    pert = _predictions(cfg, perturb_future(obs, cut), examples, split_result)
    for col in ("pred_train_regional_median", "pred_train_regional_median_groups",
                "pred_train_regional_median_blocks"):
        assert np.allclose(base[col], pert[col], equal_nan=True), col


def test_trend_fallbacks_are_deterministic(cfg, obs, examples, split_result):
    p1 = _predictions(cfg, obs, examples, split_result)
    p2 = _predictions(cfg, obs, examples, split_result)
    for col in [c for c in p1.columns if c != "example_id"]:
        assert np.array_equal(p1[col].to_numpy(), p2[col].to_numpy(),
                              equal_nan=True), col


def test_evaluation_reports_both_weightings(cfg, obs, examples, split_result):
    """Metrics come back both observation-weighted and well-weighted
    (GW2 addendum #3)."""
    from gw2.baselines import compute_predictions, run_evaluation
    predictions = compute_predictions(cfg, obs, examples,
                                     split_result["partitions"])
    rep = run_evaluation(cfg, examples, predictions,
                         split_result["manifests"], {})
    hp = rep["protocols"]["temporal|val"]["metrics_by_horizon"]["h1"]
    entry = hp["baselines"]["persistence"]
    mw = entry["native"]["metrics_observation_weighted"]
    ww = entry["native"]["metrics_well_weighted"]
    assert "mae" in mw and "rmse" in mw and "mean_signed_error" in mw
    assert "mae_well_weighted" in ww and "n_wells" in ww
    assert ww["n_wells"] > 0
    # coverage is reported, never silently dropped
    assert "coverage" in entry["native"]


def test_evaluation_counts_cover_all_eligible_examples(cfg, obs, examples,
                                                       split_result):
    from gw2.baselines import compute_predictions, run_evaluation
    predictions = compute_predictions(cfg, obs, examples,
                                     split_result["partitions"])
    rep = run_evaluation(cfg, examples, predictions,
                         split_result["manifests"], {})
    hp = rep["protocols"]["temporal|val"]["metrics_by_horizon"]["h1"]
    eligible = hp["n_eligible"]
    # every baseline's evaluated count is at most the eligible population
    # (common-support rows are a subset, recorded explicitly)
    assert hp["n_common_support"] <= eligible
    for b, e in hp["baselines"].items():
        assert e["native"]["n_predicted"] <= eligible
