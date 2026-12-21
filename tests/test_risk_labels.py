"""GW2.5 Part B tests — experimental decline labels, their audit (B1),
development-only classification baselines (B2), three-year deterioration
feasibility (B3) and the concept definitions (B4).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# label construction
# ---------------------------------------------------------------------------
def test_missing_outcomes_are_unknown_never_negative(cfg, examples, manifests):
    """A missing annual outcome is NaN (unknown) — never the negative class."""
    from gw2.risk_labels import _scope_label_frame

    doctored = examples.copy()
    h4 = doctored["horizon"] == 4
    n = int(h4.sum())
    assert n > 0
    # blank out the outcomes of the first 10 annual examples
    idx = doctored.index[h4][:10]
    doctored.loc[idx, "change_target"] = np.nan
    frame = _scope_label_frame(cfg, doctored, manifests, "temporal", "train")
    assert frame is not None
    blanked = frame.loc[frame["example_id"].isin(
        doctored.loc[idx, "example_id"])]
    assert len(blanked) == len(idx)
    for name, _ in cfg.risk.label_thresholds_m:
        assert blanked[name].isna().all(), f"{name} encoded a missing outcome"
        # the rest of the population is still labelled 0/1
        rest = frame.loc[~frame["example_id"].isin(blanked["example_id"])]
        assert set(np.unique(rest[name].dropna())) <= {0.0, 1.0}


def test_labels_follow_the_decline_sign_convention(cfg, examples, manifests):
    from gw2.risk_labels import _scope_label_frame

    frame = _scope_label_frame(cfg, examples, manifests, "temporal", "train")
    change = frame["annual_change_m"].to_numpy(np.float64)
    for name, thr in cfg.risk.label_thresholds_m:
        lab = frame[name].to_numpy(np.float64)
        assert np.array_equal(lab, (change >= float(thr)).astype(np.float64),
                              equal_nan=True), name
    # positive change = increasing depth = decline, so the 0.5 m label is a
    # superset of the 2.0 m label
    assert (frame["annual_decline_20m"].fillna(0) <=
            frame["annual_decline_10m"].fillna(0)).all()
    assert (frame["annual_decline_10m"].fillna(0) <=
            frame["annual_decline_05m"].fillna(0)).all()


def test_primary_label_is_the_provisional_one(cfg):
    assert cfg.risk.primary_label == "annual_decline_10m"
    assert cfg.risk.primary_threshold_m == 1.0
    assert dict(cfg.risk.label_thresholds_m)["annual_decline_10m"] == 1.0
    assert "NOT official CGWB" in cfg.risk.disclaimer


# ---------------------------------------------------------------------------
# B1 — training-only label audit
# ---------------------------------------------------------------------------
def test_label_audit_is_training_only(cfg, obs, examples, manifests, tmp_path):
    from gw2.risk_labels import label_audit

    c = cfg.__class__()
    c.paths.output_dir = str(tmp_path / "risk_audit")
    audit = label_audit(c, obs, examples, manifests)

    assert audit["training_only"] is True
    assert audit["test_splits_inspected"] is False
    assert audit["primary_scope"] == "temporal|train"
    for key, entry in audit["scopes"].items():
        assert "|test" not in key, "test outcomes must never be inspected"
        assert entry["role"] in ("primary", "training_only_reference",
                                 "predefined_robustness_check")
        for name, _ in c.risk.label_thresholds_m:
            b = entry["by_threshold"][name]
            assert b["n_positive"] + b["n_negative"] == b["n_labeled"]

    # validation is used only as a robustness check
    assert audit["scopes"]["temporal|val"]["role"] == "predefined_robustness_check"

    # missing outcomes on the FULL origin population
    miss = audit["missing_outcomes_full_origin_population"]
    assert miss["n_origins"] == len(obs)
    assert miss["n_with_annual_outcome"] + miss["n_missing_annual_outcome"] == len(obs)
    assert "never encoded as the negative class" in miss["policy"]

    # recommendation on interpretability / coverage grounds
    rec = audit["recommendation"]
    assert rec["recommended_primary_label"] in dict(c.risk.label_thresholds_m)
    assert rec["threshold_m"] == dict(c.risk.label_thresholds_m)[
        rec["recommended_primary_label"]]


def test_label_audit_extreme_contribution_and_threshold_sensitivity(
        cfg, obs, examples, manifests):
    from gw2.risk_labels import label_audit

    audit = label_audit(cfg, obs, examples, manifests)
    sens = audit["threshold_sensitivity"]
    assert set(sens) == {"annual_decline_05m", "annual_decline_10m",
                         "annual_decline_20m"}
    # a stricter threshold never raises prevalence
    prev = [sens[k]["prevalence"] for k in
            ("annual_decline_05m", "annual_decline_10m", "annual_decline_20m")]
    assert prev[0] >= prev[1] >= prev[2]

    ext = audit["extreme_observation_contribution"]
    for name, entry in ext.items():
        assert 0.0 <= entry["share_of_positives_from_top10"] <= 1.0
        assert entry["n_after_dropping_top1pct"] < entry["n_positive"] + 10**9
        assert entry["prevalence_after_dropping_top1pct_changes"] <= 1.0

    # subgroup prevalence is reported for the required dimensions
    by = audit["prevalence_by"]
    for dim in ("target_year", "target_season", "state", "agency",
                "history_at_origin", "qc_population"):
        assert dim in by, dim


# ---------------------------------------------------------------------------
# B2 — development-only classification baselines
# ---------------------------------------------------------------------------
def _predictions(cfg, obs, examples, split_result):
    from gw2.baselines import compute_predictions
    return compute_predictions(cfg, obs, examples, split_result["partitions"])


def _risk_cfg(cfg, tmp_path):
    """Synthetic magnitudes are small (seasonal slopes of 0.01-0.08 m), so the
    1.0 m primary threshold yields no positive class.  The test lowers the
    threshold so both classes exist; the label machinery is identical."""
    c = cfg.__class__()
    c.paths.output_dir = str(tmp_path / "risk_out")
    c.risk.primary_threshold_m = 0.15
    return c


def test_classification_baselines_report_all_required_metrics(
        cfg, obs, examples, split_result, tmp_path):
    from gw2.risk_labels import classification_baselines

    c = _risk_cfg(cfg, tmp_path)
    pred = _predictions(cfg, obs, examples, split_result)
    rep = classification_baselines(c, examples, split_result["manifests"],
                                   pred, obs)
    assert rep["development_only"] is True
    assert rep["test_splits_inspected"] is False
    assert rep["calibrated_probability_claims"] is False

    assert "temporal|val" in rep["scopes"]
    scope = rep["scopes"]["temporal|val"]
    pop = scope["population"]
    assert pop["n_common_population"] + pop["n_excluded"] == pop["n_examples_in_split"]

    expected = {"train_prevalence", "majority_class", "previous_same_season_status",
                "historical_decline_frequency", "historical_trend_warning",
                "regression_derived_warning"}
    assert set(scope["baselines"]) == expected
    ns = {e["n"] for e in scope["baselines"].values()}
    assert len(ns) == 1, "every baseline must be evaluated on identical rows"
    assert ns.pop() == pop["n_common_population"]

    for name, e in scope["baselines"].items():
        t = e["thresholded"]
        assert {"precision", "recall", "f1", "balanced_accuracy",
                "confusion_matrix"} <= set(t)
        assert t["tp"] + t["fp"] + t["fn"] + t["tn"] == e["n"]
        if name in ("train_prevalence", "historical_decline_frequency"):
            assert e["brier_score"] is not None, name
            assert e["score_type"].startswith("probability-like")
        else:
            assert e["brier_score"] is None, name
        if name != "majority_class":
            assert e["average_precision"] is not None
            assert e["roc_auc"] is not None
            assert 0.0 <= e["roc_auc"] <= 1.0
        assert "NOT a probability" in e["score_type"] or \
            e["score_type"].startswith("probability-like")

    # no test split is ever part of the evaluation
    for key in rep["scopes"]:
        assert not key.endswith("|test")


def test_exclusion_breakdown_reconciles_for_every_scope(
        cfg, obs, examples, split_result, tmp_path):
    """Q1: every excluded row is attributed to exactly one reason, and the
    exclusive breakdown sums exactly to n_excluded in every scope."""
    from gw2.risk_labels import EXCLUSION_REASONS, classification_baselines

    c = _risk_cfg(cfg, tmp_path)
    pred = _predictions(cfg, obs, examples, split_result)
    rep = classification_baselines(c, examples, split_result["manifests"], pred, obs)
    assert rep["scopes"], "no scopes evaluated"
    for key, scope in rep["scopes"].items():
        pop = scope["population"]
        bd = pop["exclusion_breakdown"]
        assert set(bd) == set(EXCLUSION_REASONS), key
        assert sum(bd.values()) == pop["n_excluded"], key
        assert (pop["n_common_population"] + pop["n_excluded"]
                == pop["n_examples_in_split"]), key
        # population ladder: complete >= labeled >= common
        assert (pop["n_common_population"]
                <= pop["n_labeled_complete_population"]
                <= pop["n_examples_in_split"]), key
        avail = pop["input_availability"]
        for col, n in avail.items():
            if col.startswith("n_"):
                assert 0 <= n <= pop["n_examples_in_split"], (key, col)
        # each baseline must carry an explicit score definition
        for name, e in scope["baselines"].items():
            assert e["score_definition"], (key, name)


def test_complete_population_evaluation_with_documented_fallbacks(
        cfg, obs, examples, split_result, tmp_path):
    """Q1: the complete-population view scores every labeled row, using the
    documented train-only fallback exactly where a native score is missing."""
    from gw2.risk_labels import (COMPLETE_POPULATION_FALLBACK,
                                 PROBABILITY_LIKE_SCORES,
                                 classification_baselines)

    c = _risk_cfg(cfg, tmp_path)
    pred = _predictions(cfg, obs, examples, split_result)
    rep = classification_baselines(c, examples, split_result["manifests"], pred, obs)
    for key, scope in rep["scopes"].items():
        n_complete = scope["population"]["n_labeled_complete_population"]
        complete = scope["complete_population_evaluation"]
        assert set(complete) == set(scope["baselines"]), key
        for name, e in complete.items():
            assert e["n"] == n_complete, (key, name)
            assert e["n_native_score"] + e["n_fallback_score"] == n_complete, \
                (key, name)
            t = e["thresholded"]
            assert t["tp"] + t["fp"] + t["fn"] + t["tn"] == n_complete, (key, name)
            assert e["score_definition"], (key, name)
            if e["n_fallback_score"] > 0:
                assert e["fallback_policy"] == COMPLETE_POPULATION_FALLBACK, \
                    (key, name)
            else:
                assert e["fallback_policy"].startswith("none needed"), (key, name)
            # Brier only where the score is a genuine proportion — in BOTH views
            if name in PROBABILITY_LIKE_SCORES:
                assert e["brier_score"] is not None, (key, name)
                assert scope["baselines"][name]["brier_score"] is not None, name
            else:
                assert e["brier_score"] is None, (key, name)
                assert scope["baselines"][name]["brier_score"] is None, name


def test_constant_score_ap_equals_prevalence_and_brier_closed_form():
    """Q2: for a CONSTANT score AP is exactly the observed prevalence, ROC-AUC
    is exactly 0.5, and Brier equals the analytic p^2 - 2 p pi + pi."""
    from gw2.metrics import average_precision, brier_score, roc_auc

    rng = np.random.default_rng(7)
    y = (rng.random(5000) < 0.37).astype(np.int64)
    pi = float(y.mean())
    const = np.full(len(y), pi, dtype=np.float64)
    assert average_precision(y, const) == pi          # exact, not approximate
    assert roc_auc(y, const) == 0.5                   # exact
    p = 0.24687625957275292
    assert brier_score(y, np.full(len(y), p)) == pytest.approx(
        p * p - 2.0 * p * pi + pi, abs=1e-14)


def test_train_prevalence_baseline_is_constant_exactly_through_pipeline(
        cfg, obs, examples, split_result, tmp_path):
    """Q2: through the real code path, the train-prevalence baseline's AP equals
    the observed prevalence of the identical population exactly, ROC is 0.5, and
    its Brier matches the analytic closed form — in both population views."""
    from gw2.risk_labels import classification_baselines

    c = _risk_cfg(cfg, tmp_path)
    pred = _predictions(cfg, obs, examples, split_result)
    rep = classification_baselines(c, examples, split_result["manifests"], pred, obs)
    for key, scope in rep["scopes"].items():
        e = scope["baselines"]["train_prevalence"]
        pi = e["prevalence"]
        assert e["average_precision"] == pi, key          # exact equality
        assert e["roc_auc"] == 0.5, key
        p = scope["train_prevalence"]
        assert e["brier_score"] == pytest.approx(
            p * p - 2.0 * p * pi + pi, abs=1e-14), key
        # identical claim holds on the complete labeled population
        ec = scope["complete_population_evaluation"]["train_prevalence"]
        assert ec["average_precision"] == ec["prevalence"], key
        assert ec["roc_auc"] == 0.5, key


def test_regression_derived_warning_score_is_explicit_continuous_change(
        cfg, obs, examples, split_result, tmp_path):
    """Q2: the score behind regression_derived_warning AP/ROC is named
    explicitly as the continuous predicted annual change (metres)."""
    from gw2.risk_labels import classification_baselines

    c = _risk_cfg(cfg, tmp_path)
    pred = _predictions(cfg, obs, examples, split_result)
    rep = classification_baselines(c, examples, split_result["manifests"], pred, obs)
    for key, scope in rep["scopes"].items():
        e = scope["baselines"]["regression_derived_warning"]
        assert "pred_historical_trend - depth_current" in e["score_definition"]
        assert "CONTINUOUS" in e["score_definition"]
        # a genuine continuous score: AP/ROC defined and a finite non-empty range
        assert e["average_precision"] is not None, key
        assert e["roc_auc"] is not None, key
        lo, hi = e["score_range"]
        assert np.isfinite(lo) and np.isfinite(hi) and hi > lo, key
        # not a probability -> no Brier score
        assert e["brier_score"] is None
        # complete-population view uses the same native score everywhere the
        # score exists (its fallback chain makes it near-universal)
        ec = scope["complete_population_evaluation"]["regression_derived_warning"]
        assert ec["n_native_score"] >= e["n"], (key, ec["n_native_score"], e["n"])


def test_classification_prediction_table_is_written(cfg, obs, examples, split_result):
    import pathlib

    from gw2.risk_labels import classification_baselines

    pred = _predictions(cfg, obs, examples, split_result)
    classification_baselines(cfg, examples, split_result["manifests"], pred, obs)
    path = pathlib.Path(cfg.output_dir) / "risk" / "risk_predictions_development.csv.gz"
    assert path.exists()
    table = pd.read_csv(path)
    assert "y_primary" in table.columns
    assert set(table["scope"].str.endswith("|test")) == {False}


# ---------------------------------------------------------------------------
# B3 — three-year same-season deterioration feasibility
# ---------------------------------------------------------------------------
def test_sustained_deterioration_feasibility(cfg, obs):
    from gw2.risk_labels import sustained_deterioration_feasibility

    rep = sustained_deterioration_feasibility(cfg, obs)
    assert rep["n_eligible_origins"] >= 0
    assert rep["n_eligible_wells"] >= 0
    cov = rep["coverage_of_temporal_training_origins"]
    assert cov["n_eligible"] <= cov["n_training_window_origins"]
    assert cov["adequate"] in (True, False)
    assert "adequacy_criteria" in cov
    # the recommendation never forces an inadequate target
    if not cov["adequate"]:
        assert "do not force" in rep["recommendation"]
    else:
        assert "adequate" in rep["recommendation"]
    for entry in rep["by_training_cutoff"].values():
        assert entry["n_eligible_origins_with_complete_window"] >= 0
        assert entry["prevalence"] == entry["prevalence"]  # not a crash


# ---------------------------------------------------------------------------
# B4 — concept definitions
# ---------------------------------------------------------------------------
def test_design_definitions_are_explicit_and_disclaimed(cfg):
    from gw2.risk_labels import design_definitions

    rep = design_definitions(cfg)
    concepts = rep["concepts"]
    for key in ("annual_decline_event", "sustained_deterioration",
                "storage_depletion", "extraction_based_cgwb_categories",
                "relationship"):
        assert key in concepts
    assert "NOT official CGWB" in rep["disclaimer"]
    assert "No external or fabricated validation" in rep["validation_statement"]
    assert "cannot" in concepts["storage_depletion"] or \
        "not a storage measurement" in concepts["storage_depletion"]


# ---------------------------------------------------------------------------
# classification metric implementations (cross-checked against scikit-learn)
# ---------------------------------------------------------------------------
def test_classification_metrics_match_sklearn():
    sklearn = pytest.importorskip("sklearn.metrics")
    from gw2.metrics import average_precision, brier_score, roc_auc

    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.3).astype(np.int64)
    # ties on purpose (hard indicators / frequencies)
    score = np.round(rng.random(500), 1)
    score[y == 1] = np.round(score[y == 1], 1)

    assert average_precision(y, score) == pytest.approx(
        sklearn.average_precision_score(y, score), abs=1e-12)
    assert roc_auc(y, score) == pytest.approx(
        sklearn.roc_auc_score(y, score), abs=1e-12)
    prob = np.clip(score, 0.01, 0.99)
    assert brier_score(y, prob) == pytest.approx(
        sklearn.brier_score_loss(y, prob), abs=1e-12)

    # undefined cases are reported as None, not as 0 or 1
    assert average_precision(np.zeros(5, dtype=int), score[:5]) is None
    assert roc_auc(np.ones(5, dtype=int), score[:5]) is None


def test_binary_classification_metrics_confusion_matrix_layout():
    from gw2.metrics import binary_classification_metrics

    y = np.array([1, 1, 0, 0, 1])
    p = np.array([1, 0, 0, 1, 1])
    m = binary_classification_metrics(y, p)
    assert m["tp"] == 2 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 1
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    # balanced accuracy = mean(sensitivity, specificity)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_no_prior_history_label_in_subgroups(cfg, obs, examples, split_result):
    from gw2.baselines import compute_predictions, subgroup_metrics

    pred = compute_predictions(cfg, obs, examples, split_result["partitions"])
    merged = examples.merge(pred, on="example_id", validate="one_to_one")
    sub = subgroup_metrics(merged, {"persistence": "pred_persistence"}, {})
    vals = set(sub.loc[sub["subgroup_dimension"] == "history_availability_at_origin",
                       "subgroup_value"])
    assert vals <= {"with_history", "no_prior_history"}
    assert "cold_start_unmonitored" not in set(sub["subgroup_value"])
