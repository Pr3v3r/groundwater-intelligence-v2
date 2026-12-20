"""Training-only preprocessing tests (GW2 addendum: no val/test influence)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd


def _train_examples(cfg, examples, manifests, protocol="temporal"):
    man = manifests[protocol]
    train_ids = set(man.loc[man["split"] == "train", "example_id"])
    return examples[examples["example_id"].isin(train_ids)]


def _val_examples(cfg, examples, manifests, protocol="temporal"):
    man = manifests[protocol]
    val_ids = set(man.loc[man["split"] == "val", "example_id"])
    return examples[examples["example_id"].isin(val_ids)]


def test_preprocessing_fit_counts_match_train_split(cfg, examples, manifests):
    from gw2.preprocess import fit_protocol_preprocessing
    train = _train_examples(cfg, examples, manifests)
    art = fit_protocol_preprocessing(cfg, train)
    assert art["n_train_examples"] == len(train)
    assert art["fit_on"] == "training split examples only"


def test_preprocessing_invariant_to_validation_perturbation(
        cfg, examples, manifests):
    """Perturbing every validation example must not change a single fitted
    artifact: the fit reads only manifest-selected TRAIN rows."""
    from gw2.preprocess import fit_protocol_preprocessing
    train = _train_examples(cfg, examples, manifests)
    val = _val_examples(cfg, examples, manifests)
    assert len(val) > 0, "need validation examples for a meaningful test"

    base = fit_protocol_preprocessing(cfg, train)

    # perturb validation rows inside the full example table, then re-select
    # the training split exactly as run_preprocess does
    all_ex = examples.copy()
    val_mask = all_ex["example_id"].isin(set(val["example_id"]))
    all_ex.loc[val_mask, "depth_current"] = (
        all_ex.loc[val_mask, "depth_current"].to_numpy(np.float32)
        + np.float32(999.0))
    man = manifests["temporal"]
    train_ids = set(man.loc[man["split"] == "train", "example_id"])
    reselected = all_ex[all_ex["example_id"].isin(train_ids)]
    pert = fit_protocol_preprocessing(cfg, reselected)

    assert pert["n_train_examples"] == len(train)  # val rows not counted
    for col, stats in base["numeric"].items():
        other = pert["numeric"][col]
        assert stats["n"] == other["n"], col
        if stats["mean"] is not None:
            assert np.isclose(stats["mean"], other["mean"], equal_nan=True), col
            assert np.isclose(stats["std"], other["std"], equal_nan=True), col
    for col, cat in base["categorical"].items():
        assert cat["frequencies"] == pert["categorical"][col]["frequencies"], col
    for key in base["thresholds"]:
        a, b = base["thresholds"][key], pert["thresholds"][key]
        if isinstance(a, float):
            assert (np.isnan(a) and np.isnan(b)) or a == b, key
        else:
            assert a == b, key


def test_thresholds_are_train_fitted_quantiles(cfg, examples, manifests):
    from gw2.preprocess import fit_protocol_preprocessing
    train = _train_examples(cfg, examples, manifests)
    art = fit_protocol_preprocessing(cfg, train)
    thr = art["thresholds"]
    assert thr["large_decline_quantile"] == cfg.subgroups.large_decline_quantile
    assert thr["deep_depth_quantile"] == cfg.subgroups.deep_depth_quantile
    # documented sign convention
    assert "positive = increasing depth = decline" in thr["large_decline_sign_convention"]
    # sparse-history threshold is a documented physical criterion, not fitted
    assert thr["sparse_history_max_obs"] == cfg.subgroups.sparse_history_max_obs

    annual = train.loc[train["horizon"] == 4, "change_target"].dropna()
    if len(annual):
        expected = float(np.quantile(annual.to_numpy(np.float64),
                                     cfg.subgroups.large_decline_quantile))
        assert np.isclose(thr["large_decline_threshold_m"], expected)


def test_unseen_category_maps_to_unk(cfg, examples, manifests):
    """Frequency maps carry an explicit unseen-value policy."""
    from gw2.preprocess import fit_protocol_preprocessing
    train = _train_examples(cfg, examples, manifests)
    art = fit_protocol_preprocessing(cfg, train)
    for col, cat in art["categorical"].items():
        assert cat["unseen_value_frequency"] == 0.0
        assert cat["n_categories"] == len(cat["frequencies"])
