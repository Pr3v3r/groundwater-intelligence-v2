"""Leakage-aware QC tests (GW2 Task 5)."""

from __future__ import annotations

import numpy as np


def test_qc_removes_nothing(cfg, obs, flags):
    assert len(flags) == len(obs)
    assert set(flags["canonical_well_id"]) <= set(obs["canonical_well_id"])


def test_negatives_and_zeros_flagged_not_removed(cfg, obs, flags):
    neg = obs["depth_m"] < 0
    assert neg.any(), "synthetic data should include negatives if present in source"
    joined = obs[["canonical_well_id", "period_index", "depth_m"]].merge(
        flags[["canonical_well_id", "period_index", "flag_negative", "flag_zero"]],
        on=["canonical_well_id", "period_index"], validate="one_to_one")
    assert (joined.loc[joined["depth_m"] < 0, "flag_negative"]).all()
    # flagged rows remain in the population
    assert len(joined) == len(obs)


def test_structural_validation_rejects_bad_coordinates(cfg, obs):
    import pytest
    from gw2.qc import QCError, run_qc
    bad = obs.copy()
    bad.loc[bad.index[:5], "latitude"] = 999.0
    with pytest.raises(QCError):
        run_qc(cfg, bad)


def test_training_rules_invariant_to_future_perturbation(cfg, obs):
    """GW2 A2/GW2.5 A1: statistical QC rules are fitted on the scope's
    training observations only; perturbing periods after that scope's cutoff
    must not change the fit."""
    from gw2.qc import fit_statistical_rules
    from tests.conftest import perturb_future

    cut = cfg.train_cutoff_period              # 75 = Nov-2018
    mask = (obs["period_index"].to_numpy() <= cut)
    fit1 = fit_statistical_rules(obs, cfg, mask, "temporal")["rules"]
    fit2 = fit_statistical_rules(perturb_future(obs, cut), cfg,
                                 mask, "temporal")["rules"]
    for key in ("global_quantile_low", "global_quantile_high",
                "n_train_observations", "n_wells_with_robust_rule"):
        assert fit1[key] == fit2[key], f"QC rule {key} changed with future data"


def test_qc_clean_is_a_label_not_a_filter(cfg, obs, flags):
    """QC-clean population is reported, never silently dropped."""
    n_clean = int(flags["qc_clean"].sum())
    assert 0 < n_clean <= len(flags)
    assert flags["qc_flag_mask"].notna().all()
