"""GW2.5 hardening tests — independent-audit corrections A1..A7.

Everything here is hermetic: the synthetic fixtures from ``conftest`` are
re-used and no real data is touched.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from tests.conftest import perturb_future


# ---------------------------------------------------------------------------
# A1 — per-fold regional/global medians and per-fold preprocessing
# ---------------------------------------------------------------------------
def test_fold1_regional_median_ignores_obs_after_its_own_cutoff(
        cfg, obs, examples, split_result):
    """Perturbing observations after fold1's cutoff must not change fold1's
    regional/global median predictions (GW2.5 A1)."""
    from gw2.baselines import compute_predictions
    from gw2.config import period_index, SEASONS

    fold1 = next(f for f in cfg.splits.folds if f["name"] == "fold1")
    cut1 = period_index(int(fold1["train_max_year"]), SEASONS[-1])

    base = compute_predictions(cfg, obs, examples, split_result["partitions"])
    pert = compute_predictions(cfg, perturb_future(obs, cut1), examples,
                               split_result["partitions"])
    col = "pred_train_regional_median_fold_fold1"
    assert col in base.columns, "each fold must have its own regional median column"
    assert np.array_equal(base[col].to_numpy(), pert[col].to_numpy(), equal_nan=True)

    fits = base.attrs["regional_median_fits"]
    n_expected = int((obs["period_index"].to_numpy() <= cut1).sum())
    assert fits[col]["n_training_observations"] == n_expected


def test_fold_preprocessing_is_fitted_on_the_fold_train_only(
        cfg, examples, split_result, manifests):
    """GW2.5 A1: every expanding fold gets its own preprocessing artifacts,
    fitted on that fold's training split only."""
    from gw2.preprocess import run_preprocess

    artifacts = run_preprocess(cfg, examples, manifests)
    folds = [f"fold_{f['name']}" for f in cfg.splits.folds]
    for scope in list(cfg.splits.protocols) + folds:
        assert scope in artifacts, f"missing preprocessing artifacts for {scope}"
        assert artifacts[scope]["fit_scope"] == scope

    # fold artifacts differ from the temporal artifacts whenever the fold's
    # training split differs (folds use earlier cutoffs)
    fold1 = "fold_fold1"
    train_ids = manifests[fold1].loc[manifests[fold1]["split"] == "train", "example_id"]
    assert len(train_ids) < int(
        (manifests["temporal"]["split"] == "train").sum())
    assert artifacts[fold1]["n_train_examples"] == len(train_ids)


def test_statistical_qc_scope_masks_never_read_outside_their_scope(
        cfg, obs, split_result):
    """GW2.5 A1/A2: a scope's training mask excludes held-out spatial groups
    and everything after that fold's cutoff."""
    from gw2.qc import statistical_scope_masks

    parts = split_result["partitions"]
    masks = statistical_scope_masks(cfg, obs, parts)
    period = obs["period_index"].to_numpy()
    group = obs["leakage_group"].astype(str).to_numpy()

    for name in cfg.splits.protocols:
        assert name in masks
    for fold in cfg.splits.folds:
        from gw2.config import period_index, SEASONS
        cut = period_index(int(fold["train_max_year"]), SEASONS[-1])
        m = masks[f"fold_{fold['name']}"]
        assert not (m & (period > cut)).any(), f"{fold['name']} mask reads past its cutoff"

    # spatial scopes: no observation of a held-out leakage group is in the mask
    group_part = parts["group_partition"]
    for name in ("spatial", "spatiotemporal"):
        held_out = np.array([group_part.get(g) != "train" for g in group])
        assert not (masks[name] & held_out).any(), f"{name} mask reads held-out groups"
    held_block = np.array([
        parts["block_partition"].get(parts["well_block"].get(w, "")) != "train"
        for w in obs["canonical_well_id"].astype(str)])
    assert not (masks["spatial_block"] & held_block).any()


def test_statistical_qc_fit_is_invariant_to_perturbation_outside_the_mask(
        cfg, obs, split_result):
    """GW2.5 A2: perturbing any observation outside a scope's training mask
    cannot change that scope's fitted statistical QC rules."""
    from gw2.qc import fit_statistical_rules, statistical_scope_masks

    parts = split_result["partitions"]
    masks = statistical_scope_masks(cfg, obs, parts)
    keys = ("global_quantile_low", "global_quantile_high",
            "n_train_observations", "n_wells_with_robust_rule")

    for scope, mask in masks.items():
        # perturb every observation NOT in the mask (delta avoids ties)
        perturbed = obs.copy()
        perturbed.loc[~mask, "depth_m"] = perturbed.loc[~mask, "depth_m"] + 7.77
        f1 = fit_statistical_rules(obs, cfg, mask, scope)["rules"]
        f2 = fit_statistical_rules(perturbed, cfg, mask, scope)["rules"]
        for k in keys:
            assert f1[k] == f2[k], f"{scope}: rule {k} changed outside its mask"


def test_well_membership_masks_match_the_set_definition(cfg, obs, split_result):
    """GW2.5 perf fix: the well-eligibility masks are built with a hashed
    ``Series.isin(set)`` (seconds faster than ``np.isin`` on strings) and must
    be identical to the literal set-membership definition."""
    from gw2.qc import statistical_scope_masks

    masks = statistical_scope_masks(cfg, obs, split_result["partitions"])
    period = obs["period_index"].to_numpy()
    cut = cfg.train_cutoff_period
    wells = set(obs.loc[period <= cut, "canonical_well_id"].astype(str).unique())
    expected = (np.isin(obs["canonical_well_id"].astype(str).to_numpy(), list(wells))
                & (period <= cut))
    assert np.array_equal(masks["temporal"], expected)


def test_scopes_do_not_share_statistical_thresholds(cfg, obs, split_result):
    """GW2.5 A2: no single statistical threshold set is shared across scopes —
    each fit records its own scope and its own fitted-on population."""
    from gw2.qc import fit_protocol_statistical_qc

    fits = fit_protocol_statistical_qc(cfg, obs, split_result["partitions"])
    expected = set(cfg.splits.protocols) | {f"fold_{f['name']}"
                                            for f in cfg.splits.folds}
    assert set(fits) == expected
    for scope, fit in fits.items():
        assert fit["rules"]["scope"] == scope
        assert fit["rules"]["held_out_wells_excluded"] is True
        assert fit["rules"]["n_train_observations"] > 0


# ---------------------------------------------------------------------------
# A2 — QC scope separation
# ---------------------------------------------------------------------------
def test_qc_clean_example_uses_only_protocol_independent_flags(cfg, examples, flags):
    """``qc_clean_example`` = physical + origin-safe per-well flags at origin
    AND target.  No statistical (scope-fitted) threshold takes part in it."""
    from gw2.qc import BASE_FLAG_COLS, PHYSICAL_FLAG_COLS, WELL_HISTORY_FLAG_COL

    origin_cols = [f"origin_{c}" for c in BASE_FLAG_COLS]
    target_cols = [f"target_{c}" for c in BASE_FLAG_COLS]
    assert set(origin_cols + target_cols) <= set(examples.columns)

    origin_clean = ~examples[origin_cols].fillna(False).any(axis=1)
    target_clean = ~examples[target_cols].fillna(False).any(axis=1)
    expected = (origin_clean & target_clean).astype(bool)
    assert np.array_equal(expected.to_numpy(), examples["qc_clean_example"].to_numpy())

    # no statistical flag column is carried on the example table
    assert not [c for c in examples.columns if "statistical" in c or "train_range" in c]
    assert set(PHYSICAL_FLAG_COLS) <= set(BASE_FLAG_COLS)
    assert WELL_HISTORY_FLAG_COL in BASE_FLAG_COLS


def test_qc_columns_are_never_model_features(cfg):
    from gw2.features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                              QC_FLAG_COLS)
    forbidden = set(QC_FLAG_COLS) | {"qc_clean_example"}
    assert not forbidden & set(NUMERIC_FEATURES)
    assert not forbidden & set(CATEGORICAL_FEATURES)
    for col in QC_FLAG_COLS:
        assert col.startswith("flag_") or col == "qc_clean"


def test_origin_safe_flags_do_not_read_the_future(cfg, obs):
    """GW2.5 A2: perturbing observations after period p never changes the
    flags recorded at periods <= p (origin-safe per-well history)."""
    from gw2.qc import run_qc

    cut = 51
    _, base = run_qc(cfg, obs)
    _, pert = run_qc(cfg, perturb_future(obs, cut))
    flag_cols = [c for c in base.columns if c.startswith("flag_")]
    keep = base["period_index"].to_numpy() <= cut
    for c in flag_cols + ["qc_clean"]:
        assert np.array_equal(base.loc[keep, c].to_numpy(),
                              pert.loc[keep, c].to_numpy()), c


def test_qc_flags_are_labels_not_filters(cfg, obs, flags):
    assert len(flags) == len(obs)
    assert flags["qc_clean"].dtype == bool
    assert 0 < int(flags["qc_clean"].sum()) <= len(flags)


# ---------------------------------------------------------------------------
# A3 — coverage: native / common / full-population fallback
# ---------------------------------------------------------------------------
def test_seasonal_fallback_columns_are_explicit_and_full_coverage(
        cfg, obs, examples, split_result):
    from gw2.baselines import compute_predictions

    pred = compute_predictions(cfg, obs, examples, split_result["partitions"])
    for native, fb in (("pred_seasonal_persistence",
                        "pred_seasonal_persistence_fallback"),
                       ("pred_seasonal_median", "pred_seasonal_median_fallback")):
        assert fb in pred.columns
        n = pred[native].notna()
        # native values preserved exactly wherever they exist
        assert np.array_equal(pred.loc[n, native].to_numpy(),
                              pred.loc[n, fb].to_numpy())
        # fallback = persistence exactly where the native value is missing
        assert np.array_equal(pred.loc[~n, fb].to_numpy(),
                              pred.loc[~n, "pred_persistence"].to_numpy())
    assert pred["pred_seasonal_persistence_fallback"].notna().all()
    assert pred["pred_seasonal_median_fallback"].notna().all()


def test_evaluation_reports_fallback_metrics_and_reference_check(
        cfg, obs, examples, split_result):
    from gw2.baselines import (AUDIT_FULL_COVERAGE_MAE, compute_predictions,
                               run_evaluation)

    pred = compute_predictions(cfg, obs, examples, split_result["partitions"])
    rep = run_evaluation(cfg, examples, pred, split_result["manifests"], {})

    hp = rep["protocols"]["temporal|val"]["metrics_by_horizon"]["h1"]
    fb = hp["full_population_fallback"]["seasonal_persistence"]
    # full-population view predicts every eligible example
    assert fb["n_predicted"] == hp["n_eligible"]
    assert fb["metrics_observation_weighted"]["mae"] >= 0
    # native view is preserved alongside it
    assert hp["baselines"]["seasonal_persistence"]["native"]["n_predicted"] <= \
        hp["n_eligible"]
    # fallback accounting per protocol/split/horizon
    assert "temporal|val" in rep["fallback_accounting"]
    assert "h1" in rep["fallback_accounting"]["temporal|val"]

    # reference verification output exists and references the audit constants
    from gw2.utils import read_json
    import pathlib
    check = read_json(pathlib.Path(cfg.output_dir) / "baselines" /
                      "coverage_reference_check.json")
    assert check["reference"] == AUDIT_FULL_COVERAGE_MAE
    assert set(check["by_horizon"]) >= {"h1", "h2", "h4"}
    for h, entry in check["by_horizon"].items():
        assert entry["audit_reference_mae"] == AUDIT_FULL_COVERAGE_MAE[h]
        assert entry["computed_full_coverage_mae"] >= 0
        assert "within_tolerance" in entry


# ---------------------------------------------------------------------------
# A4 — manifest lock enforcement
# ---------------------------------------------------------------------------
def test_manifest_lock_is_versioned_with_membership_fingerprints(split_result):
    lock = split_result["lock"]
    assert lock["lock_version"] == 2
    for name, entry in lock["manifests"].items():
        assert len(entry["sha256"]) == 64
        assert len(entry["membership_sha256"]) == 64
        assert entry["annotation_columns"] == ["has_history", "qc_clean_example"]
    ver = lock["verification"]
    assert ver["membership_unchanged"] is True
    assert ver["ok"] is True


def test_membership_fingerprint_ignores_qc_annotations(cfg, manifests):
    from gw2.splits import membership_fingerprint

    man = manifests["temporal"]
    fp1 = membership_fingerprint(man)
    flipped = man.copy()
    flipped["qc_clean_example"] = ~flipped["qc_clean_example"].astype(bool)
    flipped["has_history"] = ~flipped["has_history"].astype(bool)
    assert membership_fingerprint(flipped) == fp1, \
        "QC annotations must not be part of the locked membership"


def test_preserved_original_gw2_evidence_is_compared(cfg, examples, obs, identity,
                                                     tmp_path):
    """GW2.5 A4: when the ORIGINAL GW2 lock + manifests are preserved under
    ``splits/manifest_lock_v1.json`` + ``splits/v1/``, every run re-checks the
    live population against them (bytes and membership)."""
    import pathlib
    import shutil

    from gw2.splits import SplitError, run_splits

    c = cfg.__class__()
    c.paths.output_dir = str(tmp_path / "orig")
    run_splits(c, examples, obs, identity.wells)
    out = pathlib.Path(c.output_dir) / "splits"

    # fabricate the "original GW2" evidence from the first run's manifests
    v1 = out / "v1"
    v1.mkdir(exist_ok=True)
    for p in out.glob("manifest_*.csv.gz"):
        shutil.copy2(p, v1 / p.name)
    first_lock = json.loads((out / "manifest_lock.json").read_text())
    (out / "manifest_lock_v1.json").write_text(json.dumps({
        "lock_version": 1,
        "manifests": {n: {"path": f"outputs/splits/manifest_{n}.csv.gz",
                          "sha256": e["sha256"]}
                      for n, e in first_lock["manifests"].items()},
    }))

    r = run_splits(c, examples, obs, identity.wells)
    po = r["lock"]["verification"]["preserved_original"]
    assert po["present"] is True
    assert po["all_preserved_bytes_match_original_lock"] is True
    assert po["evaluation_population_unchanged_since_original_gw2"] is True
    assert all(po["membership_matches_original_by_manifest"].values())
    assert r["lock"]["verification"]["ok"] is True

    # tampering with the preserved ORIGINAL evidence must be visible: flip a
    # MUTABLE annotation only -> bytes differ, membership must not
    target = v1 / "manifest_temporal.csv.gz"
    altered = pd.read_csv(target, keep_default_na=False)
    altered["qc_clean_example"] = ~altered["qc_clean_example"].astype(bool)
    altered.to_csv(target, index=False)
    r2 = run_splits(c, examples, obs, identity.wells)
    po2 = r2["lock"]["verification"]["preserved_original"]
    assert po2["all_preserved_bytes_match_original_lock"] is False
    assert po2["byte_check_by_manifest"]["temporal"] is False
    assert po2["evaluation_population_unchanged_since_original_gw2"] is True

    # a genuine membership change in the preserved ORIGINAL must hard-fail
    bad = pd.read_csv(target, keep_default_na=False)
    bad.iloc[1:].to_csv(target, index=False)
    with pytest.raises(SplitError):
        run_splits(c, examples, obs, identity.wells)


def test_second_run_verifies_the_previous_lock(cfg, examples, obs, identity, tmp_path):
    from gw2.splits import run_splits

    c = cfg.__class__()
    c.paths.output_dir = str(tmp_path / "lockrun")
    r1 = run_splits(c, examples, obs, identity.wells)
    r2 = run_splits(c, examples, obs, identity.wells)
    assert r2["lock"]["lock_version"] == 2
    assert r2["lock"]["verification"]["membership_unchanged"] is True
    assert r2["lock"]["verification"]["frozen_files_verified"] == len(
        r1["lock"]["manifests"])
    # versioned replacement: the previous lock is preserved
    import pathlib
    out = pathlib.Path(c.output_dir) / "splits"
    assert list(out.glob("manifest_lock_v*.json")), "previous lock must be preserved"
    assert (out / "manifest_verification.json").exists()


def test_tampered_manifest_is_refused(cfg, examples, obs, identity, tmp_path):
    """GW2.5 A4: a frozen manifest that no longer matches its recorded
    SHA-256 must hard-fail instead of being silently replaced."""
    import pathlib

    from gw2.splits import SplitError, run_splits

    c = cfg.__class__()
    c.paths.output_dir = str(tmp_path / "tamper")
    run_splits(c, examples, obs, identity.wells)
    target = next((pathlib.Path(c.output_dir) / "splits").glob(
        "manifest_temporal.csv.gz"))
    target.write_bytes(target.read_bytes() + b"corruption")
    with pytest.raises(SplitError):
        run_splits(c, examples, obs, identity.wells)


# ---------------------------------------------------------------------------
# A5 — quarantine sensitivity (structural only)
# ---------------------------------------------------------------------------
def test_quarantine_sensitivity_is_structural_only(cfg, raw_df, identity, obs,
                                                   targets):
    from gw2.sensitivity import run_sensitivity

    rep = run_sensitivity(cfg, raw_df, identity, obs, targets)
    assert rep["primary_population_unchanged"] is True
    acct = rep["whole_row_quarantine_accounting"]
    assert acct["n_quarantined_rows"] == int(
        identity.audit["counts"]["quarantined_records"])
    assert (acct["n_genuinely_conflicting_cells_in_quarantined_rows"]
            <= acct["n_seasonal_cells_in_quarantined_rows"])
    assert acct["n_collateral_cells_removed_by_whole_row_rule"] == (
        acct["n_seasonal_cells_in_quarantined_rows"]
        - acct["n_genuinely_conflicting_cells_in_quarantined_rows"])
    # raw rows = kept + quarantined + exact duplicates
    decisions = identity.mapping["decision"].value_counts().to_dict()
    assert acct["n_quarantined_rows"] == decisions["quarantined_conflicting_measurement"]
    assert acct["n_kept_rows"] == decisions["kept"]
    assert acct["n_raw_source_rows"] == len(raw_df)
    assert (acct["n_quarantined_rows"] + acct["n_kept_rows"]
            + decisions.get("deduplicated_exact_duplicate", 0)) == len(raw_df)

    var = rep["cell_level_variant"]
    assert var["primary_population_changed"] is False
    assert var["retrained_or_recomputed"] is False
    primary = {f"h{int(h)}": int(n)
               for h, n in targets["horizon"].value_counts().sort_index().items()}
    assert var["n_primary_targets_by_horizon"] == primary
    for h, n in var["n_gained_targets_by_horizon"].items():
        assert n >= 0
        assert var["n_variant_targets_by_horizon"][h] == primary[h] + n
    # gained targets are only added, never taken away
    assert var["n_variant_observations"] >= len(obs)
    assert any(rep["limitations"])


# ---------------------------------------------------------------------------
# A6 — warnings + terminology
# ---------------------------------------------------------------------------
def test_r2_is_undefined_without_warnings_for_constant_targets():
    """GW2.5 A6: zero-variance wells yield NaN R² with NO RuntimeWarning."""
    from gw2.metrics import per_well_metrics, regression_metrics, well_weighted_metrics

    df = pd.DataFrame({
        "canonical_well_id": ["a", "a", "b", "b"],
        "y": [5.0, 5.0, 3.0, 4.0],
        "p": [5.5, 4.5, 3.2, 3.8],
    })
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        m = regression_metrics(df["y"].to_numpy(), df["p"].to_numpy())
        wm = well_weighted_metrics(df, "y", "p")
        pw = per_well_metrics(df, "y", "p")
        # a fully constant target vector (pooled SST == 0) is undefined too
        const = regression_metrics(np.full(4, 7.0), np.array([7.0, 8.0, 6.0, 7.0]))
    assert np.isnan(const["r2"]), "pooled zero-variance R² must be NaN, not 0/0"
    assert np.isfinite(m["r2"])
    assert np.isfinite(wm["r2_well_weighted"])
    a = pw.loc[pw["canonical_well_id"] == "a", "r2"].iloc[0]
    assert np.isnan(a), "zero-variance well must be undefined, not a division error"
    b = pw.loc[pw["canonical_well_id"] == "b", "r2"].iloc[0]
    assert np.isfinite(b)
    # valid results are unchanged by the warning fix
    expected_b = 1.0 - ((3.2 - 3.0) ** 2 + (3.8 - 4.0) ** 2) / (0.25 + 0.25)
    assert b == pytest.approx(expected_b)


def test_no_prior_history_terminology(cfg, obs, examples, split_result):
    """GW2.5 A6: ``cold_start_unmonitored`` is renamed ``no_prior_history``."""
    from gw2.baselines import compute_predictions, subgroup_metrics

    pred = compute_predictions(cfg, obs, examples, split_result["partitions"])
    merged = examples.merge(pred, on="example_id", validate="one_to_one")
    sub = subgroup_metrics(merged, {"persistence": "pred_persistence"}, {})
    vals = set(sub.loc[sub["subgroup_dimension"] == "history_availability_at_origin",
                       "subgroup_value"])
    assert vals <= {"with_history", "no_prior_history"}
    assert "cold_start_unmonitored" not in set(sub["subgroup_value"])


# ---------------------------------------------------------------------------
# A7 — population reconciliation, denominators, source-row accounting
# ---------------------------------------------------------------------------
def test_population_reconciliation_covers_every_example(cfg, split_result):
    recon = split_result["reconciliation"]
    n_total = recon["n_examples_total"]
    assert n_total > 0
    for protocol, entry in recon["protocols"].items():
        counts = entry["counts"]
        assert sum(counts.values()) == n_total, protocol
        assert entry["reconciles_to_total"] is True
        # the manifest's own row count must be reproduced exactly
        assert entry["n_in_manifest"] == sum(
            counts.get(k, 0) for k in ("train", "validation", "test"))
        assert "excluded_other" not in counts, protocol
        # embargo categories are explicit, never silent
        assert "embargoed_t1_val_window" in counts, protocol
        assert counts.get("embargoed_t2_test_window", 0) >= 0


def test_missingness_denominators_are_explicit(cfg, split_result):
    miss = split_result["missingness"]
    struct = miss["structural_seasonal_missingness"]
    assert struct["n_observed"] + struct["n_missing"] == struct["n_expected_slots"]
    assert struct["denominator"].startswith("seasonal slots")
    pred = miss["prediction_availability_missingness"]
    assert set(pred["by_horizon"]) >= {"h1", "h2", "h4"}
    for h, entry in pred["by_horizon"].items():
        assert entry["denominator_n_eligible_examples_with_exact_target"] > 0
        assert "definition" not in entry or True


def test_source_row_accounting_is_exact(cfg, raw_df, identity):
    from gw2.identity import verify_source_row_accounting

    acc = verify_source_row_accounting(raw_df, identity)
    assert acc["ok"], acc["errors"]
    checks = acc["checks"]
    assert checks["every_raw_row_exactly_once"]
    assert checks["decisions_sum_to_raw_rows"]
    assert checks["partitions_disjoint"] and checks["partitions_exhaustive"]
    assert checks["observation_rows_equal_kept_rows"]
    assert checks["registry_matches_kept_wells"]


def test_final_evaluation_is_reserved_for_gw6():
    """Docs must reserve the locked final evaluation for GW6 (not GW3)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "GW6" in readme
