"""Split manifest tests (GW2 Task 7 + addendum #1/#2)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def test_manifest_validation_passes(split_result):
    v = split_result["validation"]
    assert v["ok"], v["errors"]


def test_T1_training_labels_precede_validation_origins(manifests, cfg):
    """GW2 addendum #2 (T1): every training LABEL period is strictly before
    every validation FORECAST ORIGIN — for every protocol and fold."""
    train_cutoff = cfg.train_cutoff_period
    for name, m in manifests.items():
        tr = m[m["split"] == "train"]
        va = m[m["split"] == "val"]
        if tr.empty or va.empty:
            continue
        assert int(tr["target_period"].max()) < int(va["origin_period"].min()), \
            f"{name}: training labels overlap validation origins"
        # Expanding folds cut earlier than the final train window: their
        # validation origins must start right after THAT fold's train end,
        # not after the global 2018 cutoff.
        if name.startswith("fold_"):
            fold_end = int(tr["origin_period"].max())
            assert int(va["origin_period"].min()) > fold_end, \
                f"{name}: validation origins intrude into the fold's train window"
        else:
            assert int(va["origin_period"].min()) >= train_cutoff + 1


def test_T2_strict_protocols_embargo_test_origins(manifests, cfg):
    """GW2 addendum #2 (T2): for temporal & spatiotemporal, train+validation
    labels strictly precede every test origin."""
    strict = set(cfg.splits.strict_test_embargo_protocols)
    for name, m in manifests.items():
        base = name.split("|")[0]
        if base not in strict:
            continue
        tr, va, te = (m[m["split"] == s] for s in ("train", "val", "test"))
        if tr.empty or te.empty:
            continue
        max_label = int(tr["target_period"].max())
        if not va.empty:
            max_label = max(max_label, int(va["target_period"].max()))
        assert max_label < int(te["origin_period"].min()), \
            f"{name}: selection labels reach into test origins"


def test_label_windows_locked(manifests, cfg):
    for name, m in manifests.items():
        tr = m[m["split"] == "train"]
        va = m[m["split"] == "val"]
        te = m[m["split"] == "test"]
        if not tr.empty:
            assert tr["target_year"].max() <= cfg.splits.train_max_year
            assert tr["target_year"].min() >= 2000
        if not va.empty and not name.startswith("fold_"):
            assert va["target_year"].between(cfg.splits.val_min_year,
                                             cfg.splits.val_max_year).all()
        if not te.empty:
            assert te["target_year"].between(cfg.splits.test_min_year,
                                             cfg.splits.test_max_year).all()


def test_folds_stay_inside_development_period(manifests, cfg):
    """Expanding-window folds never touch the locked 2022-2024 test period."""
    for name, m in manifests.items():
        if not name.startswith("fold_"):
            continue
        assert (m["target_year"] <= cfg.splits.val_max_year).all(), \
            f"{name} reaches beyond the development period"


def test_spatial_protocols_have_disjoint_leakage_groups(manifests):
    for name in ("spatial", "spatiotemporal", "spatial_block"):
        m = manifests[name]
        sets = {s: set(m.loc[m["split"] == s, "leakage_group"].astype(str))
                for s in ("train", "val", "test")}
        assert not (sets["train"] & sets["val"]), name
        assert not (sets["train"] & sets["test"]), name
        assert not (sets["val"] & sets["test"]), name


def test_spatial_block_protocols_have_disjoint_blocks(split_result, manifests):
    """Only spatial_block partitions BY block — the other spatial protocols
    partition by leakage group, so blocks may legitimately straddle."""
    parts = split_result["partitions"]
    block_of = parts["well_block"]
    block_part = parts["block_partition"]
    m = manifests["spatial_block"]
    well_block = m["canonical_well_id"].astype(str).map(block_of)
    block_split = well_block.map(block_part)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ba = set(block_split[m["split"] == a].dropna())
        bb = set(block_split[m["split"] == b].dropna())
        assert not (ba & bb), f"spatial_block: blocks shared between {a} and {b}"


def test_example_ids_unique_within_manifest(manifests):
    for name, m in manifests.items():
        assert not m["example_id"].duplicated().any(), name


def test_blind_subset_only_on_test(manifests, cfg):
    for name, m in manifests.items():
        blind = m["blind"].astype(bool)
        assert not blind[m["split"] != "test"].any(), name
        te = m[m["split"] == "test"]
        if len(te) > 20:
            frac = te["blind"].mean()
            assert 0.05 < frac < 0.6, f"{name}: blind fraction {frac:.2f} off"


def test_coverage_check_confirmed(split_result):
    cov = split_result["coverage"]
    assert "confirmed" in cov["decision"]
    assert cov["proposed_period_changes"] == []


def test_splits_are_deterministic(cfg, examples, obs, identity, split_result):
    from gw2.splits import run_splits
    again = run_splits(cfg, examples, obs, identity.wells)
    for name, m in split_result["manifests"].items():
        other = again["manifests"][name]
        pd.testing.assert_frame_equal(
            m.sort_values("example_id").reset_index(drop=True),
            other.sort_values("example_id").reset_index(drop=True))


def test_no_manifest_row_lacks_a_target(manifests, examples):
    known = set(examples["example_id"])
    for name, m in manifests.items():
        assert set(m["example_id"]) <= known, name
