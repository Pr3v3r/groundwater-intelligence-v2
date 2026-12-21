#!/usr/bin/env python3
"""GW2 pipeline orchestrator.

Runs the full Groundwater 2.0 pipeline stage by stage, recording wall-clock
runtime and peak RSS per stage, plus environment versions.

Stages (canonical order):
    ingest -> identity -> transform -> qc -> features -> sensitivity
          -> splits -> preprocess -> predict -> evaluate -> risk

``evaluate`` runs the DEVELOPMENT evaluation (validation splits + expanding
folds).  The locked final test evaluation is a separate, explicitly gated
stage: ``--stage evaluate-final`` (writes ``final_test_lock.json`` and
refuses to run twice).  ``sensitivity`` (GW2.5 A5) is structural only and
``risk`` (GW2.5 Part B) is development-only label work — neither inspects
test outcomes.

Examples
--------
    # full development run (everything except the locked test evaluation)
    python scripts/run_gw2.py

    # only re-run from an earlier stage (stages share in-memory state, so a
    # run must always start at ingest — the earliest requested stage):
    python scripts/run_gw2.py --stage ingest --stage identity --stage transform \
        --stage qc --stage features --stage sensitivity --stage splits \
        --stage preprocess --stage predict --stage evaluate --stage risk

    # single locked final test evaluation (after all decisions are frozen)
    python scripts/run_gw2.py --stage evaluate-final
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gw2.config import load_config                      # noqa: E402
from gw2.utils import log, peak_rss_bytes, stage_timer, write_json  # noqa: E402

PIPELINE_STAGES = [
    "ingest", "identity", "transform", "qc", "features", "sensitivity",
    "splits", "preprocess", "predict", "evaluate", "risk",
]
ALL_STAGES = PIPELINE_STAGES + ["evaluate-final"]


def env_versions() -> dict[str, Any]:
    """Capture environment versions for the reproduction record."""
    import numpy
    import pandas

    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "pandas": pandas.__version__,
        "numpy": numpy.__version__,
    }
    for pkg in ("pytest", "scipy", "matplotlib"):
        try:
            from importlib.metadata import version
            out[pkg] = version(pkg)
        except Exception:                                  # pragma: no cover
            out[pkg] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the GW2 pipeline.")
    ap.add_argument("--config", default=None,
                    help="Path to a JSON config overriding gw2.config defaults.")
    ap.add_argument("--stage", action="append", choices=ALL_STAGES, dest="stages",
                    help="Stage to run (repeatable). Default: all development stages.")
    ap.add_argument("--final", action="store_true",
                    help="Alias for --stage evaluate-final (locked test evaluation).")
    args = ap.parse_args(argv)

    stages = args.stages or list(PIPELINE_STAGES)
    if args.final:
        stages = stages + ["evaluate-final"]
    # keep canonical order, drop duplicates
    ordered = [s for s in ALL_STAGES if s in set(stages)]

    cfg = load_config(args.config)
    run_dir = cfg.output_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "resolved_config.json")
    write_json(run_dir / "env_versions.json", env_versions())

    metrics: dict[str, Any] = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages_requested": ordered,
        "config": str(args.config) if args.config else "defaults",
        "stage_metrics": {},
    }

    # ---- in-memory state shared between stages -------------------------
    state: dict[str, Any] = {}
    t_pipeline = time.perf_counter()

    for stage in ordered:
        with stage_timer(stage, metrics["stage_metrics"]):
            if stage == "ingest":
                from gw2.ingest import audit_kaggle, build_dataset_audit, load_raw_research
                raw, schema_report = load_raw_research(cfg)
                audit = build_dataset_audit(cfg, raw, schema_report)
                audit["kaggle_reference_audit"] = audit_kaggle(cfg)
                audit_dir = cfg.output_dir / "audit"
                audit_dir.mkdir(parents=True, exist_ok=True)
                from gw2.utils import write_json as _wj
                _wj(audit_dir / "dataset_audit.json", audit)
                log(f"dataset audit written: rows={audit['shape']['raw_rows']} "
                    f"measurements={audit['measurements']['non_missing_measurements']}")
                state["raw"] = raw
                state["schema_report"] = schema_report
                state["ingest_audit"] = audit

            elif stage == "identity":
                from gw2.identity import run_identity
                ident = run_identity(cfg, state["raw"])
                state["identity"] = ident

            elif stage == "transform":
                from gw2.transform import run_transform
                summary, obs, targets = run_transform(
                    cfg, state["identity"].observations_rows, state["identity"].wells)
                state["transform_summary"] = summary
                state["obs"] = obs
                state["targets"] = targets

            elif stage == "qc":
                from gw2.qc import run_qc
                qc_audit, flags = run_qc(cfg, state["obs"])
                state["qc_audit"] = qc_audit
                state["flags"] = flags

            elif stage == "features":
                from gw2.features import run_features
                examples, feat_meta = run_features(
                    cfg, state["obs"], state["targets"], state["flags"])
                state["examples"] = examples
                state["features_meta"] = feat_meta

            elif stage == "sensitivity":
                from gw2.sensitivity import run_sensitivity
                state["sensitivity"] = run_sensitivity(
                    cfg, state["raw"], state["identity"], state["obs"],
                    state["targets"])

            elif stage == "splits":
                from gw2.splits import run_splits
                split_result = run_splits(cfg, state["examples"], state["obs"],
                                          state["identity"].wells)
                state["manifests"] = split_result["manifests"]
                state["partitions"] = split_result["partitions"]
                state["split_validation"] = split_result["validation"]
                state["qc_fits"] = split_result.get("qc_fits", {})

            elif stage == "preprocess":
                from gw2.preprocess import run_preprocess
                artifacts = run_preprocess(cfg, state["examples"], state["manifests"])
                state["preprocess_artifacts"] = artifacts

            elif stage == "predict":
                from gw2.baselines import compute_predictions
                predictions = compute_predictions(cfg, state["obs"], state["examples"],
                                                  state["partitions"])
                out = cfg.output_dir / "baselines"
                out.mkdir(parents=True, exist_ok=True)
                from gw2.utils import write_csv_gz
                write_csv_gz(predictions, out / "all_predictions.csv.gz")
                # persist baseline fallback accounting (evidence for the report)
                write_json(out / "baseline_fallbacks.json",
                           {"trend_fallbacks": predictions.attrs.get("trend_fallbacks", {}),
                            "seasonal_fallback_counts": predictions.attrs.get(
                                "seasonal_fallback_counts", {}),
                            "regional_median_fits": predictions.attrs.get(
                                "regional_median_fits", {})})
                state["predictions"] = predictions

            elif stage == "evaluate":
                from gw2.baselines import run_evaluation
                report = run_evaluation(cfg, state["examples"], state["predictions"],
                                        state["manifests"], state["preprocess_artifacts"],
                                        qc_fits=state.get("qc_fits"),
                                        final=False)
                state["development_report"] = report

            elif stage == "evaluate-final":
                from gw2.baselines import run_evaluation
                report = run_evaluation(cfg, state["examples"], state["predictions"],
                                        state["manifests"], state["preprocess_artifacts"],
                                        qc_fits=state.get("qc_fits"),
                                        final=True)
                state["final_report"] = report

            elif stage == "risk":
                from gw2.risk_labels import run_risk
                state["risk"] = run_risk(cfg, state["obs"], state["examples"],
                                         state["manifests"], state["predictions"])

            else:  # pragma: no cover - argparse guards this
                raise RuntimeError(f"Unknown stage {stage}")

    metrics["total_seconds"] = round(time.perf_counter() - t_pipeline, 3)
    metrics["peak_rss_bytes"] = peak_rss_bytes()
    metrics["peak_rss_mb"] = round(peak_rss_bytes() / (1024 * 1024), 1)
    metrics["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(run_dir / "run_metrics.json", metrics)
    log(f"pipeline done: stages={ordered} total={metrics['total_seconds']}s "
        f"peak_rss={metrics['peak_rss_mb']}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
