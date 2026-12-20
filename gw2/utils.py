"""Shared utilities: hashing, JSON/CSV IO, runtime & memory recording."""

from __future__ import annotations

import hashlib
import json
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


# ---------------------------------------------------------------------------
# Hashing / fingerprints
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_hash(text: str, n_hex: int = 12) -> str:
    """Deterministic short hash (order- and process-independent)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n_hex]


def fingerprint_frame(df: pd.DataFrame) -> str:
    """SHA-256 over a canonical (row-order preserving) CSV rendering.

    Used to prove that a dataset delivered to a stage is byte-identical
    across runs; NaNs render as empty, floats via ``repr``-stable CSV.
    """
    payload = df.to_csv(index=False, na_rep="").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def peak_rss_bytes() -> int:
    """Peak resident set size of this process (bytes)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kB, macOS reports bytes.
    return usage if sys.platform == "darwin" else usage * 1024


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True) if p.suffix else p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def write_csv_gz(df: pd.DataFrame, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, compression="gzip")


# ---------------------------------------------------------------------------
# Stage instrumentation
# ---------------------------------------------------------------------------
@contextmanager
def stage_timer(name: str, metrics_out: dict[str, Any] | None = None) -> Iterator[None]:
    """Record wall-clock runtime and peak memory for a pipeline stage."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        record = {
            "stage": name,
            "seconds": round(elapsed, 3),
            "peak_rss_bytes": peak_rss_bytes(),
            "peak_rss_mb": round(peak_rss_bytes() / (1024 * 1024), 1),
        }
        if metrics_out is not None:
            metrics_out[name] = record
        print(f"[stage] {name}: {record['seconds']}s peak_rss={record['peak_rss_mb']}MB", flush=True)


def log(msg: str) -> None:
    print(f"[gw2] {msg}", flush=True)
