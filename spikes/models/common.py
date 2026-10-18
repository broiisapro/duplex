"""Shared helpers for the MLX model spike (wave 02, issue #20).

Throwaway code. Every script prints a final ``RESULT: {json}`` line that
includes the machine load and (where relevant) RSS, so the orchestrator can
re-measure on an idle machine. Real-model runs happen under ``gpu_lock``.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

TMP_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "duplex-spike-models"


def loadavg() -> list[float]:
    return [round(value, 2) for value in os.getloadavg()]


def rss_mb() -> float:
    """Current RSS in MiB via ps (ru_maxrss counts the peak)."""
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, check=False
    ).stdout.strip()
    return round(int(out) / 1024.0, 1) if out else float("nan")


def peak_rss_mb() -> float:
    """Peak RSS in MiB (ru_maxrss is bytes on macOS, KiB on Linux)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(raw / divisor, 1)


def now_ns() -> int:
    return time.perf_counter_ns()


@dataclass
class Timings:
    """Named millisecond measurements, summarized as runs + median + p95."""

    label: str
    runs_ms: list[float] = field(default_factory=list)

    def add_ns(self, elapsed_ns: int) -> None:
        self.runs_ms.append(round(elapsed_ns / 1e6, 2))

    def summary(self) -> dict[str, Any]:
        if not self.runs_ms:
            return {"label": self.label, "runs_ms": []}
        values = np.array(self.runs_ms, dtype=np.float64)
        return {
            "label": self.label,
            "runs_ms": self.runs_ms,
            "median_ms": round(float(np.median(values)), 2),
            "p95_ms": round(float(np.percentile(values, 95)), 2),
            "min_ms": round(float(values.min()), 2),
            "max_ms": round(float(values.max()), 2),
        }


def write_wav16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono int16; ``samples`` may be float [-1, 1] or int16."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if samples.dtype != np.int16:
        samples = np.clip(samples, -1.0, 1.0)
        samples = (samples * 32767.0).astype(np.int16)
    sf.write(str(path), samples, sample_rate, subtype="PCM_16")


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    return samples, int(sample_rate)


def resample_to(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    import soxr

    if source_rate == target_rate:
        return samples
    return soxr.resample(samples, source_rate, target_rate, quality="HQ").astype(np.float32)


def result_line(payload: dict[str, Any]) -> None:
    payload = {**payload, "loadavg_1_5_15": loadavg(), "peak_rss_mb": peak_rss_mb()}
    print("RESULT: " + json.dumps(payload, sort_keys=True, default=str))


def format_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    widths = {col: max(len(col), *(len(str(row.get(col, ""))) for row in rows)) for col in columns}
    header = "  ".join(col.ljust(widths[col]) for col in columns)
    lines = [header, "  ".join("-" * widths[col] for col in columns)]
    lines.extend(
        "  ".join(str(row.get(col, "")).ljust(widths[col]) for col in columns) for row in rows
    )
    return "\n".join(lines)
