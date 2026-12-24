"""Threshold checking: ``summary.json`` against ``evals/thresholds/*.toml``.

The thresholds are the maintainer's gates (PRD section 5 and the Phase 1
definition of done).  They are never tuned to make a run pass: a failure is a
result, not an obstacle.

Two file shapes are accepted:

* **flat** — the 12 single-run gates, for example ``v2v_p50_ms_max = 1200``;
* **per network profile** — a ``[network.<profile>]`` table with the same keys
  as a level; a row belongs to it through ``ScenarioResult.network``;
* **per level** — a ``[sessions.<n>]`` table per concurrency level, with
  ``sessions_completed_rate_min``, ``late_frame_rate_max`` and
  ``task_success_min``.  A row belongs to a level through its
  ``ScenarioResult.level`` field (the level the call ran at), never through
  the ``SessionStats.n`` counter.

Every key ends in ``_max`` (fail when above), ``_min`` (fail when below) or
``_equals`` (fail when different).  ``sessions_completed_rate_min = 1.0`` is
how "every session at this level completed" is expressed.  A metric with
no samples is a failure, not a pass: a run that did not measure a gate has not
passed it.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from duplex.schemas.eval_summary import EvalSummary, Percentiles, ScenarioResult

__all__ = [
    "CheckResult",
    "ThresholdCheck",
    "check_summary",
    "format_result",
    "load_thresholds",
]

_Comparison = Literal["max", "min", "equals"]


@dataclass(frozen=True)
class ThresholdCheck:
    """One evaluated gate."""

    name: str
    value: float | None
    limit: float
    comparison: _Comparison

    @property
    def passed(self) -> bool:
        if self.value is None:
            return False
        if self.comparison == "max":
            return self.value <= self.limit
        if self.comparison == "min":
            return self.value >= self.limit
        return self.value == self.limit

    @property
    def line(self) -> str:
        """The report line: only failures produce one."""
        if self.passed:
            return ""
        if self.value is None:
            return f"THRESHOLDS: FAIL — {self.name} missing (limit {_fmt(self.limit)})"
        operator = {"max": ">", "min": "<", "equals": "!="}[self.comparison]
        return f"THRESHOLDS: FAIL — {self.name} {_fmt(self.value)} {operator} {_fmt(self.limit)}"


@dataclass(frozen=True)
class CheckResult:
    """Every gate's outcome."""

    checks: tuple[ThresholdCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    @property
    def failures(self) -> tuple[ThresholdCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)

    @property
    def passed_count(self) -> int:
        return sum(1 for check in self.checks if check.passed)

    def lines(self) -> list[str]:
        """The CLI's exact stdout lines."""
        if self.passed:
            return [f"THRESHOLDS: PASS ({self.passed_count}/{len(self.checks)})"]
        return [check.line for check in self.failures]


def _fmt(value: float) -> str:
    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:g}"


def load_thresholds(path: Path) -> dict[str, Any]:
    """Read a thresholds TOML."""
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def _percentile(value: Percentiles | None, field: str) -> float | None:
    if value is None:
        return None
    found = getattr(value, field, None)
    return None if found is None else float(found)


def _flat_value(summary: EvalSummary, key: str) -> float | None:
    """The summary field one flat threshold key measures."""
    metrics = summary.metrics
    values: dict[str, float | None] = {
        "scenarios": float(summary.n_scenarios),
        "v2v_p50_ms": _percentile(metrics.v2v_ms, "p50"),
        "v2v_p95_ms": _percentile(metrics.v2v_ms, "p95"),
        "bargein_p95_ms": _percentile(metrics.bargein_ms, "p95"),
        "server_pause_p95_ms": _percentile(metrics.server_pause_ms, "p95"),
        "false_interruption_rate": metrics.false_interruption_rate,
        "self_interruption_rate": metrics.self_interruption_rate,
        "missed_interruption_rate": metrics.missed_interruption_rate,
        "caller_wer": metrics.caller_wer,
        "task_success": metrics.task_success_rate,
        "guardrail_violations": (
            None if metrics.guardrail_violations is None else float(metrics.guardrail_violations)
        ),
        "disclosure_rate": metrics.disclosure_rate,
        "session_leaks": None if metrics.session_leaks is None else float(metrics.session_leaks),
    }
    return values.get(key)


_SUFFIXES: tuple[tuple[str, _Comparison], ...] = (
    ("_max", "max"),
    ("_min", "min"),
    ("_equals", "equals"),
)


def _split_key(key: str) -> tuple[str, _Comparison | None]:
    for suffix, comparison in _SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], comparison
    return key, None


def _check_flat(summary: EvalSummary, thresholds: Mapping[str, Any]) -> CheckResult:
    checks: list[ThresholdCheck] = []
    for key, limit in thresholds.items():
        if isinstance(limit, dict):
            continue
        name, comparison = _split_key(key)
        if comparison is None:
            raise ValueError(f"threshold {key!r} must end in _max, _min or _equals")
        checks.append(
            ThresholdCheck(
                name=name,
                value=_flat_value(summary, name),
                limit=float(limit),
                comparison=comparison,
            )
        )
    return CheckResult(tuple(checks))


def _level_rows(summary: EvalSummary, level: int) -> list[ScenarioResult]:
    """Executions stamped with ``level``; rows without a level belong to no gate."""
    return [result for result in summary.per_scenario if result.level == level]


def _check_group(
    rows: list[ScenarioResult], group: str, limits: Mapping[str, Any]
) -> list[ThresholdCheck]:
    """The gates on one set of calls, named ``<group>.<metric>``."""
    total = sum(result.sessions.n for result in rows)
    completed = sum(result.sessions.completed for result in rows)
    late_values = [
        result.sessions.late_frame_rate
        for result in rows
        if result.sessions.late_frame_rate is not None
    ]
    success = sum(1 for result in rows if result.success) / len(rows) if rows else None
    checks: list[ThresholdCheck] = []
    for key, limit in limits.items():
        name, comparison = _split_key(key)
        if comparison is None:
            raise ValueError(f"threshold {key!r} must end in _max, _min or _equals")
        if name == "sessions_completed_rate":
            value = completed / total if total else None
        elif name == "late_frame_rate":
            value = max(late_values) if late_values else None
        elif name == "task_success":
            value = success
        else:
            raise ValueError(f"unknown threshold {name!r} for {group}")
        checks.append(
            ThresholdCheck(
                name=f"{group}.{name}",
                value=value,
                limit=float(limit),
                comparison=comparison,
            )
        )
    return checks


def _check_levels(summary: EvalSummary, thresholds: Mapping[str, Any]) -> CheckResult:
    checks: list[ThresholdCheck] = []
    for raw_level, limits in thresholds.items():
        if not isinstance(limits, Mapping):
            raise ValueError(f"concurrency threshold {raw_level!r} must be a table")
        level = int(raw_level)
        checks.extend(_check_group(_level_rows(summary, level), f"sessions.{level}", limits))
    return CheckResult(tuple(checks))


def _check_networks(summary: EvalSummary, thresholds: Mapping[str, Any]) -> CheckResult:
    checks: list[ThresholdCheck] = []
    for network, limits in thresholds.items():
        if not isinstance(limits, Mapping):
            raise ValueError(f"network threshold {network!r} must be a table")
        rows = [result for result in summary.per_scenario if result.network == network]
        checks.extend(_check_group(rows, f"network.{network}", limits))
    return CheckResult(tuple(checks))


def check_summary(summary: EvalSummary, thresholds: Mapping[str, Any]) -> CheckResult:
    """Evaluate every gate in ``thresholds`` against ``summary``."""
    if "network" in thresholds and isinstance(thresholds["network"], Mapping):
        return _check_networks(summary, thresholds["network"])
    if "sessions" in thresholds and isinstance(thresholds["sessions"], Mapping):
        return _check_levels(summary, thresholds["sessions"])
    return _check_flat(summary, thresholds)


def format_result(result: CheckResult) -> str:
    """The multi-line CLI output (a single PASS line, or one line per failure)."""
    return "\n".join(result.lines())
