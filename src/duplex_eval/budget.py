"""Latency budget: server-side stages against caller-measured voice-to-voice (FR-1.26).

``duplex-eval report --budget`` calls :func:`budget_table` on a run directory
and renders :func:`render_markdown`.  The two measurement systems are kept
separate, as PRD section 5 requires:

* **server stages** come from each session's ``trace.v1.json`` (the exact
  mark-to-stage definitions of interfaces.md section 1), or from
  ``turn.metrics`` events in a call record when a trace is absent;
* **caller voice-to-voice** comes from the call records: the first received
  agent frame above -45 dBFS after the injected utterance's *last speech
  sample* (scripted ground truth, never VAD), on the caller's own monotonic
  clock.

Per turn the two are joined by ``turn_id``/order and the residual is
``caller_v2v - server_stage_sum``.  That is a difference of two *durations*,
each measured on its own clock; no timestamp from one clock is ever
subtracted from a timestamp on the other (PRD section 5).  A positive
residual is transport, jitter buffer and caller-side playout.

Discovery inside ``run_dir`` (documented so the eval package and ad-hoc runs
agree):

* ``summary.json`` -- required; validated as :class:`EvalSummary` and used for
  the run id and, when a run has no call records, as the caller aggregate;
* ``**/trace.v1.json`` -- server stages, keyed by the file's ``session_id``;
* ``sessions/**/*.json`` and ``sessions/**/*.jsonl`` -- call records
  (``{"session_id", "utterances", "frames", ...}``), used for caller timing.

A run with no records and no traces still produces a table from
``summary.json``'s aggregate percentiles, with ``turns == []`` and an issue
saying so.  A run whose per-turn numbers disagree by more than ``tolerance``
is reported (and, with ``strict=True``, raises :class:`BudgetReconcileError`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from duplex.schemas.eval_summary import EvalSummary, validate_summary
from duplex.schemas.trace import TraceFile, validate_trace

__all__ = [
    "BudgetError",
    "BudgetReconcileError",
    "BudgetTable",
    "PercentileSummary",
    "TurnBudget",
    "budget_table",
    "readme_budget",
    "render_markdown",
    "stages_from_marks",
]

#: Stage labels in waterfall order (``eot_decision`` is informational only).
STAGE_NAMES: tuple[str, ...] = (
    "endpoint",
    "eot_decision",
    "asr_final",
    "llm_ttft",
    "tts_first_audio",
    "first_frame_out",
)

#: The fixed mark fields of a trace turn, in schema order.
_TRACE_MARK_FIELDS: tuple[str, ...] = (
    "speech_end",
    "eot",
    "asr_final",
    "llm_first_token",
    "tts_first_audio",
    "first_frame_out",
)

#: The stages that sum to ``v2v_server_ms``; ``eot_decision`` is inside endpoint.
SUM_STAGES: tuple[str, ...] = (
    "endpoint",
    "asr_final",
    "llm_ttft",
    "tts_first_audio",
    "first_frame_out",
)

#: Received frames above this level count as the agent's response (FR-1.22).
RMS_THRESHOLD_DBFS = -45.0

#: The documented reconciliation band (FR-1.26).
DEFAULT_TOLERANCE = 0.15

_MS = 1_000_000


class BudgetError(RuntimeError):
    """A run directory cannot produce a budget table."""


class BudgetReconcileError(BudgetError):
    """The caller measurement and the server stage sum disagree beyond the band."""


@dataclass(frozen=True, slots=True)
class PercentileSummary:
    """``n`` samples with their p50/p95 (``None`` when there are no samples)."""

    n: int
    p50_ms: float | None
    p95_ms: float | None

    def as_dict(self) -> dict[str, float | int | None]:
        return {"n": self.n, "p50": self.p50_ms, "p95": self.p95_ms}


@dataclass(frozen=True, slots=True)
class TurnBudget:
    """One joined turn: server stages, caller latency and their residual."""

    session_id: str
    turn_id: int
    interrupted: bool
    stages_ms: dict[str, float]
    stage_sum_ms: float | None
    caller_v2v_ms: float | None
    residual_ms: float | None
    within_tolerance: bool | None
    #: ``turn`` or ``interruption``: which kind of caller utterance it answers.
    kind: str = "turn"


@dataclass(frozen=True, slots=True)
class BudgetTable:
    """The whole run's budget: per-stage percentiles and the reconciliation."""

    run_id: str
    tolerance: float
    stages: dict[str, PercentileSummary]
    stage_sum: PercentileSummary
    caller_v2v: PercentileSummary
    residual: PercentileSummary
    turns: list[TurnBudget]
    issues: list[str] = field(default_factory=list)
    reconciles: bool = False
    summary_v2v_p50_ms: float | None = None


@dataclass(frozen=True, slots=True)
class _ServerTurn:
    turn_id: int
    interrupted: bool
    stages_ms: dict[str, float]
    stage_sum_ms: float | None


@dataclass(frozen=True, slots=True)
class _CallerTurn:
    index: int
    last_sample_ns: int
    v2v_ms: float | None
    kind: str


def budget_table(
    run_dir: Path,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    strict: bool = False,
) -> BudgetTable:
    """Build the per-stage budget table for ``run_dir`` (see the module docstring).

    Raises :class:`BudgetReconcileError` when ``strict`` is set and the caller
    latency does not reconcile with the server stage sum within ``tolerance``
    (a fraction, ``0.15`` = 15%).  Without ``strict`` the table carries the
    same verdict in ``reconciles``/``issues`` so the report can show it.
    """
    if tolerance <= 0:
        msg = f"tolerance must be positive (got {tolerance})"
        raise ValueError(msg)
    run_dir = Path(run_dir)
    summary = _load_summary(run_dir)
    traces, issues = _load_traces(run_dir)
    records, record_issues = _load_records(run_dir)
    issues.extend(record_issues)

    turns: list[TurnBudget] = []
    session_ids = sorted(set(traces) | set(records))
    for session_id in session_ids:
        trace = traces.get(session_id)
        record = records.get(session_id)
        server_turns = _server_turns(trace, record, issues, session_id)
        caller_turns = _caller_turns(record, issues, session_id) if record else []
        if record is None:
            issues.append(f"{session_id}: no call record; caller v2v for its turns is unknown")
        turns.extend(_join(session_id, server_turns, caller_turns, issues, tolerance))

    stages = {
        name: _percentiles([row.stages_ms[name] for row in turns if name in row.stages_ms])
        for name in STAGE_NAMES
    }
    stage_sum = _percentiles([row.stage_sum_ms for row in turns if row.stage_sum_ms is not None])
    caller_v2v = _percentiles([row.caller_v2v_ms for row in turns if row.caller_v2v_ms is not None])
    residual = _percentiles([row.residual_ms for row in turns if row.residual_ms is not None])
    summary_v2v_p50 = summary.metrics.v2v_ms.p50 if summary.metrics.v2v_ms else None
    if not turns:
        stages, stage_sum, caller_v2v = _summary_aggregates(summary, stages, stage_sum, caller_v2v)

    reconciles, verdict = _reconcile(turns, summary, stage_sum, caller_v2v, tolerance, issues)
    if not turns and caller_v2v.p50_ms is not None and stage_sum.p50_ms is not None:
        issues.append(
            "no per-turn joins: reconciled the summary's aggregate caller v2v "
            "against the aggregate server stage sum"
        )
    if strict and not reconciles:
        message = f"{run_dir}: latency budget does not reconcile within {tolerance:.0%}: {verdict}"
        raise BudgetReconcileError(message)
    return BudgetTable(
        run_id=summary.run_id,
        tolerance=tolerance,
        stages=stages,
        stage_sum=stage_sum,
        caller_v2v=caller_v2v,
        residual=residual,
        turns=turns,
        issues=issues,
        reconciles=reconciles,
        summary_v2v_p50_ms=summary_v2v_p50,
    )


def render_markdown(table: BudgetTable) -> str:
    """Render the budget as the Markdown table pasted into the report/README."""
    lines = [
        f"### Latency budget — {table.run_id}",
        "",
        "| Stage | p50 (ms) | p95 (ms) | Samples |",
        "|---|---:|---:|---:|",
    ]
    for name in STAGE_NAMES:
        label = f"{name} (informational)" if name == "eot_decision" else name
        summary = table.stages[name]
        lines.append(
            f"| {label} | {_ms_cell(summary.p50_ms)} | {_ms_cell(summary.p95_ms)} | {summary.n} |"
        )
    lines.append(
        f"| stage sum | {_ms_cell(table.stage_sum.p50_ms)} | "
        f"{_ms_cell(table.stage_sum.p95_ms)} | {table.stage_sum.n} |"
    )
    lines.append(
        f"| caller v2v | {_ms_cell(table.caller_v2v.p50_ms)} | "
        f"{_ms_cell(table.caller_v2v.p95_ms)} | {table.caller_v2v.n} |"
    )
    lines.append(
        f"| residual(transport+jitter) | {_ms_cell(table.residual.p50_ms)} | "
        f"{_ms_cell(table.residual.p95_ms)} | {table.residual.n} |"
    )
    lines.append("")

    joined = [row for row in table.turns if row.within_tolerance is not None]
    reconciled = sum(1 for row in joined if row.within_tolerance)
    if not joined:
        verdict = "no per-turn caller measurements to reconcile"
    elif table.reconciles:
        verdict = f"reconciled: {reconciled}/{len(joined)} turns within {table.tolerance:.0%}"
    else:
        verdict = (
            f"WARNING: {reconciled}/{len(joined)} turns within {table.tolerance:.0%}; "
            "the residual shows the transport and jitter-buffer share"
        )
    lines.append(f"**{verdict}.**")
    if table.issues:
        lines.append("")
        lines.extend(f"- {issue}" for issue in table.issues)
    return "\n".join(lines) + "\n"


def readme_budget(table: BudgetTable) -> tuple[str, str | None]:
    """The README's time-per-stage table and why it cannot be published, if so.

    Every row is taken over the same turns: those answering an ordinary
    utterance that have both all server stages and a caller measurement.
    Answers to interruptions are left out, as in the headline voice-to-voice
    figure, because the reply being interrupted may still be playing.  The
    stages must add up to within ``table.tolerance`` of the measured total at
    the median; the number of turns that do so on their own is printed too.
    """
    rows = [
        row
        for row in table.turns
        if row.kind == "turn" and row.stage_sum_ms is not None and row.caller_v2v_ms is not None
    ]
    total = _percentiles([row.caller_v2v_ms for row in rows if row.caller_v2v_ms is not None])
    stage_sum = _percentiles([row.stage_sum_ms for row in rows if row.stage_sum_ms is not None])
    if not total.p50_ms or stage_sum.p50_ms is None:
        return "", "no turn has both server stage times and a caller measurement"

    lines = [
        "### Time per stage",
        "",
        "| Stage | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|",
    ]

    def row_for(label: str, values: PercentileSummary) -> None:
        lines.append(f"| {label} | {_ms_cell(values.p50_ms)} | {_ms_cell(values.p95_ms)} |")

    for name in STAGE_NAMES:
        label = f"{name} (inside endpoint)" if name == "eot_decision" else name
        row_for(label, _percentiles([r.stages_ms[name] for r in rows if name in r.stages_ms]))
    row_for("all stages", stage_sum)
    row_for(
        "residual(transport+jitter)",
        _percentiles([r.residual_ms for r in rows if r.residual_ms is not None]),
    )
    row_for("measured total", total)

    gap = abs(total.p50_ms - stage_sum.p50_ms) / total.p50_ms
    close = sum(1 for row in rows if row.within_tolerance)
    lines.extend(
        [
            "",
            f"_Over {len(rows)} turns of run `{table.run_id}`. At the median the stages add up "
            f"to {stage_sum.p50_ms:.0f} ms of the {total.p50_ms:.0f} ms measured, "
            f"{gap:.1%} apart (limit {table.tolerance:.0%}); {close} of {len(rows)} turns are "
            "that close on their own. Answers to interruptions are left out._",
        ]
    )
    problem = None
    if gap > table.tolerance:
        problem = (
            f"the stages do not add up to the measured total: {gap:.1%} apart at the median "
            f"(limit {table.tolerance:.0%})"
        )
    return "\n".join(lines), problem


# -- loading -----------------------------------------------------------------


def _load_summary(run_dir: Path) -> EvalSummary:
    path = run_dir / "summary.json"
    if not path.is_file():
        msg = f"{run_dir}: no summary.json (run `duplex-eval run` first, or pass a run directory)"
        raise BudgetError(msg)
    try:
        return validate_summary(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as error:
        msg = f"{run_dir}/summary.json is not a valid eval summary: {error}"
        raise BudgetError(msg) from error


def _load_traces(run_dir: Path) -> tuple[dict[str, TraceFile], list[str]]:
    traces: dict[str, TraceFile] = {}
    issues: list[str] = []
    for path in sorted(run_dir.rglob("trace.v1.json")):
        try:
            trace = validate_trace(json.loads(path.read_text(encoding="utf-8")))
        except ValueError as error:
            issues.append(f"{path}: not a valid trace.v1.json ({error})")
            continue
        traces[trace.session_id] = trace
    return traces, issues


def _load_records(run_dir: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    records: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    candidates = [
        path
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
        and path.suffix in {".json", ".jsonl"}
        and path.name not in {"summary.json", "trace.v1.json"}
    ]
    for path in candidates:
        for payload in _read_payloads(path):
            if not isinstance(payload, dict) or "session_id" not in payload:
                continue
            if "utterances" not in payload or "frames" not in payload:
                continue
            session_id = str(payload["session_id"])
            if session_id in records:
                issues.append(
                    f"{path}: duplicate call record for session {session_id!r}; kept the first"
                )
                continue
            records[session_id] = payload
    return records, issues


def _read_payloads(path: Path) -> list[Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        return [{"__error__": str(error)}]
    try:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        return [json.loads(text)]
    except ValueError:
        return []


# -- turns -------------------------------------------------------------------


def _server_turns(
    trace: TraceFile | None,
    record: Mapping[str, Any] | None,
    issues: list[str],
    session_id: str,
) -> list[_ServerTurn]:
    if trace is not None:
        turns = []
        for turn in trace.turns:
            marks: dict[str, int | None] = {
                name: getattr(turn.t, name) for name in _TRACE_MARK_FIELDS
            }
            marks.update(turn.t.model_extra or {})
            stages, stage_sum = stages_from_marks(marks)
            turns.append(
                _ServerTurn(
                    turn_id=turn.turn_id,
                    interrupted=turn.interrupted,
                    stages_ms=stages,
                    stage_sum_ms=stage_sum,
                )
            )
        return sorted(turns, key=lambda turn: turn.turn_id)
    if record is None:
        return []
    turns = _server_turns_from_events(record)
    if not turns:
        issues.append(f"{session_id}: no trace.v1.json and no turn.metrics events")
    return turns


def _server_turns_from_events(record: Mapping[str, Any]) -> list[_ServerTurn]:
    by_id: dict[int, _ServerTurn] = {}
    for item in record.get("events") or []:
        event = item.get("event") if isinstance(item, Mapping) else None
        if not isinstance(event, Mapping) or event.get("type") != "turn.metrics":
            continue
        raw_stages = event.get("stages_ms")
        if not isinstance(raw_stages, Mapping):
            continue
        stages = {
            str(name): float(value)
            for name, value in raw_stages.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        turn_id = _int_or(event.get("turn_id"), len(by_id))
        by_id[turn_id] = _ServerTurn(
            turn_id=turn_id,
            interrupted=bool(event.get("interrupted", False)),
            stages_ms=stages,
            stage_sum_ms=_stage_sum(stages),
        )
    return [by_id[turn_id] for turn_id in sorted(by_id)]


def stages_from_marks(
    marks: Mapping[str, int | None],
) -> tuple[dict[str, float], float | None]:
    """The interfaces.md section 1 stage formulas, clamped at zero.

    Missing marks omit the stage; ``eot_decision`` is ``0.0`` when the turn
    committed but the detector did not run.  The sum is only reported when
    every summed stage is present.  This mirrors ``TurnTrace._stages`` (the
    test suite keeps the two in step through a real trace).
    """
    stages: dict[str, float] = {}
    endpoint = _diff_ms(marks, "speech_end", "eot")
    if endpoint is not None:
        stages["endpoint"] = endpoint
    detector = _diff_ms(marks, "eot_detector_start", "eot_detector_end")
    if detector is not None:
        stages["eot_decision"] = detector
    elif marks.get("eot") is not None:
        stages["eot_decision"] = 0.0
    for stage, start, end in (
        ("asr_final", "eot", "asr_final"),
        ("llm_ttft", "asr_final", "llm_first_token"),
        ("tts_first_audio", "llm_first_token", "tts_first_audio"),
        ("first_frame_out", "tts_first_audio", "first_frame_out"),
    ):
        value = _diff_ms(marks, start, end)
        if value is not None:
            stages[stage] = value
    return stages, _stage_sum(stages)


def _caller_turns(
    record: Mapping[str, Any], issues: list[str], session_id: str
) -> list[_CallerTurn]:
    frames = _record_frames(record)
    turns: list[_CallerTurn] = []
    for utterance in record.get("utterances") or []:
        if not isinstance(utterance, Mapping):
            continue
        if utterance.get("kind") not in {"turn", "interruption"}:
            continue
        last_sample_ns = utterance.get("last_sample_ns")
        if not isinstance(last_sample_ns, int):
            continue
        index = int(utterance.get("index", len(turns)))
        first_response = next(
            (
                frame
                for frame in frames
                if frame["t_ns"] >= last_sample_ns
                and isinstance(frame.get("rms_dbfs"), (int, float))
                and float(frame["rms_dbfs"]) > RMS_THRESHOLD_DBFS
            ),
            None,
        )
        v2v_ms = (
            (first_response["t_ns"] - last_sample_ns) / _MS if first_response is not None else None
        )
        if v2v_ms is None:
            issues.append(
                f"{session_id}: no agent frame above {RMS_THRESHOLD_DBFS:g} dBFS "
                f"after utterance {index}"
            )
        turns.append(
            _CallerTurn(
                index=index,
                last_sample_ns=last_sample_ns,
                v2v_ms=v2v_ms,
                kind=str(utterance["kind"]),
            )
        )
    return turns


def _record_frames(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Frames from either shape a call record can use on disk.

    ``records.save_call`` writes the compact columnar layout
    (``{"t_ns": [...], "rms_dbfs": [...], ...}``, interfaces.md section 4),
    while an in-memory draft may carry a list of frame objects.  Both are
    accepted so the budget works on a saved run and on a hand-built fixture.
    """
    payload = record.get("frames")
    if isinstance(payload, Mapping):
        columns = [
            payload.get(name) or [] for name in ("t_ns", "rms_dbfs", "n_samples", "sample_rate")
        ]
        length = min((len(column) for column in columns), default=0)
        return [
            {
                "t_ns": int(columns[0][index]),
                "rms_dbfs": float(columns[1][index]),
                "n_samples": int(columns[2][index]),
                "sample_rate": int(columns[3][index]),
            }
            for index in range(length)
        ]
    if isinstance(payload, list):
        return [
            dict(frame)
            for frame in payload
            if isinstance(frame, Mapping) and isinstance(frame.get("t_ns"), int)
        ]
    return []


def _join(
    session_id: str,
    server_turns: list[_ServerTurn],
    caller_turns: list[_CallerTurn],
    issues: list[str],
    tolerance: float,
) -> list[TurnBudget]:
    by_id = {turn.turn_id: turn for turn in server_turns}
    if caller_turns and all(caller.index in by_id for caller in caller_turns):
        pairs = [(by_id[caller.index], caller) for caller in caller_turns]
        if len(pairs) != len(server_turns):
            issues.append(
                f"{session_id}: {len(server_turns)} server turns, {len(caller_turns)} caller "
                "utterances matched by turn_id"
            )
    else:
        if server_turns and caller_turns and len(server_turns) != len(caller_turns):
            issues.append(
                f"{session_id}: {len(server_turns)} server turns but {len(caller_turns)} "
                "caller utterances; paired the common prefix"
            )
        pairs = list(zip(server_turns, caller_turns, strict=False))
    rows: list[TurnBudget] = []
    for server, caller in pairs:
        residual = (
            None
            if server.stage_sum_ms is None or caller.v2v_ms is None
            else caller.v2v_ms - server.stage_sum_ms
        )
        within = (
            None
            if residual is None or caller.v2v_ms in (None, 0)
            else abs(residual) / abs(caller.v2v_ms) <= tolerance
        )
        rows.append(
            TurnBudget(
                session_id=session_id,
                turn_id=server.turn_id,
                interrupted=server.interrupted,
                stages_ms=server.stages_ms,
                stage_sum_ms=server.stage_sum_ms,
                caller_v2v_ms=caller.v2v_ms,
                residual_ms=residual,
                within_tolerance=within,
                kind=caller.kind,
            )
        )
    return rows


# -- aggregation -------------------------------------------------------------


def _reconcile(
    turns: list[TurnBudget],
    summary: EvalSummary,
    stage_sum: PercentileSummary,
    caller_v2v: PercentileSummary,
    tolerance: float,
    issues: list[str],
) -> tuple[bool, str]:
    joined = [row for row in turns if row.within_tolerance is not None]
    if joined:
        failing = [row for row in joined if not row.within_tolerance]
        if not failing:
            return True, f"{len(joined)}/{len(joined)} turns within {tolerance:.0%}"
        examples = ", ".join(
            f"{row.session_id}/turn {row.turn_id} ({row.residual_ms:+.0f} ms on "
            f"{row.caller_v2v_ms:.0f} ms)"
            for row in failing[:3]
        )
        issues.append(f"{len(failing)}/{len(joined)} turns outside {tolerance:.0%}: {examples}")
        return False, f"{len(failing)}/{len(joined)} turns outside {tolerance:.0%}"

    # No per-turn joins: reconcile the two aggregates (a difference of
    # durations, still never a cross-clock timestamp subtraction).
    summary_v2v = summary.metrics.v2v_ms
    caller_p50 = caller_v2v.p50_ms
    server_p50 = stage_sum.p50_ms
    if summary_v2v is not None and summary_v2v.p50 is not None:
        caller_p50 = caller_p50 if caller_p50 is not None else summary_v2v.p50
    if caller_p50 is None or server_p50 is None:
        issues.append("cannot reconcile: no caller v2v or no server stage sum")
        return False, "insufficient measurements"
    residual = caller_p50 - server_p50
    ok = abs(residual) / abs(caller_p50) <= tolerance if caller_p50 else False
    if not ok:
        issues.append(
            f"aggregate caller v2v p50 {caller_p50:.0f} ms vs stage sum p50 "
            f"{server_p50:.0f} ms (residual {residual:+.0f} ms)"
        )
    return ok, f"aggregate residual {residual:+.0f} ms on {caller_p50:.0f} ms"


def _summary_aggregates(
    summary: EvalSummary,
    stages: dict[str, PercentileSummary],
    stage_sum: PercentileSummary,
    caller_v2v: PercentileSummary,
) -> tuple[dict[str, PercentileSummary], PercentileSummary, PercentileSummary]:
    """Use the summary's own percentiles when a run has no per-turn records."""
    from_summary = summary.metrics.stages_ms
    if from_summary is not None:
        for name in STAGE_NAMES:
            value = getattr(from_summary, name, None)
            if value is not None and value.p50 is not None:
                stages[name] = PercentileSummary(n=value.n, p50_ms=value.p50, p95_ms=value.p95)
        if all(name in stages and stages[name].p50_ms is not None for name in SUM_STAGES):
            p50s = [stages[name].p50_ms for name in SUM_STAGES]
            p95s = [stages[name].p95_ms for name in SUM_STAGES]
            stage_sum = PercentileSummary(
                n=min(stages[name].n for name in SUM_STAGES),
                p50_ms=None
                if any(v is None for v in p50s)
                else sum(v for v in p50s if v is not None),
                p95_ms=None
                if any(v is None for v in p95s)
                else sum(v for v in p95s if v is not None),
            )
    summary_v2v = summary.metrics.v2v_ms
    if summary_v2v is not None and summary_v2v.p50 is not None:
        caller_v2v = PercentileSummary(
            n=summary_v2v.n, p50_ms=summary_v2v.p50, p95_ms=summary_v2v.p95
        )
    return stages, stage_sum, caller_v2v


def _int_or(value: Any, default: int) -> int:
    return int(value) if isinstance(value, int) else default


def _percentiles(values: Sequence[float]) -> PercentileSummary:
    samples = sorted(value for value in values if value is not None)
    if not samples:
        return PercentileSummary(n=0, p50_ms=None, p95_ms=None)
    return PercentileSummary(
        n=len(samples),
        p50_ms=_percentile(samples, 0.50),
        p95_ms=_percentile(samples, 0.95),
    )


def _percentile(sorted_samples: Sequence[float], fraction: float) -> float:
    index = max(0, math.ceil(fraction * len(sorted_samples)) - 1)
    return sorted_samples[min(index, len(sorted_samples) - 1)]


def _stage_sum(stages: Mapping[str, float]) -> float | None:
    if not all(name in stages for name in SUM_STAGES):
        return None
    return sum(stages[name] for name in SUM_STAGES)


def _diff_ms(marks: Mapping[str, int | None], start: str, end: str) -> float | None:
    first = marks.get(start)
    second = marks.get(end)
    if first is None or second is None:
        return None
    return max(0, second - first) / _MS


def _ms_cell(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"
