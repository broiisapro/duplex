"""TurnTrace: the session's ``Tracer`` implementation.

A session calls :meth:`TurnTrace.begin_turn` when a user turn opens, records
named truth points with :meth:`TurnTrace.mark` (server monotonic nanoseconds
from the session's :class:`~duplex.core.clock.Clock`), reports tool calls with
:meth:`TurnTrace.tool_call`, and closes the turn with
:meth:`TurnTrace.end_turn`.  ``end_turn`` computes the stage waterfall and
returns a :class:`TurnMetricsData` for the ``turn.metrics`` event; the same
numbers are written to ``runs/<session_id>/trace.v1.json`` on
:meth:`TurnTrace.close`, alongside one OTel span tree per turn:

``turn`` (root: session_id, turn_id, engines, interrupted)
├── ``vad.endpoint``      speech_end -> eot
├── ``turn.eot``          the Smart Turn call (or a point at eot)
├── ``asr.final``         eot -> asr_final
├── ``llm.ttft``          asr_final -> llm_first_token
├── ``llm.generate``      llm_first_token -> llm_done
├── ``tts.first_audio``   llm_first_token -> tts_first_audio
├── ``playback.first_frame``  tts_first_audio -> first_frame_out
├── ``tool.call``         one per tool call, with masked arguments
└── ``bargein.pause`` / ``bargein.cancel``  point spans

**Stage definitions** (the latency-budget table in :mod:`duplex_eval.budget` uses
the same ones)::

    endpoint        = eot - speech_end
    eot_decision    = eot_detector_end - eot_detector_start   (inside endpoint)
    asr_final       = asr_final - eot
    llm_ttft        = llm_first_token - asr_final
    tts_first_audio = tts_first_audio - llm_first_token
    first_frame_out = first_frame_out - tts_first_audio
    v2v_server_ms   = first_frame_out - speech_end
    server_pause_ms = bargein.pause - bargein.speech_start

A stage whose marks are missing is omitted, never negative: an interrupted
turn simply has a shorter waterfall.  When the end-of-turn detector did not
run (a silence-only decision), ``eot_decision`` is ``0.0`` if the turn
committed, otherwise omitted.  Out-of-order marks (which the session should
never produce) are clamped to zero rather than reported as negative durations.

Clocks: every mark is a duration on the session's monotonic clock.  The
single conversion to wall-clock epoch time happens in :meth:`_epoch_ns`, with
one offset captured at construction, and only for span timestamps -- the
trace file keeps marks relative to session start.

PII: caller text, agent text and tool arguments go through
:func:`duplex.telemetry.pii.mask_text` on the way into spans and the trace
file.  Nothing from the caller leaves the process unmasked.  With
``keep_words=False`` (the public demo) those texts, and the tools' error texts,
are dropped as they come in: only timings, tool names and results are left.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from duplex.agent.ports import TurnMetricsData
from duplex.core.clock import Clock
from duplex.schemas.trace import ToolCallTrace, TraceFile, TurnMarks
from duplex.schemas.trace import TurnTrace as TurnTraceModel
from duplex.telemetry.otel import TracingHandle
from duplex.telemetry.pii import mask_attrs, mask_text

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

__all__ = ["TurnMetricsData", "TurnTrace"]

#: Stage names in waterfall order, as used by ``stages_ms`` and the budget table.
STAGE_ORDER: tuple[str, ...] = (
    "endpoint",
    "eot_decision",
    "asr_final",
    "llm_ttft",
    "tts_first_audio",
    "first_frame_out",
)

#: Marks that go into the fixed ``t`` fields of the trace schema.
_TRACE_FIELDS: tuple[str, ...] = (
    "speech_end",
    "eot",
    "asr_final",
    "llm_first_token",
    "tts_first_audio",
    "first_frame_out",
)

#: Stage names that sum to ``v2v_server_ms`` (``eot_decision`` is inside endpoint).
_SUM_STAGES: tuple[str, ...] = (
    "endpoint",
    "asr_final",
    "llm_ttft",
    "tts_first_audio",
    "first_frame_out",
)

_MS = 1_000_000


@dataclass(slots=True)
class _ToolCall:
    call_id: str
    name: str
    args_masked: str
    start_ns: int
    end_ns: int
    ok: bool
    error: str | None


@dataclass(slots=True)
class _Turn:
    turn_id: int
    user_text: str = ""
    engines: dict[str, str] = field(default_factory=dict)
    marks: dict[str, int] = field(default_factory=dict)
    tool_calls: list[_ToolCall] = field(default_factory=list)
    interrupted: bool = False
    agent_text_played: str = ""
    ended: bool = False


class TurnTrace:
    """Collect one session's turns and export them as spans and a trace file.

    ``tracer_provider`` accepts the process's :class:`TracingHandle` (its
    provider is used) or a bare ``TracerProvider``; ``None`` disables span
    export but the trace file is still written.  ``engines`` names the engines
    used by role and is overridable per turn.
    """

    def __init__(
        self,
        session_id: str,
        clock: Clock,
        *,
        tracer_provider: TracerProvider | TracingHandle | None = None,
        runs_dir: Path = Path("runs"),
        engines: Mapping[str, str] | None = None,
        keep_words: bool = True,
    ) -> None:
        self._session_id = session_id
        self._keep_words = keep_words
        self._clock = clock
        self._runs_dir = Path(runs_dir)
        self._engines = dict(engines or {})
        self._start_ns = clock.now_ns()
        #: One wall-clock/monotonic offset; spans are the only epoch consumers.
        self._epoch_offset_ns = time.time_ns() - self._start_ns
        if isinstance(tracer_provider, TracingHandle):
            tracer_provider = tracer_provider.provider
        self._provider: TracerProvider | None = tracer_provider
        self._tracer: Tracer | None = (
            tracer_provider.get_tracer("duplex.agent") if tracer_provider is not None else None
        )
        self._turns: dict[int, _Turn] = {}
        self._closed = False

    # -- recording ----------------------------------------------------------

    def begin_turn(
        self,
        turn_id: int,
        *,
        user_text: str = "",
        engines: Mapping[str, str] | None = None,
    ) -> None:
        """Open ``turn_id``; a repeated id starts that turn's marks over."""
        if self._closed:
            return
        turn = self._turns.get(turn_id)
        if turn is None:
            turn = _Turn(turn_id=turn_id)
            self._turns[turn_id] = turn
        turn.user_text = user_text if self._keep_words else ""
        turn.engines = dict(engines) if engines is not None else dict(self._engines)
        turn.marks = {}
        turn.tool_calls = []
        turn.interrupted = False
        turn.agent_text_played = ""
        turn.ended = False

    def mark(self, name: str, turn_id: int, t_ns: int | None = None) -> None:
        """Record ``name`` at ``t_ns`` (default: the clock now) for ``turn_id``."""
        if self._closed:
            return
        turn = self._turn_for(turn_id)
        turn.marks[name] = self._clock.now_ns() if t_ns is None else t_ns

    def tool_call(
        self,
        turn_id: int,
        *,
        call_id: str,
        name: str,
        args_masked: str,
        start_ns: int,
        end_ns: int,
        ok: bool,
        error: str | None = None,
    ) -> None:
        """Record one tool call with already-masked arguments (masked again here)."""
        if self._closed:
            return
        turn = self._turn_for(turn_id)
        turn.tool_calls.append(
            _ToolCall(
                call_id=call_id,
                name=name,
                args_masked=mask_text(args_masked) if self._keep_words else "",
                start_ns=start_ns,
                end_ns=max(start_ns, end_ns),
                ok=ok,
                error=mask_text(error) if error and self._keep_words else None,
            )
        )

    def end_turn(
        self,
        turn_id: int,
        *,
        interrupted: bool,
        agent_text_played: str = "",
    ) -> TurnMetricsData | None:
        """Close ``turn_id``, emit its spans and return the stage metrics.

        Returns ``None`` when the turn was already ended (or the trace is
        closed), so the session never sends a duplicate ``turn.metrics``.
        """
        if self._closed:
            return None
        turn = self._turns.get(turn_id)
        if turn is None:
            turn = self._turn_for(turn_id)
        if turn.ended:
            return None
        turn.interrupted = interrupted
        turn.agent_text_played = agent_text_played if self._keep_words else ""
        turn.ended = True
        end_ns = self._clock.now_ns()
        stages, v2v_server_ms, server_pause_ms = self._stages(turn)
        self._emit_spans(turn, end_ns)
        return TurnMetricsData(
            turn_id=turn_id,
            interrupted=interrupted,
            stages_ms=stages,
            v2v_server_ms=v2v_server_ms,
            server_pause_ms=server_pause_ms,
        )

    # -- teardown -----------------------------------------------------------

    def close(self, *, session_end_reason: str | None = None) -> None:
        """Finish any open turns, flush spans and write ``trace.v1.json``."""
        if self._closed:
            return
        self._closed = True
        for turn in list(self._turns.values()):
            if not turn.ended:
                turn.ended = True
                turn.interrupted = True
                self._emit_spans(turn, self._clock.now_ns())
        self._write_trace(session_end_reason)
        if self._provider is not None:
            self._provider.force_flush(5_000)

    def __enter__(self) -> TurnTrace:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- stage math ---------------------------------------------------------

    def _turn_for(self, turn_id: int) -> _Turn:
        turn = self._turns.get(turn_id)
        if turn is None:
            turn = _Turn(turn_id=turn_id, engines=dict(self._engines))
            self._turns[turn_id] = turn
        return turn

    def _stages(self, turn: _Turn) -> tuple[dict[str, float], float | None, float | None]:
        marks = turn.marks
        stages: dict[str, float] = {}

        endpoint = _diff_ms(marks, "speech_end", "eot")
        if endpoint is not None:
            stages["endpoint"] = endpoint

        detector = _diff_ms(marks, "eot_detector_start", "eot_detector_end")
        if detector is not None:
            stages["eot_decision"] = detector
        elif "eot" in marks:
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

        v2v = _diff_ms(marks, "speech_end", "first_frame_out")
        pause = _diff_ms(marks, "bargein.speech_start", "bargein.pause")
        return stages, v2v, pause

    # -- spans --------------------------------------------------------------

    def _emit_spans(self, turn: _Turn, end_ns: int) -> None:
        if self._tracer is None:
            return
        marks = turn.marks
        root_start = min([self._start_ns, *marks.values()], default=self._start_ns)
        root_end = max([end_ns, *marks.values()])
        root = self._tracer.start_span(
            "turn",
            start_time=self._epoch_ns(root_start),
            attributes={
                # Not masked: the server makes this id, and one with ten digits
                # in a row would be taken for a phone number and lost.
                "session_id": self._session_id,
                **mask_attrs(
                    {
                        "turn_id": turn.turn_id,
                        "engines": _engines_text(turn.engines),
                        "interrupted": turn.interrupted,
                        **{f"engine.{role}": name for role, name in turn.engines.items()},
                    }
                ),
            },
        )
        try:
            with trace.use_span(root, end_on_exit=False):
                for name, start, end, attrs in self._children(turn, end_ns):
                    child_start = _clamp(start, root_start, root_end)
                    child_end = _clamp(end, child_start, root_end)
                    child = self._tracer.start_span(
                        name,
                        start_time=self._epoch_ns(child_start),
                        attributes=mask_attrs(attrs),
                    )
                    child.end(end_time=self._epoch_ns(child_end))
        finally:
            root.end(end_time=self._epoch_ns(root_end))

    def _children(self, turn: _Turn, end_ns: int) -> list[tuple[str, int, int, dict[str, Any]]]:
        marks = turn.marks
        spans: list[tuple[str, int, int, dict[str, Any]]] = []

        def span(name: str, start: str, end: str, **attrs: Any) -> None:
            if start in marks and end in marks:
                spans.append((name, marks[start], marks[end], attrs))

        span("vad.endpoint", "speech_end", "eot", stage="endpoint")
        detector_start = marks.get("eot_detector_start")
        detector_end = marks.get("eot_detector_end")
        if detector_start is not None and detector_end is not None:
            spans.append(("turn.eot", detector_start, detector_end, {"stage": "eot_decision"}))
        elif "eot" in marks:
            spans.append(("turn.eot", marks["eot"], marks["eot"], {"stage": "eot_decision"}))
        span("asr.final", "eot", "asr_final", stage="asr_final")
        span("llm.ttft", "asr_final", "llm_first_token", stage="llm_ttft")
        span("tts.first_audio", "llm_first_token", "tts_first_audio", stage="tts_first_audio")
        span("playback.first_frame", "tts_first_audio", "first_frame_out", stage="first_frame_out")

        if "llm_first_token" in marks:
            generate_end = next(
                (
                    marks[name]
                    for name in ("llm_done", "playback_done", "bargein.cancel")
                    if name in marks
                ),
                end_ns,
            )
            spans.append(
                (
                    "llm.generate",
                    marks["llm_first_token"],
                    max(marks["llm_first_token"], generate_end),
                    {"stage": "llm_generate"},
                )
            )
        for name, mark_name, attrs in (
            ("bargein.pause", "bargein.pause", {"stage": "bargein_pause"}),
            ("bargein.cancel", "bargein.cancel", {"stage": "bargein_cancel"}),
        ):
            if mark_name in marks:
                at = marks[mark_name]
                spans.append((name, at, at, attrs))
        spans.extend(
            (
                "tool.call",
                call.start_ns,
                call.end_ns,
                {
                    "call_id": call.call_id,
                    "name": call.name,
                    "args_masked": call.args_masked,
                    "ok": call.ok,
                    **({"error": call.error} if call.error else {}),
                },
            )
            for call in turn.tool_calls
        )
        # Stable, chronological order for exporters that preserve insertion order.
        spans.sort(key=lambda item: (item[1], item[0]))
        return spans

    def _epoch_ns(self, t_mono_ns: int) -> int:
        return t_mono_ns + self._epoch_offset_ns

    # -- trace file ---------------------------------------------------------

    def _write_trace(self, session_end_reason: str | None) -> None:
        trace_file = TraceFile(
            session_id=self._session_id,
            engines=dict(self._engines),
            turns=[self._trace_turn(turn) for turn in sorted(self._turns.values(), key=_id)],
            session_end_reason=session_end_reason,
        )
        directory = self._runs_dir / _safe_dirname(self._session_id)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "trace.v1.json"
        payload = json.dumps(
            trace_file.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False
        )
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(path)

    def _trace_turn(self, turn: _Turn) -> TurnTraceModel:
        marks = _sanitized_marks(turn.marks, self._start_ns)
        calls = [
            ToolCallTrace(
                call_id=call.call_id,
                name=call.name,
                args_json=call.args_masked if self._keep_words else None,
                ok=call.ok,
                error=call.error,
                t_ms=max(0, round((call.end_ns - call.start_ns) / _MS)),
            )
            for call in turn.tool_calls
        ]
        return TurnTraceModel(
            turn_id=turn.turn_id,
            user_text=mask_text(turn.user_text),
            agent_text_played=mask_text(turn.agent_text_played),
            interrupted=turn.interrupted,
            t=TurnMarks.model_validate(marks),
            tool_calls=calls,
        )


def _id(turn: _Turn) -> int:
    return turn.turn_id


def _engines_text(engines: Mapping[str, str]) -> str:
    return ",".join(f"{role}={name}" for role, name in sorted(engines.items()))


def _diff_ms(marks: Mapping[str, int], start: str, end: str) -> float | None:
    """``end - start`` in ms, clamped at zero; ``None`` when a mark is missing."""
    if start not in marks or end not in marks:
        return None
    return max(0, marks[end] - marks[start]) / _MS


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def _safe_dirname(session_id: str) -> str:
    name = session_id.replace("/", "_").replace("\\", "_").strip()
    if name in {"", ".", ".."}:
        return "session"
    return name


def _sanitized_marks(marks: Mapping[str, int], start_ns: int) -> dict[str, int]:
    """Relative trace marks that satisfy ``TurnMarks``' ordering invariants.

    The session records these in order; if it ever does not (a bug or a clock
    that jumped), the trace file must still validate.  Each pipeline mark is
    raised to its predecessor rather than dropped, and ``asr_final`` is kept
    between ``speech_end`` and ``llm_first_token`` because the schema requires
    that even though the final transcript and the end-of-turn decision race.
    """
    relative: dict[str, int] = {name: max(0, value - start_ns) for name, value in marks.items()}
    previous: int | None = None
    for name in ("speech_end", "eot", "llm_first_token", "tts_first_audio", "first_frame_out"):
        if name not in relative:
            continue
        if previous is not None:
            relative[name] = max(relative[name], previous)
        previous = relative[name]
    if "asr_final" in relative:
        low = relative.get("speech_end", relative["asr_final"])
        high = relative.get("llm_first_token", relative["asr_final"])
        relative["asr_final"] = max(low, min(relative["asr_final"], max(low, high)))
    return relative
