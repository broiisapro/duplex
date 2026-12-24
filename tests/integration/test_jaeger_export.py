"""End-to-end OTLP export: TurnTrace -> Jaeger -> query API (PRD FR-1.25).

Marked ``livekit`` because it needs the local stack.  With
``DUPLEX_PORT_BASE`` exported it uses the scheme's OTLP gRPC port (``B+317``)
and Jaeger UI port (``B+686``); the test skips with a clear message when no
stack is reachable, so the unit job is unaffected.

The test drives one interrupted turn with a tool call through the real
:class:`~duplex.telemetry.turn_trace.TurnTrace`, whose ``close`` flushes the
batch exporter, then polls the Jaeger query API until the trace shows up (30 s
deadline, no fixed sleeps).  It asserts the root ``turn`` span, its children,
the parent references and the masked tool arguments.

Jaeger v2.22 in this stack serves the stable OTLP-JSON query API at
``/api/v3/traces`` (the older internal ``/api/*`` JSON API is not exposed by
this build, and ``/api/traces`` answers 404).  The query is filtered by
service and a start-time window; ``result.resourceSpans`` is flat, so the
spans are grouped by ``traceId`` and the group carrying our ``session_id`` is
the one under test.

Inspecting barge-in spans by hand for an audit (base 17000 here)::

    DUPLEX_PORT_BASE=17000 make infra-up
    curl -s 'http://127.0.0.1:17686/api/v3/traces?query.service_name=duplex-agent' \\
      | python3 -m json.tool | grep -E '"name": "(bargein|turn)'

In the Jaeger UI (``http://127.0.0.1:17686/jaeger/``) search service
``duplex-agent`` and open the trace whose ``session_id`` attribute matches the
run; the ``bargein.pause`` and ``bargein.cancel`` children are point spans at
the VAD speech start and the confirmed cancellation.  ``make infra-down``
afterwards.
"""

from __future__ import annotations

import json
import socket
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.schemas.trace import validate_trace
from duplex.telemetry.otel import SERVICE_NAME, setup_tracing
from duplex.telemetry.turn_trace import TurnTrace

pytestmark = pytest.mark.livekit

MS = 1_000_000
EXPORT_DEADLINE_S = 30.0
POLL_DEADLINE_S = 30.0
POLL_INTERVAL_S = 0.5


def _port_open(port: int, *, attempts: int = 10) -> bool:
    """Retry briefly: the shared Mac occasionally refuses a fresh socket."""
    for attempt in range(attempts):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            if attempt + 1 < attempts:
                time.sleep(0.2)
    return False


def _require_stack(settings: Settings) -> None:
    for label, port in (
        ("OTLP gRPC", settings.ports.otlp_grpc),
        ("Jaeger UI", settings.ports.jaeger_ui),
    ):
        if not _port_open(port):
            pytest.skip(
                f"{label} port {port} is not reachable; run "
                f"`DUPLEX_PORT_BASE={settings.port_base or 0} make infra-up`"
            )


def _tags(span: dict[str, Any]) -> dict[str, Any]:
    """Flatten OTLP JSON attributes (``{"key": ..., "value": {"<type>Value": ...}}``)."""
    tags: dict[str, Any] = {}
    for attribute in span.get("attributes") or []:
        value = attribute.get("value") or {}
        tags[attribute["key"]] = next(iter(value.values()), None)
    return tags


def _query_window() -> dict[str, str]:
    now = datetime.now(UTC)
    return {
        "query.service_name": SERVICE_NAME,
        "query.start_time_min": (now - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "query.start_time_max": (now + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "query.num_traces": "100",
    }


def _all_spans(payload: Any) -> list[dict[str, Any]]:
    result = payload.get("result") if isinstance(payload, dict) else None
    resource_spans = result.get("resourceSpans") if isinstance(result, dict) else None
    spans: list[dict[str, Any]] = []
    for resource in resource_spans or []:
        for scope in resource.get("scopeSpans") or []:
            spans.extend(span for span in scope.get("spans") or [] if isinstance(span, dict))
    return spans


def _find_session_spans(client: httpx.Client, session_id: str) -> list[dict[str, Any]] | None:
    response = client.get("/api/v3/traces", params=_query_window())
    if response.status_code in {404, 503}:
        # The query extension registers its routes a moment after the health
        # check passes; the poll loop retries until the deadline.
        return None
    response.raise_for_status()
    by_trace: dict[str, list[dict[str, Any]]] = {}
    for span in _all_spans(response.json()):
        by_trace.setdefault(str(span.get("traceId")), []).append(span)
    for spans in by_trace.values():
        if any(_tags(span).get("session_id") == session_id for span in spans):
            return spans
    return None


def _poll_for_spans(client: httpx.Client, session_id: str) -> list[dict[str, Any]]:
    deadline = time.monotonic() + POLL_DEADLINE_S
    while time.monotonic() < deadline:
        try:
            spans = _find_session_spans(client, session_id)
        except httpx.TransportError:
            spans = None
        if spans is not None:
            return spans
        time.sleep(POLL_INTERVAL_S)
    pytest.fail(
        f"session {session_id!r} did not appear in Jaeger within {POLL_DEADLINE_S:.0f} s "
        f"(query {client.base_url}/api/v3/traces service={SERVICE_NAME})"
    )


def test_turn_spans_reach_jaeger_with_masked_attributes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings.from_env()
    _require_stack(settings)
    # The exporter gives up after 10 s by default and drops the spans, so a
    # collector that stalls for longer would leave nothing to poll for.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", str(int(EXPORT_DEADLINE_S)))
    session_id = f"jaeger-check-{uuid.uuid4().hex[:12]}"
    clock = FakeClock(start_ns=0)
    handle = setup_tracing(settings, exporter="otlp")
    trace = TurnTrace(
        session_id,
        clock,
        tracer_provider=handle,
        runs_dir=tmp_path / "runs",
        engines={
            "vad": "silero",
            "eot": "smart-turn-v3.2",
            "asr": "fake",
            "llm": "scripted",
            "tts": "fake",
        },
    )
    try:
        trace.begin_turn(0, user_text="Book Tuesday at two. My number is 604-555-0142.")
        for name, value in {
            "speech_start": 100,
            "speech_end": 1_000,
            "eot_detector_start": 1_210,
            "eot_detector_end": 1_245,
            "eot": 1_250,
            "asr_final": 1_300,
            "llm_first_token": 1_900,
            "tts_first_audio": 2_300,
            "first_frame_out": 2_305,
            "bargein.pause": 2_400,
            "bargein.cancel": 2_450,
        }.items():
            trace.mark(name, 0, value * MS)
        trace.tool_call(
            0,
            call_id="call-jaeger-1",
            name="propose_booking",
            args_masked='{"caller_name": "Jane Doe", "phone": "604-555-0142"}',
            start_ns=1_950 * MS,
            end_ns=2_000 * MS,
            ok=True,
        )
        clock.advance(2_500)
        metrics = trace.end_turn(0, interrupted=True, agent_text_played="I can help with that —")
        trace.close(session_end_reason="caller_hangup")
        assert metrics is not None
        assert metrics.interrupted is True

        trace_file = validate_trace(
            json.loads((tmp_path / "runs" / session_id / "trace.v1.json").read_text())
        )
        assert trace_file.turns[0].interrupted is True

        with httpx.Client(
            base_url=f"http://127.0.0.1:{settings.ports.jaeger_ui}", timeout=10.0
        ) as client:
            spans = _poll_for_spans(client, session_id)
    finally:
        handle.shutdown()

    by_name = {span["name"]: span for span in spans}
    expected = {
        "turn",
        "vad.endpoint",
        "turn.eot",
        "asr.final",
        "llm.ttft",
        "llm.generate",
        "tts.first_audio",
        "playback.first_frame",
        "tool.call",
        "bargein.pause",
        "bargein.cancel",
    }
    assert expected <= set(by_name), sorted(by_name)

    root = by_name["turn"]
    root_tags = _tags(root)
    assert root_tags["session_id"] == session_id
    assert str(root_tags["turn_id"]) == "0"
    assert root_tags["interrupted"] is True
    assert "scripted" in str(root_tags["engines"])

    root_span_id = root["spanId"]
    for name in expected - {"turn"}:
        assert by_name[name].get("parentSpanId") == root_span_id, f"{name} is not a child"

    # Jaeger's OTLP JSON keeps nanosecond timestamps as strings.
    root_start = int(root["startTimeUnixNano"])
    root_end = int(root["endTimeUnixNano"])
    for name in expected:
        span = by_name[name]
        start = int(span["startTimeUnixNano"])
        end = int(span["endTimeUnixNano"])
        assert root_start <= start < end <= root_end, name
    assert root_end - root_start == 2_500 * MS
    assert int(by_name["vad.endpoint"]["startTimeUnixNano"]) == root_start + 1_000 * MS
    assert int(by_name["playback.first_frame"]["endTimeUnixNano"]) == root_start + 2_305 * MS

    tool_tags = _tags(by_name["tool.call"])
    assert tool_tags["args_masked"].startswith("{")
    assert "***-***-0142" in tool_tags["args_masked"]
    assert "[name]" in tool_tags["args_masked"]
    exported = json.dumps(tool_tags)
    assert "604-555-0142" not in exported
    assert "Jane Doe" not in exported
    assert tool_tags["call_id"] == "call-jaeger-1"

    pause = by_name["bargein.pause"]
    cancel = by_name["bargein.cancel"]
    assert int(cancel["startTimeUnixNano"]) >= int(pause["startTimeUnixNano"])
    assert all(span["traceId"] == root["traceId"] for span in spans)
