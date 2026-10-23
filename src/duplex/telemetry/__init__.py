"""Telemetry for the agent: OpenTelemetry spans, PII masking and per-turn traces.

The modules here are independent of the agent package so they can be imported
from tests and the evaluation harness without pulling in the session:

* :mod:`duplex.telemetry.otel` -- tracer provider setup (OTLP, memory or none);
* :mod:`duplex.telemetry.pii` -- masking for anything that leaves the process;
* :mod:`duplex.telemetry.turn_trace` -- the ``Tracer`` implementation that
  turns session marks into spans, ``turn.metrics`` data and
  ``runs/<session_id>/trace.v1.json``;
* :mod:`duplex.telemetry.loop_lag` -- event-loop lag sampling;
* :mod:`duplex.telemetry.runtime_stats` -- one snapshot of the process state.

Masking is applied at the boundary, not at the call sites: spans, span events
and the trace file are built from already-masked attributes wherever the text
came from a caller or a tool.
"""

from __future__ import annotations

__all__: list[str] = []
