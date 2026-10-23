"""Tracer-provider setup: export modes, resource, flush and shutdown.

These tests never talk to a real collector: ``memory`` runs the real SDK path,
``otlp`` swaps the gRPC exporter for a recorder, and ``none`` checks the no-op
handle.  The Jaeger round trip is covered by ``tests/integration`` with the
marker that belongs to the stack.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from duplex import telemetry
from duplex.core.config import Settings
from duplex.telemetry.otel import SERVICE_NAME, TracingHandle, setup_tracing


class RecordingExporter(SpanExporter):
    """A real ``SpanExporter`` that keeps spans in memory instead of sending them."""

    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.spans: list[ReadableSpan] = []
        self.shutdown_called = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self.shutdown_called = True


@pytest.fixture
def otlp_exporter(monkeypatch: pytest.MonkeyPatch) -> RecordingExporter:
    recorder = RecordingExporter()

    def factory(**kwargs: Any) -> RecordingExporter:
        recorder.init_kwargs = kwargs
        return recorder

    monkeypatch.setattr(telemetry.otel, "OTLPSpanExporter", factory)
    return recorder


def settings(**env: str) -> Settings:
    return Settings.from_env(env)


def test_memory_mode_exports_spans_and_identifies_the_service() -> None:
    handle = setup_tracing(settings(), exporter="memory")

    with handle.tracer().start_as_current_span("turn", attributes={"turn_id": 0}):
        pass

    handle.shutdown()
    spans = handle.memory_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "turn"
    assert spans[0].attributes == {"turn_id": 0}
    assert spans[0].resource.attributes["service.name"] == SERVICE_NAME
    assert spans[0].resource.attributes["service.version"] == "0.1.0"


def test_memory_mode_uses_the_real_sdk_provider() -> None:
    handle = setup_tracing(settings(), exporter="memory")
    try:
        assert isinstance(handle.provider, TracerProvider)
        assert isinstance(handle.exporter, InMemorySpanExporter)
        assert handle.kind == "memory"
    finally:
        handle.shutdown()


def test_none_mode_is_a_working_no_op() -> None:
    handle = setup_tracing(settings(), exporter="none")
    assert handle.kind == "none"
    assert handle.provider is None
    assert handle.force_flush() is True
    with handle.tracer().start_as_current_span("turn") as span:
        assert span.is_recording() is False
    handle.shutdown()
    handle.shutdown()  # idempotent


def test_memory_exporter_property_rejects_other_modes() -> None:
    handle = setup_tracing(settings(), exporter="none")
    with pytest.raises(TypeError, match="no in-memory exporter"):
        _ = handle.memory_exporter


def test_otlp_mode_targets_the_port_scheme_endpoint(otlp_exporter: RecordingExporter) -> None:
    handle = setup_tracing(settings(DUPLEX_PORT_BASE="17000"), exporter="otlp")
    try:
        assert handle.kind == "otlp"
        assert otlp_exporter.init_kwargs == {
            "endpoint": "http://127.0.0.1:17317",
            "insecure": True,
        }
        assert isinstance(handle.provider, TracerProvider)
    finally:
        handle.shutdown()
    assert otlp_exporter.shutdown_called


def test_otlp_mode_honours_the_explicit_endpoint_and_https(
    otlp_exporter: RecordingExporter,
) -> None:
    handle = setup_tracing(
        settings(OTEL_EXPORTER_OTLP_ENDPOINT="https://collector.example:4317"), exporter="otlp"
    )
    try:
        assert otlp_exporter.init_kwargs == {
            "endpoint": "https://collector.example:4317",
            "insecure": False,
        }
    finally:
        handle.shutdown()


def test_otlp_mode_batches_and_flushes_on_force_flush(
    otlp_exporter: RecordingExporter,
) -> None:
    handle = setup_tracing(settings(DUPLEX_PORT_BASE="17000"), exporter="otlp")

    with handle.tracer().start_as_current_span("turn"):
        pass

    assert handle.force_flush(2_000) is True
    assert [span.name for span in otlp_exporter.spans] == ["turn"]
    handle.shutdown()


async def test_ashutdown_moves_the_flush_off_the_event_loop(
    otlp_exporter: RecordingExporter,
) -> None:
    handle = setup_tracing(settings(DUPLEX_PORT_BASE="17000"), exporter="otlp")
    handle.tracer().start_span("turn").end()
    await handle.ashutdown()
    assert [span.name for span in otlp_exporter.spans] == ["turn"]
    assert otlp_exporter.shutdown_called


def test_unknown_export_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown tracing exporter"):
        setup_tracing(settings(), exporter="stdout")  # type: ignore[arg-type]


def test_handle_can_be_used_as_a_context_manager() -> None:
    with setup_tracing(settings(), exporter="memory") as handle:
        assert isinstance(handle, TracingHandle)
        with handle.tracer().start_as_current_span("turn"):
            pass
    assert len(handle.memory_exporter.get_finished_spans()) == 1
