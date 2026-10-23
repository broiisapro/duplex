"""OpenTelemetry tracer-provider setup for the agent (PRD FR-1.25).

One process owns one provider; sessions share it and are distinguished by
``session_id`` attributes on their spans.  Three export modes exist:

``otlp``
    Batch-export spans over OTLP gRPC to Jaeger (or any collector) at
    ``Settings.otlp_endpoint`` -- ``OTEL_EXPORTER_OTLP_ENDPOINT`` when set,
    otherwise the port scheme's ``B+317``.  The batch processor exports on its
    own thread, so neither exporting nor a slow collector blocks the event
    loop.
``memory``
    Keep finished spans in an :class:`InMemorySpanExporter` for tests.  Spans
    are exported synchronously when they end, so assertions need no waiting.
``none``
    A no-op handle for paths where tracing is switched off.

Nothing here installs the provider as the process-global one: tests, the
server and the eval harness each create their own handle, and a process-wide
set-once provider would make that impossible.  Pass the handle's tracer (or
provider) to :class:`duplex.telemetry.turn_trace.TurnTrace`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import duplex
from duplex.core.config import Settings

__all__ = ["SERVICE_NAME", "TracingHandle", "setup_tracing"]

#: ``service.name`` of every span the agent exports; the Jaeger query uses it.
SERVICE_NAME = "duplex-agent"

#: Instrumentation-scope name for spans created by the agent.
INSTRUMENTATION_NAME = "duplex.agent"

type ExportMode = Literal["otlp", "memory", "none"]

#: Flush budget for a batch exporter; bounded so shutdown cannot hang a
#: session teardown when the collector is unreachable.
_EXPORT_TIMEOUT_MS = 5_000


@dataclass(slots=True)
class TracingHandle:
    """The provider and exporter owned by one process, plus their lifecycle.

    ``provider`` is ``None`` for the ``none`` mode; ``tracer()`` still returns
    a working no-op tracer so callers never branch on the mode.  ``shutdown``
    is idempotent and flushes pending spans first.
    """

    kind: ExportMode
    provider: TracerProvider | None = None
    exporter: SpanExporter | None = None
    _shut_down: bool = field(default=False, init=False, repr=False)

    def tracer(self, name: str = INSTRUMENTATION_NAME) -> trace.Tracer:
        """A tracer from this handle's provider (no-op when tracing is off)."""
        if self.provider is None:
            return trace.NoOpTracerProvider().get_tracer(name)
        return self.provider.get_tracer(name)

    @property
    def memory_exporter(self) -> InMemorySpanExporter:
        """The in-memory exporter; raises when this handle is not in memory mode."""
        if not isinstance(self.exporter, InMemorySpanExporter):
            msg = f"tracing handle is in {self.kind!r} mode; no in-memory exporter"
            raise TypeError(msg)
        return self.exporter

    def force_flush(self, timeout_millis: int = _EXPORT_TIMEOUT_MS) -> bool:
        """Ask the provider to export everything queued; ``True`` when it did."""
        if self.provider is None:
            return True
        return self.provider.force_flush(timeout_millis)

    def shutdown(self) -> None:
        """Flush and stop the provider. Idempotent; safe after a failed export."""
        if self._shut_down:
            return
        self._shut_down = True
        if self.provider is not None:
            self.provider.shutdown()

    async def ashutdown(self) -> None:
        """``shutdown`` off the event loop (batch export may wait on the network)."""
        await asyncio.to_thread(self.shutdown)

    def __enter__(self) -> TracingHandle:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()


def setup_tracing(settings: Settings, *, exporter: ExportMode = "otlp") -> TracingHandle:
    """Build the process's tracer provider for ``exporter``.

    ``otlp`` uses ``settings.otlp_endpoint`` and picks TLS from the URL scheme
    (``https://`` secure, everything else insecure -- local Jaeger speaks
    plaintext gRPC).  ``memory`` is the test mode; ``none`` disables tracing.
    """
    if exporter not in ("otlp", "memory", "none"):
        msg = f"unknown tracing exporter {exporter!r}; expected 'otlp', 'memory' or 'none'"
        raise ValueError(msg)
    if exporter == "none":
        return TracingHandle(kind="none")
    if exporter == "memory":
        memory = InMemorySpanExporter()
        provider = _provider()
        provider.add_span_processor(SimpleSpanProcessor(memory))
        return TracingHandle(kind="memory", provider=provider, exporter=memory)
    otlp = _otlp_exporter(settings.otlp_endpoint)
    provider = _provider()
    provider.add_span_processor(BatchSpanProcessor(otlp, export_timeout_millis=_EXPORT_TIMEOUT_MS))
    return TracingHandle(kind="otlp", provider=provider, exporter=otlp)


def _provider() -> TracerProvider:
    resource = Resource.create(
        {
            "service.name": SERVICE_NAME,
            "service.version": duplex.__version__,
        }
    )
    return TracerProvider(resource=resource)


def _otlp_exporter(endpoint: str) -> SpanExporter:
    return OTLPSpanExporter(endpoint=endpoint, insecure=not endpoint.startswith("https://"))
