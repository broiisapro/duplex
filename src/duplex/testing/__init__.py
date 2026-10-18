"""Deterministic test doubles and pytest helpers for Duplex.

``duplex.testing.fakes`` implements every protocol in ``duplex.core.protocols``
with no network, no real models and no real time (inject a ``FakeClock``);
``duplex.testing.fixtures`` adds pytest fixtures and audio generators. The
fakes are re-exported here for convenience; pytest fixtures must be imported
from ``duplex.testing.fixtures`` directly (that module imports pytest).
"""

from duplex.testing.fakes import (
    FAKE_TTS_VOICES,
    FakeASR,
    FakeASRStream,
    FakeToolBackend,
    FakeTransport,
    FakeTTS,
    FakeTurnDetector,
    FakeVAD,
    OutboundFrame,
    ScriptedProvider,
)

__all__ = [
    "FAKE_TTS_VOICES",
    "FakeASR",
    "FakeASRStream",
    "FakeTTS",
    "FakeToolBackend",
    "FakeTransport",
    "FakeTurnDetector",
    "FakeVAD",
    "OutboundFrame",
    "ScriptedProvider",
]
