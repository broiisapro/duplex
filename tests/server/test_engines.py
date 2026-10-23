"""The server's engine access: one delegation point to the agent factory.

The factory is owned by the agent workstream; these tests pin that the server
uses it directly (no second engine implementation) and that the real
``EngineSet`` satisfies the shape the session manager consumes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from duplex.agent.config import SessionConfig
from duplex.agent.factory import EngineSet
from duplex.agent.factory import build_session as agent_build_session
from duplex.agent.factory import load_engines as agent_load_engines
from duplex.core.types import Done, TextDelta
from duplex.server.engines import EngineProfile, EngineSetLike, build_session, load_engines
from duplex.testing.fakes import (
    FakeASR,
    FakeToolBackend,
    FakeTTS,
    FakeTurnDetector,
    FakeVAD,
    ScriptedProvider,
)
from duplex.turn.endpointer import EndpointerConfig


def test_load_engines_is_the_agent_factory() -> None:
    assert load_engines is agent_load_engines


def test_build_session_is_the_agent_factory() -> None:
    assert build_session is agent_build_session


def test_engine_profile_is_the_cross_agent_literal() -> None:
    profile: EngineProfile = "fake"
    assert profile in ("real", "fake")


def test_the_real_engine_set_satisfies_the_server_protocol() -> None:
    """A typing-level check: the factory's EngineSet is what the manager expects."""
    accepts(_engine_set())


def accepts(engines: EngineSetLike) -> Mapping[str, str]:
    return engines.names


def test_a_manager_double_satisfies_the_protocol(engines: Any) -> None:
    assert isinstance(engines.profile, str)
    assert isinstance(engines.names, dict)


def _engine_set() -> EngineSet:
    """A real EngineSet value built from in-memory engines (no models)."""
    return EngineSet(
        profile="fake",
        names={"vad": "silero", "tts": "fake"},
        vad_factory=FakeVAD,
        detector=FakeTurnDetector(),
        asr=FakeASR(["hello"]),
        tts=FakeTTS(),
        llm_factory=lambda: ScriptedProvider([[TextDelta("Hi."), Done({}, "stop")]]),
        tools=FakeToolBackend(),
        endpointer_config=EndpointerConfig(),
        session_config=SessionConfig(session_id="engine-test"),
    )
