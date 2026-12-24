"""The session-side structural ports match the real wave-03 implementations.

``Endpointer`` (agent-a) is on main, so its conformance is a static mypy
assignment plus a runtime drive. ``ToolPolicy`` (agent-d) lands in the same
wave; until then the runtime test skips with that reason and the port is
exercised by the session tests' double.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from duplex.agent.config import SessionConfig, resolve_today_iso
from duplex.agent.ports import (
    EndOfTurnPort,
    EndpointerPort,
    NullTracer,
    PolicyDecisionPort,
    ToolPolicyPort,
    Tracer,
    TurnContextPort,
)
from duplex.core.clock import FakeClock
from duplex.core.types import AudioFrame, SpeechEnd, SpeechStart
from duplex.testing.fakes import FakeTurnDetector
from duplex.tools.policy import ConfirmedChange, PolicyDecision, ToolPolicy, TurnContext
from duplex.turn.endpointer import EndOfTurn, Endpointer


class _LocalDecision:
    def __init__(self, allowed: bool) -> None:
        self.allowed = allowed
        self.code: str | None = None
        self.message: str | None = None


class _LocalPolicy:
    def check(self, name: str, args: Mapping[str, object], ctx: Any) -> _LocalDecision:
        return _LocalDecision(allowed=True)

    def observe(self, name: str, args: Mapping[str, object], result: Mapping[str, object]) -> None:
        return None

    def reset(self) -> None:
        return None

    @property
    def confirmed(self) -> tuple[ConfirmedChange, ...]:
        return ()


class _TurnContext:
    def __init__(self, previous: str, last: str) -> None:
        self.previous_agent_text_played = previous
        self.last_user_text = last


def _endpointer_conforms(endpointer: Endpointer) -> EndpointerPort:
    return endpointer


def _end_of_turn_conforms(eot: EndOfTurn) -> EndOfTurnPort:
    return eot


def _policy_conforms(policy: _LocalPolicy) -> ToolPolicyPort:
    return policy


def _real_policy_conforms(policy: ToolPolicy) -> ToolPolicyPort:
    return policy


def _real_context_conforms(ctx: TurnContext) -> TurnContextPort:
    return ctx


def _real_decision_conforms(decision: PolicyDecision) -> PolicyDecisionPort:
    return decision


def _decision_conforms(decision: _LocalDecision) -> PolicyDecisionPort:
    return decision


def _tracer_conforms(tracer: NullTracer) -> Tracer:
    return tracer


def test_real_endpointer_conforms_to_the_port() -> None:
    clock = FakeClock()
    endpointer: EndpointerPort = _endpointer_conforms(Endpointer(None, clock))
    assert endpointer.in_turn is False
    endpointer.reset()


async def test_the_real_endpointer_reports_a_conforming_end_of_turn() -> None:
    clock = FakeClock()
    endpointer = Endpointer(FakeTurnDetector([1.0]), clock)
    frame = AudioFrame(pcm=np.zeros(320, dtype=np.int16), sample_rate=16000, t_mono_ns=0)
    endpointer.on_frame(frame)
    endpointer.on_vad(SpeechStart(t_mono_ns=0))
    endpointer.on_vad(SpeechEnd(t_mono_ns=0))
    waiter = asyncio.ensure_future(endpointer.next_end_of_turn())
    await clock.settle()
    for step in (200, 10, 10, 10):
        clock.advance(step)
        for _ in range(10):
            await clock.settle()
        if waiter.done():
            break
    eot: EndOfTurnPort = waiter.result()
    assert eot.reason == "semantic"
    assert eot.p_complete == pytest.approx(1.0)
    assert eot.speech_start_ns == 0
    assert eot.speech_end_ns == 0
    assert eot.decided_ns >= 200_000_000
    assert len(eot.turn_audio) >= 320


def test_session_doubles_conform_to_the_ports() -> None:
    policy: ToolPolicyPort = _policy_conforms(_LocalPolicy())
    decision: PolicyDecisionPort = _decision_conforms(_LocalDecision(allowed=True))
    tracer: Tracer = _tracer_conforms(NullTracer())
    assert decision.allowed is True
    tracer.begin_turn(1, user_text="hello", engines={"vad": "silero"})
    tracer.mark("turn.start", 1, 0)
    tracer.tool_call(
        1,
        call_id="c1",
        name="get_services",
        args_masked="{}",
        start_ns=0,
        end_ns=1,
        ok=True,
    )
    assert tracer.end_turn(1, interrupted=False, agent_text_played="hi") is None
    tracer.close(session_end_reason="closed")
    assert policy.check("get_services", {}, object()).allowed is True


def test_turn_context_shape_matches_interfaces_md() -> None:
    context: TurnContextPort = _TurnContext("what I said", "what they said")
    assert context.previous_agent_text_played == "what I said"
    assert context.last_user_text == "what they said"


def test_real_tool_policy_conforms_to_the_ports() -> None:
    real = ToolPolicy()
    policy: ToolPolicyPort = _real_policy_conforms(real)
    context: TurnContextPort = _real_context_conforms(TurnContext("", ""))
    decision: PolicyDecisionPort = _real_decision_conforms(
        real.check("get_services", {}, TurnContext("", ""))
    )
    assert decision.allowed is True
    policy.observe("propose_booking", {}, {"proposal_id": "p1", "summary": "s"})
    policy.reset()
    assert context.last_user_text == ""


def test_session_config_defaults_are_the_prd_thresholds() -> None:
    config = SessionConfig()
    assert config.bargein_decide_ms == 600
    assert config.backchannel_max_s == pytest.approx(1.2)
    assert config.filler_threshold_ms == 300
    assert config.cancel_budget_ms == 100
    assert config.pause_budget_ms == 50
    assert config.teardown_budget_ms == 2000
    assert config.playback_lookahead_ms == 200
    assert config.chunk_queue_max == 4
    assert config.voice == "af_heart"
    assert config.session_id


def test_today_resolution_prefers_the_explicit_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLINIC_TODAY", "2020-01-01")
    assert resolve_today_iso("2026-10-20") == "2026-10-20"
    assert resolve_today_iso(None) == "2020-01-01"
