"""The LiveKit caller and the real-time caller pacing guarantee.

The pacing test is the PRD's named regression test: injected frames must follow
one fixed 20 ms grid with p95 jitter at most 5 ms over 10 s. It is a real-time
measurement (a starved machine would fail it), so it is marked ``realtime`` and
``slow`` and skipped when ``CI`` is set; the orchestrator runs it on an idle
machine (decision K32).

The HTTP tests use ``httpx.MockTransport``: no server, no sockets.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from duplex.core.clock import Clock, MonotonicClock
from duplex.core.events import ClientEvent, ServerEvent, SessionReadyEvent
from duplex.core.types import AudioFrame
from duplex.schemas.scenario import Scenario
from duplex_eval.caller import (
    CallerError,
    build_call_record,
    fetch_clinic_state,
    request_session,
)
from duplex_eval.driver import DriverOutcome, ScenarioDriver
from duplex_eval.synth import PAD_MS, SAMPLE_RATE, CallerClip

FRAME_NS = 20_000_000
PAD_SAMPLES = SAMPLE_RATE * PAD_MS // 1000


def _agent_payload() -> dict[str, Any]:
    return {
        "session_id": "ses-1",
        "room": "duplex-ses-1",
        "token": "token-1",
        "livekit_url": "ws://127.0.0.1:7880",
    }


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_request_session_returns_the_offer() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_agent_payload())

    client = _client(handler)
    try:
        offer = await request_session("http://127.0.0.1:8080", client=client)
    finally:
        await client.aclose()
    assert offer.session_id == "ses-1"
    assert offer.room == "duplex-ses-1"
    assert offer.token == "token-1"
    assert offer.livekit_url == "ws://127.0.0.1:7880"
    assert len(seen) == 1
    assert seen[0].url.path == "/api/session"
    assert seen[0].content == b"{}"


async def test_request_session_reports_capacity_and_failures() -> None:
    client = _client(lambda request: httpx.Response(429))
    with pytest.raises(CallerError, match="capacity"):
        await request_session("http://agent", client=client)
    await client.aclose()

    client = _client(lambda request: httpx.Response(500, text="boom"))
    with pytest.raises(CallerError, match="500"):
        await request_session("http://agent", client=client)
    await client.aclose()

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    client = _client(unreachable)
    with pytest.raises(CallerError, match="not reachable"):
        await request_session("http://agent", client=client)
    await client.aclose()


async def test_fetch_clinic_state_reports_http_and_transport_errors() -> None:
    client = _client(lambda request: httpx.Response(200, json={"bookings": []}))
    state, error = await fetch_clinic_state("http://clinic", client=client)
    assert state == {"bookings": []}
    assert error is None
    await client.aclose()

    client = _client(lambda request: httpx.Response(404, text="off"))
    state, error = await fetch_clinic_state("http://clinic", client=client)
    assert state == {}
    assert error is not None
    assert "404" in error
    await client.aclose()


async def test_build_call_record_copies_the_outcome(tmp_path: Path) -> None:
    scenario = Scenario.model_validate(
        {
            "id": "record_test",
            "family": "booking",
            "caller_voice": "am_adam",
            "turns": [{"say": "Hello."}],
        }
    )
    outcome = DriverOutcome(
        ended_reason="turns_exhausted",
        errors=["none"],
        session_id="ses-1",
    )
    record = await build_call_record(
        scenario,
        outcome,
        session_id="ses-1",
        clinic_base_url=None,
        agent_audio_path=tmp_path / "agent.wav",
    )
    assert record.scenario_id == "record_test"
    assert record.session_id == "ses-1"
    assert record.ended_reason == "turns_exhausted"
    assert record.errors == ["none"]
    assert record.clinic_state == {}
    assert record.agent_audio_path is None  # no audio received


@dataclass(frozen=True, slots=True)
class _Send:
    at_ns: int
    scheduled_ns: int


class PacingChannel:
    """Records the real send time of every caller frame; no agent side."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.sent: list[_Send] = []
        self._stop = asyncio.Event()

    async def send_event(self, event: ClientEvent) -> None:
        del event

    async def send_audio(self, frame: AudioFrame) -> None:
        self.sent.append(_Send(at_ns=time.monotonic_ns(), scheduled_ns=frame.t_mono_ns))

    def received_audio(self) -> AsyncIterator[AudioFrame]:
        return self._blocked()

    async def _blocked(self) -> AsyncIterator[AudioFrame]:
        await self._stop.wait()
        yield AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)

    def events(self) -> AsyncIterator[ServerEvent]:
        return self._events()

    async def _events(self) -> AsyncIterator[ServerEvent]:
        yield SessionReadyEvent(
            session_id="pacing", seq=1, disclosure_text="Hello.", recording=False
        )
        await self._stop.wait()

    async def close(self) -> None:
        self._stop.set()


class LongSynth:
    """A caller synthesizer that returns a fixed 10 s clip regardless of text."""

    def __init__(self, seconds: float = 10.0) -> None:
        self._seconds = seconds
        self.calls = 0

    @property
    def model_revision(self) -> str:
        return "long-synth"

    @property
    def seed(self) -> int:
        return 0

    def key_for(self, text: str, voice: str) -> str:
        return f"{voice}:{text}"

    async def synthesize(self, text: str, voice: str) -> CallerClip:
        self.calls += 1
        n = round(self._seconds * SAMPLE_RATE)
        pcm = np.zeros(n + 2 * PAD_SAMPLES, dtype=np.int16)
        pcm[PAD_SAMPLES : PAD_SAMPLES + n] = np.round(
            6000 * np.sin(2 * np.pi * 220 * np.arange(n) / SAMPLE_RATE)
        ).astype(np.int16)
        return CallerClip(
            text=text,
            voice=voice,
            pcm=pcm,
            speech_start_sample=PAD_SAMPLES,
            speech_end_sample=PAD_SAMPLES + n,
            cache_key=self.key_for(text, voice),
        )


@pytest.mark.realtime
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("CI") is not None,
    reason="real-time pacing is measured on an idle machine, never in CI",
)
async def test_injected_frame_pacing_jitter_p95_at_most_5ms() -> None:
    clock = MonotonicClock()
    channel = PacingChannel(clock)
    scenario = Scenario.model_validate(
        {
            "id": "pacing",
            "family": "faq",
            "caller_voice": "am_adam",
            "turns": [{"say": "Tell me about your hours."}],
        }
    )
    driver = ScenarioDriver(
        scenario,
        LongSynth(10.0),
        clock,
        timeout_s=30.0,
        tail_silence_ms=500.0,
    )
    outcome = await asyncio.wait_for(driver.run(channel), timeout=40.0)
    await channel.close()

    assert outcome.utterances, outcome.errors
    jitter_ms = [
        (send.at_ns - send.scheduled_ns) / 1_000_000
        for send in channel.sent
        if send.scheduled_ns > 0
    ]
    assert len(jitter_ms) >= 450, "the 10 s utterance should send ~500 frames"
    ordered = sorted(jitter_ms)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    assert p95 <= 5.0, f"p95 pacing jitter {p95:.2f} ms over {len(ordered)} frames"


_CONNECT_SCRIPT = """
import asyncio, sys
from livekit import rtc
from duplex.core.clock import MonotonicClock
from duplex_eval.caller import LiveKitChannel, SessionOffer

class FirstUse(Exception):
    pass

def room():
    raise FirstUse("duplex.transport.livekit_rt" in sys.modules)

rtc.Room = room
offer = SessionOffer(session_id="s", room="r", token="t", livekit_url="ws://127.0.0.1:1")
try:
    asyncio.run(LiveKitChannel(offer, clock=MonotonicClock()).connect())
except FirstUse as first_use:
    sys.exit(0 if first_use.args[0] else "the SDK was used before the transport was loaded")
"""


def test_caller_loads_the_transport_before_it_uses_the_sdk() -> None:
    """The transport's exit hook only helps when it is registered before the SDK's."""
    result = subprocess.run(
        [sys.executable, "-c", _CONNECT_SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
