"""DoD step 5: the real engines answer one caller over WebRTC.

Marker ``mlx`` (the pytest plugin holds ``~/.cache/duplex/gpu.lock`` for the
test), and it needs the LiveKit stack (``make infra-up`` first): it skips
without a server unless ``DUPLEX_REQUIRE_LIVEKIT=1``. It is deliberately not
marked ``livekit``, so the CI e2e-fake job's ``-m livekit`` step (which only has
the small ci model profile) never selects it; the real-model jobs
(``-m mlx``) do.

The test starts the same engine set ``duplex serve --engines real`` builds —
Silero, Smart Turn, Parakeet, Qwen3-4B and Kokoro, every lazy model warmed up
first — in process on a private HTTP port, then places one call: the caller
joins the room, sends ``client.hello``, plays ``fixtures/audio/hours.wav`` and
waits at most 15 s for the disclosure event, agent audio above -45 dBFS and a
``transcript.final`` mentioning hours. The measured first-audio latency is
printed, never gated (the machine may be loaded).
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import socket
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import uvicorn

from duplex.agent.prompts import DISCLOSURE_TEXT
from duplex.config_ports import port_base_from_env, resolve_ports
from duplex.core.clock import MonotonicClock
from duplex.core.config import Settings
from duplex.core.events import (
    ClientHelloEvent,
    SessionReadyEvent,
    TranscriptFinalEvent,
    server_event_from_json,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "fixtures" / "audio"
#: The call must produce its evidence within this window after the caller speaks.
TURN_BUDGET_S = 15.0
#: ASR audio floor for the agent's speech (the disclosure is loud Kokoro audio).
LOUD_RMS_DBFS = -45.0
#: ``fixtures/audio/hours.wav``'s speech bounds (``labels.json``), in ms.
HOURS_SPEECH_START_MS = 920
HOURS_SPEECH_END_MS = 2_320
#: LiveKit does not buffer media for a not-yet-subscribed track, so the caller
#: stays silent for a moment after publishing its microphone: the agent has
#: subscribed by the time the fixture's speech starts.
SUBSCRIBE_LEAD_S = 1.0


def livekit_url() -> str:
    configured = os.environ.get("DUPLEX_LIVEKIT_URL")
    if configured:
        return configured
    return f"ws://127.0.0.1:{resolve_ports(port_base_from_env()).livekit_signal}"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    import soundfile

    data, rate = soundfile.read(str(path), dtype="int16", always_2d=False)
    pcm = np.asarray(data, dtype=np.int16)
    if pcm.ndim != 1:
        pcm = pcm[:, 0]
    return np.ascontiguousarray(pcm), int(rate)


def rms_dbfs(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return -math.inf
    rms = float(np.sqrt(np.mean(np.square(pcm.astype(np.float64)))))
    return 20.0 * math.log10(max(rms, 1e-9) / 32768.0)


@pytest.fixture(scope="module")
def require_livekit() -> None:
    signal = f"http://127.0.0.1:{resolve_ports(port_base_from_env()).livekit_signal}/"
    try:
        httpx.get(signal, timeout=2.0)
    except httpx.HTTPError as exc:
        if os.environ.get("DUPLEX_REQUIRE_LIVEKIT") == "1":
            pytest.fail(f"LiveKit is not reachable at {signal} ({exc}); run `make infra-up`")
        pytest.skip(f"LiveKit is not running at {signal}; run `make infra-up`")


class RealAgentServer:
    """``duplex serve --engines real``'s engine set and API, in this process."""

    def __init__(self) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.load_s = 0.0
        self._server: Any = None
        self._task: asyncio.Task[None] | None = None
        self._manager: Any = None
        self._engines: Any = None

    async def start(self) -> None:
        from duplex.agent.factory import load_engines
        from duplex.cli.serve import _warm_up_asr
        from duplex.server.app import create_app
        from duplex.server.session_manager import SessionManager
        from duplex.server.stats import RuntimeStats
        from duplex.telemetry.loop_lag import LoopLagMonitor

        settings = Settings(port_base=port_base_from_env(), clinic_today="2026-10-20")
        clock = MonotonicClock()
        started = time.monotonic()
        engines = await load_engines(settings, "real", env={})
        await _warm_up_asr(engines)
        self.load_s = time.monotonic() - started
        lag = LoopLagMonitor(clock)
        lag.start()
        self._engines = engines
        self._manager = SessionManager(
            engines,
            settings,
            clock=clock,
            runtime=RuntimeStats.from_engines(engines, loop_lag=lag),
        )
        app = create_app(self._manager, settings)
        self._server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self._task = asyncio.create_task(self._server.serve(), name="dev-real-server")
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self._server.started:
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the in-process real-engine server never started")

    async def create_session(self) -> dict[str, str]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(f"{self.url}/api/session", json={})
        assert response.status_code == 200, response.text
        return dict(response.json())

    async def close(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self._manager is not None:
            await self._manager.aclose()


class Caller:
    """One headless caller: publishes a WAV and records the agent's media/events."""

    def __init__(self, url: str, token: str) -> None:
        import livekit.rtc as rtc

        self._rtc = rtc
        self.url = url
        self.token = token
        self.room = rtc.Room()
        self.received: list[np.ndarray] = []
        self.events: list[Any] = []
        self._streams: list[Any] = []
        self._tasks: list[asyncio.Task[None]] = []
        self._source: Any = None
        self.track_seen = asyncio.Event()
        #: When the first agent frame reached the caller (monotonic seconds).
        self.first_frame_at: float | None = None

    async def connect(self) -> None:
        self.room.on("track_subscribed", self._on_track)
        self.room.on("data_received", self._on_data)
        await self.room.connect(self.url, self.token)

    def _on_track(self, track: Any, _publication: Any, _participant: Any) -> None:
        rtc = self._rtc
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        stream = rtc.AudioStream.from_track(
            track=track, sample_rate=24000, num_channels=1, frame_size_ms=20, capacity=400
        )
        self._streams.append(stream)
        self._tasks.append(asyncio.create_task(self._pump(stream)))
        self.track_seen.set()

    async def _pump(self, stream: Any) -> None:
        async for event in stream:
            if self.first_frame_at is None:
                self.first_frame_at = time.monotonic()
            self.received.append(np.frombuffer(bytes(event.frame.data), dtype=np.int16).copy())

    def _on_data(self, packet: Any) -> None:
        try:
            self.events.append(server_event_from_json(packet.data))
        except Exception:
            return

    async def publish_microphone(self) -> None:
        rtc = self._rtc
        source = rtc.AudioSource(16000, 1, queue_size_ms=100)
        track = rtc.LocalAudioTrack.create_audio_track("caller", source)
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE
        await self.room.local_participant.publish_track(track, options)
        self._source = source

    async def publish_hello(self) -> None:
        hello = ClientHelloEvent(session_id="dev-real", seq=1, ua="pytest-dev-real", aec=True)
        await self.room.local_participant.publish_data(
            hello.model_dump_json(), reliable=True, topic="duplex.events"
        )

    async def send_wav(self, pcm: np.ndarray, sample_rate: int) -> None:
        rtc = self._rtc
        assert self._source is not None
        samples = round(sample_rate * 0.02)
        started = time.monotonic()
        for index, offset in enumerate(range(0, len(pcm), samples)):
            chunk = np.ascontiguousarray(pcm[offset : offset + samples])
            if len(chunk) < samples:
                chunk = np.concatenate([chunk, np.zeros(samples - len(chunk), dtype=np.int16)])
            frame = rtc.AudioFrame.create(sample_rate, 1, len(chunk))
            np.frombuffer(frame.data, dtype=np.int16)[:] = chunk
            await self._source.capture_frame(frame)
            delay = started + (index + 1) * 0.02 - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

    async def close(self) -> None:
        for stream in self._streams:
            with contextlib.suppress(Exception):
                await stream.aclose()
        for task in self._tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        with contextlib.suppress(Exception):
            await self.room.disconnect()


def _listening(caller: Caller) -> bool:
    """Whether the agent has finished a spoken turn and is listening again."""
    return any(
        getattr(event, "type", "") == "agent.state" and getattr(event, "state", "") == "listening"
        for event in caller.events
    )


def hours_with_repeat(pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    """The hours fixture with its speech restated once.

    ``fixtures/audio/hours.wav`` is 1.4 s of speech between silence on either
    side; a real turn is 1.7 s of audio ending ~0.3 s after the speech, and
    Parakeet's batch decoder can return an empty transcript for exactly that
    trailing-silence length (the same clip padded with 0.3 s of silence decodes
    correctly). Restating the question keeps the fixture's audio and makes the
    turn long enough for a stable transcript.
    """
    per_ms = sample_rate // 1000
    start = HOURS_SPEECH_START_MS * per_ms
    end = HOURS_SPEECH_END_MS * per_ms
    return np.ascontiguousarray(np.concatenate([pcm[:end], pcm[start:end], pcm[end:]]))


async def wait_for(predicate: Callable[[], bool], *, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return False


@pytest.mark.mlx
async def test_a_real_call_produces_audio_and_a_transcript(require_livekit: None) -> None:
    server = RealAgentServer()
    await server.start()
    print(f"dev-real: engines loaded and warmed in {server.load_s:.1f} s")
    created = time.monotonic()
    offer = await server.create_session()
    caller = Caller(livekit_url(), offer["token"])
    try:
        await caller.connect()
        await caller.publish_microphone()
        assert await wait_for(lambda: caller.track_seen.is_set(), timeout_s=5.0), (
            "the agent's track never reached the caller"
        )
        await caller.publish_hello()

        assert await wait_for(
            lambda: any(isinstance(event, SessionReadyEvent) for event in caller.events),
            timeout_s=TURN_BUDGET_S,
        ), f"no session.ready; events={caller.events!r}"
        ready = next(event for event in caller.events if isinstance(event, SessionReadyEvent))
        assert ready.disclosure_text == DISCLOSURE_TEXT

        # Let the disclosure finish, then speak into a normal (not interrupted)
        # turn: the DoD smoke is one complete exchange.
        assert await wait_for(lambda: _listening(caller), timeout_s=20.0), (
            f"the disclosure never finished; events={caller.events!r}"
        )
        await asyncio.sleep(SUBSCRIBE_LEAD_S)

        pcm, rate = read_wav(FIXTURES / "hours.wav")
        spoken_at = time.monotonic()
        await caller.send_wav(hours_with_repeat(pcm, rate), rate)
        deadline = spoken_at + TURN_BUDGET_S

        finals: list[TranscriptFinalEvent] = []

        def heard_hours() -> bool:
            finals.extend(e for e in caller.events if isinstance(e, TranscriptFinalEvent))
            caller.events = [e for e in caller.events if not isinstance(e, TranscriptFinalEvent)]
            return any("hours" in final.text.lower() for final in finals)

        def remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        assert await wait_for(heard_hours, timeout_s=remaining()), (
            f"no transcript.final mentioning hours; finals={[f.text for f in finals]!r}"
        )
        transcript_s = time.monotonic() - spoken_at
        assert await wait_for(lambda: bool(caller.received), timeout_s=remaining())
        assert caller.received, "the caller received no agent audio"
        assert transcript_s <= TURN_BUDGET_S, f"the turn took {transcript_s:.1f} s"
        audio = np.concatenate(caller.received)
        first_audio_s = (caller.first_frame_at or created) - created
        print(
            f"dev-real: first agent audio {first_audio_s:.2f} s after POST; "
            f"transcript {transcript_s:.2f} s after the utterance's first frame "
            f"(budget {TURN_BUDGET_S:.0f} s); {len(caller.received)} frames at "
            f"{rms_dbfs(audio):.1f} dBFS; transcripts={[final.text for final in finals]}"
        )
        assert rms_dbfs(audio) > LOUD_RMS_DBFS, f"agent audio was {rms_dbfs(audio):.1f} dBFS"
    finally:
        await caller.close()
        await server.close()


# -- the readiness gate (no models needed) -----------------------------------


def test_health_ready_requires_ok_and_every_model_loaded() -> None:
    from duplex.cli.dev import _health_ready

    def response(body: object) -> httpx.Response:
        return httpx.Response(200, json=body)

    assert _health_ready(response({"ok": True, "models": {"a": "loaded", "b": "loaded"}}))
    assert not _health_ready(response({"ok": False, "models": {"a": "loaded"}}))
    assert not _health_ready(response({"ok": True, "models": {"a": "loaded", "b": "missing"}}))
    assert not _health_ready(response({"ok": True, "models": {}}))
    assert not _health_ready(httpx.Response(200, text="not json"))
    assert not _health_ready(httpx.Response(200, json=[]))


class _Supervisor:
    def failed(self) -> list[object]:
        return []


def test_wait_for_health_times_out_without_a_server() -> None:
    from duplex.cli.dev import _wait_for_health

    result = _wait_for_health(_Supervisor(), "http://127.0.0.1:1/api/health", timeout_s=0.3)  # type: ignore[arg-type]
    assert result is None
