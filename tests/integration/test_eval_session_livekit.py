"""A scripted eval session over real WebRTC (interfaces §1, decision K43).

Run on a machine with ``make infra-up`` and a fake-engine agent server
(``duplex serve --engines fake``). The test posts an eval script, joins the
room as a second Python participant, plays ``fixtures/audio/hours.wav`` as its
microphone, and checks that the call produced agent audio and a
``transcript.final`` carrying the scripted text — the exact path the eval
runner uses, with WebRTC and the real VAD/end-of-turn models in the loop.

Skipped unless the agent API answers, unless ``DUPLEX_REQUIRE_LIVEKIT=1`` (the
e2e-fake job), where a missing server is a failure.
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

from duplex.config_ports import port_base_from_env, resolve_ports
from duplex.core.config import Settings
from duplex.core.events import TranscriptFinalEvent, server_event_from_json

pytestmark = pytest.mark.livekit

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "audio"
SCRIPTED_TURN = "What are your hours on Saturday?"
#: The disclosure the fake TTS renders as a tone; any speech-level audio passes.
LOUD_RMS_DBFS = -45.0


def agent_url() -> str:
    configured = os.environ.get("DUPLEX_AGENT_URL")
    if configured:
        return configured.rstrip("/")
    return f"http://127.0.0.1:{Settings.from_env().ports.agent}"


def livekit_url() -> str:
    configured = os.environ.get("DUPLEX_LIVEKIT_URL")
    if configured:
        return configured
    return f"ws://127.0.0.1:{resolve_ports(port_base_from_env()).livekit_signal}"


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read one 16-bit mono WAV into ``(int16 pcm, sample_rate)``."""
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


class ScriptedCaller:
    """One headless caller: publishes a WAV and records the agent's media/events."""

    def __init__(self, livekit_url: str, token: str) -> None:
        import livekit.rtc as rtc

        self._rtc = rtc
        self.url = livekit_url
        self.token = token
        self.room = rtc.Room()
        self.received: list[np.ndarray] = []
        self.events: list[object] = []
        self._streams: list[Any] = []
        self._tasks: list[asyncio.Task[None]] = []
        self._source: Any | None = None
        self.track_seen = asyncio.Event()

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
            pcm = np.frombuffer(bytes(event.frame.data), dtype=np.int16).copy()
            self.received.append(pcm)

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
        from duplex.core.events import ClientHelloEvent

        hello = ClientHelloEvent(session_id="eval-livekit", seq=1, ua="pytest-eval", aec=True)
        await self.room.local_participant.publish_data(
            hello.model_dump_json(), reliable=True, topic="duplex.events"
        )

    async def send_wav(self, pcm: np.ndarray, sample_rate: int) -> None:
        """Publish ``pcm`` as the caller's microphone, paced at 20 ms per frame."""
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


def free_port() -> int:
    """One free loopback TCP port (the test server's own, not the port scheme's)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class FakeAgentServer:
    """The real agent server (fake engines) in this process, on a private port."""

    def __init__(self) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._server: Any = None
        self._task: asyncio.Task[None] | None = None
        self._manager: Any = None

    async def start(self) -> None:
        from duplex.agent.factory import load_engines
        from duplex.core.clock import MonotonicClock
        from duplex.server.app import create_app
        from duplex.server.session_manager import SessionManager

        settings = Settings.from_env()
        engines = await load_engines(settings, "fake", env={})
        self._manager = SessionManager(engines, settings, clock=MonotonicClock())
        app = create_app(self._manager, settings)
        self._server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self._task = asyncio.create_task(self._server.serve(), name="test-agent-server")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if self._server.started:
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the in-process agent server never started")

    async def create_scripted_session(self, turns: list[str]) -> dict[str, str]:
        payload = {
            "eval": {
                "scenario_id": "livekit_eval_scripts",
                "asr_turns": turns,
                "llm_fixtures_dir": None,
            }
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(f"{self.url}/api/session", json=payload)
        assert response.status_code == 200, response.text
        return dict(response.json())

    async def session_stats(self, session_id: str) -> httpx.Response:
        """GET the session's runtime stats from this in-process server."""
        async with httpx.AsyncClient(timeout=5.0) as client:
            return await client.get(f"{self.url}/api/sessions/{session_id}/stats")

    async def close(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self._manager is not None:
            await self._manager.aclose()


async def wait_for(predicate: Callable[[], bool], *, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return False


async def poll_stats(server: FakeAgentServer, session_id: str) -> dict[str, Any]:
    """Poll the session's stats until it is marked ended (the teardown is async)."""
    deadline = time.monotonic() + 10.0
    body: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = await server.session_stats(session_id)
        assert response.status_code == 200, response.text
        body = dict(response.json())
        if body.get("ended") is True:
            return body
        await asyncio.sleep(0.1)
    raise AssertionError(f"the session never ended; last stats: {body}")


@pytest.fixture
def require_livekit() -> None:
    """Skip when the local LiveKit server is down; fail when CI asks for it."""
    try:
        httpx.get(
            f"http://127.0.0.1:{resolve_ports(port_base_from_env()).livekit_signal}/", timeout=2.0
        )
    except httpx.HTTPError as exc:
        if os.environ.get("DUPLEX_REQUIRE_LIVEKIT") == "1":
            pytest.fail(f"LiveKit is not reachable at {livekit_url()} ({exc}); run `make infra-up`")
        pytest.skip(f"LiveKit is not running at {livekit_url()}; run `make infra-up`")


async def test_an_eval_script_drives_a_real_webrtc_call(require_livekit: None) -> None:
    server = FakeAgentServer()
    await server.start()
    offer = await server.create_scripted_session([SCRIPTED_TURN])
    caller = ScriptedCaller(livekit_url(), offer["token"])
    try:
        await caller.connect()
        await caller.publish_microphone()
        assert await wait_for(lambda: caller.track_seen.is_set(), timeout_s=5.0), (
            "the agent's track never reached the caller"
        )
        await caller.publish_hello()
        pcm, rate = read_wav(FIXTURES / "hours.wav")
        await caller.send_wav(pcm, rate)

        finals: list[TranscriptFinalEvent] = []

        def saw_script() -> bool:
            finals.extend(e for e in caller.events if isinstance(e, TranscriptFinalEvent))
            caller.events = [e for e in caller.events if not isinstance(e, TranscriptFinalEvent)]
            return any(SCRIPTED_TURN in final.text for final in finals)

        assert await wait_for(saw_script, timeout_s=15.0), (
            f"no transcript.final with the scripted text; events={caller.events!r}"
        )

        # The fake TTS renders the disclosure as a 440 Hz tone; it must reach the caller.
        await wait_for(lambda: bool(caller.received), timeout_s=5.0)
        assert caller.received, "the caller received no agent audio"
        audio = np.concatenate(caller.received)
        print(
            f"livekit eval: {len(caller.received)} agent frames, "
            f"{rms_dbfs(audio):.1f} dBFS, transcripts={[f.text for f in finals]}"
        )
        assert rms_dbfs(audio) > LOUD_RMS_DBFS, f"agent audio was {rms_dbfs(audio):.1f} dBFS"

        # The session's runtime stats are readable while the call runs and, after
        # the caller hangs up, for ten minutes (interfaces §2, decision K44).
        live = await server.session_stats(offer["session_id"])
        assert live.status_code == 200
        body = live.json()
        assert body["ended"] is False
        assert body["outbound_frames"] > 0, "the agent handed over no frames"
        assert body["late_frame_rate"] >= 0.0
        assert set(body["host_queue_wait_p95_ms"]) == {"asr", "llm", "tts"}
        assert body["rss_mb"] > 0.0
        print(
            f"livekit stats: {body['outbound_frames']} frames, "
            f"{body['late_frames']} late ({body['late_frame_rate']:.3f}), "
            f"{body['cleared_frames']} cleared, rss {body['rss_mb']:.0f} MB"
        )

        await caller.close()
        final = await poll_stats(server, offer["session_id"])
        assert final["ended"] is True
        assert final["outbound_frames"] >= body["outbound_frames"]
    finally:
        await caller.close()
        await server.close()
