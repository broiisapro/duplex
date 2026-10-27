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
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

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


async def create_scripted_session(turns: list[str]) -> dict[str, str]:
    """POST one eval-script session; the server must accept it (fake engines)."""
    payload = {
        "eval": {
            "scenario_id": "livekit_eval_scripts",
            "asr_turns": turns,
            "llm_fixtures_dir": None,
        }
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(f"{agent_url()}/api/session", json=payload)
    assert response.status_code == 200, response.text
    return dict(response.json())


async def server_available() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{agent_url()}/api/health")
    except httpx.HTTPError:
        return False
    return response.status_code == 200


async def wait_for(predicate: Callable[[], bool], *, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return False


async def test_an_eval_script_drives_a_real_webrtc_call() -> None:
    if not await server_available():
        if os.environ.get("DUPLEX_REQUIRE_LIVEKIT") == "1":
            pytest.fail(
                f"no fake-engine agent server at {agent_url()}; the e2e-fake job starts one"
            )
        pytest.skip(f"no agent server at {agent_url()} (run `duplex serve --engines fake`)")

    offer = await create_scripted_session([SCRIPTED_TURN])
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
    finally:
        await caller.close()
