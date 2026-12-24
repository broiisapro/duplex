"""LiveKit end-to-end: the agent transport against a real server and caller.

Marker ``livekit``. The tests need ``make infra-up`` (LiveKit on this
worktree's port base) and are skipped when the server is not reachable, unless
``DUPLEX_REQUIRE_LIVEKIT=1`` is set (CI's e2e-fake job sets it, so a missing
server fails there instead of silently skipping).

The caller is a second Python SDK participant, exactly like the eval harness's
headless caller: it publishes a 1 kHz tone as its microphone and subscribes to
the agent's 24 kHz track. Everything is measured, not listened to: frame
counts, sample rates, FFT peaks and RMS.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import math
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable

import httpx
import livekit.rtc as rtc
import numpy as np
import pytest
from livekit import api

from duplex.config_ports import port_base_from_env, resolve_ports
from duplex.core.clock import MonotonicClock
from duplex.core.events import ClientHelloEvent, SessionReadyEvent, server_event_from_json
from duplex.core.types import AudioFrame
from duplex.telemetry.runtime_stats import open_file_count
from duplex.transport.livekit_rt import EVENTS_TOPIC, LiveKitTransport

pytestmark = pytest.mark.livekit

TONE_HZ = 1000.0
TONE_AMPLITUDE = 0.5
LOUD_PEAK = 500
#: The dev keys in ``infra/livekit.yaml`` (local server only).
DEV_KEY = os.environ.get("LIVEKIT_API_KEY", "devkey")
DEV_SECRET = os.environ.get("LIVEKIT_API_SECRET", "secret")


def livekit_url() -> str:
    """The room WebSocket URL for this worktree's port base."""
    return f"ws://127.0.0.1:{resolve_ports(port_base_from_env()).livekit_signal}"


def signal_url() -> str:
    """The HTTP URL used to probe whether the local LiveKit server is up."""
    return f"http://127.0.0.1:{resolve_ports(port_base_from_env()).livekit_signal}/"


@pytest.fixture(scope="module")
def require_livekit() -> None:
    """Skip when the local server is down; fail in CI when the job asks for it."""
    try:
        httpx.get(signal_url(), timeout=2.0)
    except httpx.HTTPError as exc:
        if os.environ.get("DUPLEX_REQUIRE_LIVEKIT") == "1":
            pytest.fail(
                f"LiveKit is not reachable at {signal_url()} ({exc}); the e2e-fake job must run "
                "`make infra-up` first"
            )
        pytest.skip(f"LiveKit is not running at {signal_url()}; run `make infra-up`")


def mint_token(identity: str, room: str) -> str:
    """A room-join token with publish, subscribe and data grants (dev keys)."""
    grants = api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True)
    return (
        api.AccessToken(DEV_KEY, DEV_SECRET)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(grants)
        .to_jwt()
    )


def tone_pcm(seconds: float, sample_rate: int) -> np.ndarray:
    """A contiguous int16 mono 1 kHz sine."""
    samples = round(seconds * sample_rate)
    indices = np.arange(samples, dtype=np.float64)
    wave = TONE_AMPLITUDE * np.sin(2.0 * np.pi * TONE_HZ * indices / sample_rate)
    return np.ascontiguousarray((wave * 32767.0).astype(np.int16))


def sdk_frame(pcm: np.ndarray, sample_rate: int) -> rtc.AudioFrame:
    frame = rtc.AudioFrame.create(sample_rate, 1, len(pcm))
    np.frombuffer(frame.data, dtype=np.int16)[:] = pcm
    return frame


def pcm_of(frame: rtc.AudioFrame) -> np.ndarray:
    return np.frombuffer(frame.data, dtype=np.int16, count=frame.samples_per_channel).copy()


def dominant_hz(pcm: np.ndarray, sample_rate: int) -> float:
    if len(pcm) < 1024:
        return float("nan")
    windowed = pcm.astype(np.float64) * np.hanning(len(pcm))
    spectrum = np.abs(np.fft.rfft(windowed))
    return float(np.argmax(spectrum) * sample_rate / len(pcm))


def rms_dbfs(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return -math.inf
    rms = float(np.sqrt(np.mean(np.square(pcm.astype(np.float64)))))
    return 20.0 * math.log10(max(rms, 1e-9) / 32768.0)


def max_abs(pcm: np.ndarray) -> int:
    return int(np.max(np.abs(pcm.astype(np.int32)))) if pcm.size else 0


class Caller:
    """A headless caller: publishes a tone and records the agent's audio/events."""

    def __init__(self, room_name: str) -> None:
        self.room = rtc.Room()
        self.identity = f"caller-{uuid.uuid4().hex[:8]}"
        self.room_name = room_name
        self.received: list[tuple[float, np.ndarray]] = []
        self.tracks: list[str] = []
        self.events: list[rtc.DataPacket] = []
        self._streams: list[rtc.AudioStream] = []
        self._tasks: list[asyncio.Task[None]] = []
        self._source: rtc.AudioSource | None = None

    async def connect(self) -> None:
        self.room.on("track_subscribed", self._on_track)
        self.room.on("data_received", self.events.append)
        await self.room.connect(livekit_url(), mint_token(self.identity, self.room_name))

    def _on_track(
        self,
        track: rtc.Track,
        _publication: rtc.RemoteTrackPublication,
        _participant: rtc.RemoteParticipant,
    ) -> None:
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        self.tracks.append(getattr(track, "sid", "?"))
        stream = rtc.AudioStream.from_track(
            track=track, sample_rate=24000, num_channels=1, frame_size_ms=20, capacity=200
        )
        self._streams.append(stream)
        self._tasks.append(asyncio.create_task(self._pump(stream)))

    async def _pump(self, stream: rtc.AudioStream) -> None:
        async for event in stream:
            self.received.append((time.monotonic(), pcm_of(event.frame)))

    async def publish_tone(self) -> None:
        """Publish a 48 kHz 20 ms tone as the caller's microphone."""
        self._source = rtc.AudioSource(48000, 1, queue_size_ms=100)
        track = rtc.LocalAudioTrack.create_audio_track("caller-mic", self._source)
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE
        await self.room.local_participant.publish_track(track, options)

    async def send(self, pcm: np.ndarray, sample_rate: int) -> None:
        """Push ``pcm`` through the published source in paced 20 ms frames."""
        assert self._source is not None
        frame_samples = round(sample_rate * 0.02)
        frames = math.ceil(len(pcm) / frame_samples)
        session = asyncio.get_running_loop().time()
        for index in range(frames):
            chunk = pcm[index * frame_samples : (index + 1) * frame_samples]
            await self._source.capture_frame(sdk_frame(chunk, sample_rate))
            target = session + (index + 1) * 0.02
            delay = target - asyncio.get_running_loop().time()
            if delay > 0:
                await asyncio.sleep(min(delay, 0.02))

    async def publish_hello(self) -> ClientHelloEvent:
        hello = ClientHelloEvent(session_id="livekit-test", seq=1, ua="pytest-livekit", aec=True)
        await self.room.local_participant.publish_data(
            hello.model_dump_json(), reliable=True, topic=EVENTS_TOPIC
        )
        return hello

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


async def collect[T](iterator: AsyncIterator[T], sink: list[T], seconds: float) -> None:
    """Collect items for up to ``seconds`` (an async iterator cannot be closed directly)."""
    try:
        async with asyncio.timeout(seconds):
            async for item in iterator:
                sink.append(item)  # noqa: PERF401 - one item per await; extends do not fit
    except TimeoutError:
        return


async def wait_until(predicate: Callable[[], bool], *, limit_s: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + limit_s
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition never became true")
        await asyncio.sleep(0.02)


def unique_room(prefix: str) -> str:
    return f"duplex-test-{prefix}-{uuid.uuid4().hex[:8]}"


async def test_agent_joins_within_two_seconds_and_round_trips_audio(
    require_livekit: None,
) -> None:
    room_name = unique_room("join")
    transport = LiveKitTransport(
        livekit_url(),
        mint_token(f"agent-{room_name}", room_name),
        identity=f"agent-{room_name}",
        clock=MonotonicClock(),
    )
    started = time.monotonic()
    await transport.start()
    join_ms = (time.monotonic() - started) * 1000
    print(f"livekit: agent joined in {join_ms:.0f} ms")
    assert join_ms <= 2000, f"the agent took {join_ms:.0f} ms to join"

    caller = Caller(room_name)
    try:
        await caller.connect()
        await caller.publish_tone()
        # Do not speak before the agent subscribes: media published earlier is
        # not buffered for a late subscriber.
        deadline = time.monotonic() + 5.0
        while not transport.caller_audio_connected:
            if time.monotonic() > deadline:
                pytest.fail("the agent never subscribed to the caller's microphone")
            await asyncio.sleep(0.02)

        inbound: list[AudioFrame] = []
        inbound_task = asyncio.create_task(collect(transport.incoming_audio(), inbound, 1.5))
        send_task = asyncio.create_task(caller.send(tone_pcm(1.0, 48000), 48000))
        await asyncio.gather(inbound_task, send_task)

        assert len(inbound) >= 30, f"only {len(inbound)} inbound frames"
        assert all(frame.sample_rate == 16000 for frame in inbound)
        assert all(len(frame.pcm) == 320 for frame in inbound)
        joined = np.concatenate([frame.pcm for frame in inbound])
        loud_inbound = [frame for frame in inbound if max_abs(frame.pcm) > LOUD_PEAK]
        assert 20 <= len(loud_inbound) <= 70, f"{len(loud_inbound)} loud inbound frames for 1 s"
        print(
            f"livekit: inbound {len(inbound)} frames, "
            f"{dominant_hz(joined, 16000):.1f} Hz peak, {rms_dbfs(joined):.1f} dBFS"
        )
        assert dominant_hz(joined, 16000) == pytest.approx(TONE_HZ, abs=30.0), (
            f"inbound tone peaked at {dominant_hz(joined, 16000):.1f} Hz"
        )

        # The agent speaks: two seconds of the same tone on its 24 kHz track.
        play_task = asyncio.create_task(_play_tone(transport, 1.5, turn_id=1))
        await play_task
        await asyncio.sleep(0.2)

        assert caller.received, "the caller heard no agent audio"
        loud_agent = [pcm for _t, pcm in caller.received if max_abs(pcm) > LOUD_PEAK]
        print(
            f"livekit: caller subscribed to {len(caller.tracks)} audio track(s); "
            f"{len(loud_agent)} loud frames of {len(caller.received)}"
        )
        assert 30 <= len(loud_agent) <= 110, f"{len(loud_agent)} loud agent frames for a 1.5 s tone"
        assert all(frame.shape == (480,) for _t, frame in caller.received)
        agent_pcm = np.concatenate([pcm for _t, pcm in caller.received])
        print(
            f"livekit: caller received {len(caller.received)} agent frames, "
            f"{dominant_hz(agent_pcm, 24000):.1f} Hz peak, {rms_dbfs(agent_pcm):.1f} dBFS"
        )
        assert rms_dbfs(agent_pcm) > -30.0, f"agent audio RMS {rms_dbfs(agent_pcm):.1f} dBFS"
        assert dominant_hz(agent_pcm, 24000) == pytest.approx(TONE_HZ, abs=30.0), (
            f"agent tone peaked at {dominant_hz(agent_pcm, 24000):.1f} Hz"
        )

        # Data channel: agent -> caller.
        ready = SessionReadyEvent(
            session_id="livekit-test",
            seq=0,
            disclosure_text="I'm an AI assistant.",
            recording=False,
        )
        await transport.send_event(ready)
        await wait_until(lambda: bool(caller.events))
        packet = next(packet for packet in caller.events if packet.topic == EVENTS_TOPIC)
        assert server_event_from_json(packet.data) == ready

        # Data channel: caller -> agent.
        hello = await caller.publish_hello()
        client_events: list[object] = []
        events_task = asyncio.create_task(collect(transport.client_events(), client_events, 3.0))
        await events_task
        assert hello in client_events
        parsed = [event for event in client_events if isinstance(event, ClientHelloEvent)]
        assert parsed
        assert parsed[0] == hello
    finally:
        await transport.close()
        await caller.close()
    assert transport.closed
    assert transport._reader_task is None


async def _play_tone(transport: LiveKitTransport, seconds: float, *, turn_id: int) -> None:
    """Play ``seconds`` of the 1 kHz tone through the transport, 20 ms at a time."""
    pcm = tone_pcm(seconds, 24000)
    frame_samples = 480
    for offset in range(0, len(pcm), frame_samples):
        chunk = pcm[offset : offset + frame_samples]
        if len(chunk) < frame_samples:
            chunk = np.concatenate([chunk, np.zeros(frame_samples - len(chunk), dtype=np.int16)])
        frame = AudioFrame(
            pcm=np.ascontiguousarray(chunk),
            sample_rate=24000,
            t_mono_ns=0,
            turn_id=turn_id,
        )
        await transport.play(frame)


async def test_clear_playback_stops_the_callers_audio_within_300ms(
    require_livekit: None,
) -> None:
    room_name = unique_room("clear")
    transport = LiveKitTransport(
        livekit_url(),
        mint_token(f"agent-{room_name}", room_name),
        identity=f"agent-{room_name}",
        clock=MonotonicClock(),
    )
    await transport.start()
    caller = Caller(room_name)
    try:
        await caller.connect()
        await asyncio.sleep(0.3)  # the caller subscribes to the agent's track
        player = asyncio.create_task(_play_tone(transport, 2.0, turn_id=3))
        await asyncio.sleep(0.5)
        assert caller.received, "the caller heard no audio before clear_playback"

        cleared_at = time.monotonic()
        transport.clear_playback()
        player.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await player
        await asyncio.sleep(0.8)

        loud_after = [
            when for when, pcm in caller.received if when > cleared_at and max_abs(pcm) > LOUD_PEAK
        ]
        if loud_after:
            stop_ms = (min(loud_after) - cleared_at) * 1000
            print(f"livekit: agent audio kept playing {stop_ms:.0f} ms after clear_playback")
            assert stop_ms <= 300, f"agent audio kept playing {stop_ms:.0f} ms after clear"
        else:
            print("livekit: no loud agent audio arrived after clear_playback")
        stats = transport.playback_stats()
        assert stats.dropped_samples >= 0
        assert stats.queued_samples == 0
    finally:
        await transport.close()
        await caller.close()


def loud_ms(pcm: np.ndarray, sample_rate: int = 24000) -> float:
    """How long the tone is audible in ``pcm``, measured in 5 ms steps."""
    step = sample_rate // 200
    blocks = pcm[: len(pcm) // step * step].reshape(-1, step).astype(np.int32)
    return float(np.count_nonzero(np.abs(blocks).max(axis=1) > LOUD_PEAK) * 5.0)


async def test_played_ms_matches_the_audio_the_caller_received(require_livekit: None) -> None:
    """One full turn and one interrupted turn, against the caller's own recording."""
    room_name = unique_room("played")
    transport = LiveKitTransport(
        livekit_url(),
        mint_token(f"agent-{room_name}", room_name),
        identity=f"agent-{room_name}",
        clock=MonotonicClock(),
    )
    await transport.start()
    caller = Caller(room_name)
    try:
        await caller.connect()
        await wait_until(lambda: bool(caller.received), limit_s=5.0)
        await _play_tone(transport, 3.0, turn_id=1)
        await asyncio.sleep(0.6)  # let the first turn play out

        player = asyncio.create_task(_play_tone(transport, 4.0, turn_id=2))
        await asyncio.sleep(2.0)
        transport.clear_playback()
        player.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await player
        await asyncio.sleep(0.6)

        turns = transport.turn_frames()
        played_ms = sum(turn.played_ms for turn in turns)
        received_ms = loud_ms(np.concatenate([pcm for _t, pcm in caller.received]))
        print(f"livekit: {turns}, played {played_ms:.0f} ms, received {received_ms:.0f} ms")
        assert [turn.turn_id for turn in turns] == [1, 2]
        assert turns[0].played_ms == 3000.0
        assert played_ms == pytest.approx(received_ms, rel=0.02)
    finally:
        await transport.close()
        await caller.close()


async def test_caller_disconnect_ends_incoming_audio(require_livekit: None) -> None:
    """When the caller leaves, ``incoming_audio`` ends promptly (no track event)."""
    room_name = unique_room("leave")
    transport = LiveKitTransport(
        livekit_url(),
        mint_token(f"agent-{room_name}", room_name),
        identity=f"agent-{room_name}",
        clock=MonotonicClock(),
    )
    await transport.start()
    caller = Caller(room_name)
    frames: list[AudioFrame] = []
    try:
        await caller.connect()
        await caller.publish_tone()
        deadline = time.monotonic() + 5.0
        while not transport.caller_audio_connected:
            if time.monotonic() > deadline:
                pytest.fail("the agent never subscribed to the caller's microphone")
            await asyncio.sleep(0.02)
        send_task = asyncio.create_task(caller.send(tone_pcm(0.6, 48000), 48000))
        await send_task
        await asyncio.sleep(0.2)

        started = time.monotonic()
        collect_task = asyncio.create_task(collect(transport.incoming_audio(), frames, 5.0))
        await asyncio.sleep(0.2)
        await caller.close()
        await collect_task
        elapsed = time.monotonic() - started
        assert frames, "no caller audio was delivered before the disconnect"
        assert elapsed < 4.5, f"incoming_audio lingered {elapsed:.1f} s after the caller left"
        print(f"livekit: incoming_audio ended {elapsed:.2f} s after the caller left")
    finally:
        await transport.close()
        await caller.close()


async def test_a_closed_transport_keeps_no_files_open(require_livekit: None) -> None:
    """A finished session lives on until the garbage collector runs; its files must not."""
    closed: list[LiveKitTransport] = []

    async def calls(count: int) -> None:
        for _ in range(count):
            room_name = unique_room("files")
            transport = LiveKitTransport(
                livekit_url(),
                mint_token(f"agent-{room_name}", room_name),
                identity=f"agent-{room_name}",
                clock=MonotonicClock(),
            )
            await transport.start()
            # Closed while it still connects, the library takes seconds longer.
            await asyncio.sleep(0.5)
            await transport.close()
            closed.append(transport)

    gc.disable()
    try:
        await calls(3)  # the native library keeps some files for itself
        await asyncio.sleep(1.0)
        before = open_file_count()
        await calls(6)
        # It closes a call's files in the background, a moment after the call.
        await wait_until(lambda: open_file_count() <= before, limit_s=5.0)
    finally:
        gc.enable()
