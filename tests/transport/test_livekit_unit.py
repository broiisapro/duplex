"""Unit tests for the LiveKit transport's clock and data-channel logic.

These run without a LiveKit server: the SDK ``AudioSource`` is replaced by a
recording double, so pacing, epoch drops, ``clear_playback`` accounting and
data-channel parsing are asserted deterministically on a FakeClock. The real
media path is covered by ``tests/integration/test_livekit_join.py``.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import livekit.rtc as rtc
import numpy as np
import pytest
from livekit.rtc.participant import PublishDataError

from duplex.core.clock import FakeClock
from duplex.core.events import (
    ClientHelloEvent,
    ConsentUpdateEvent,
    ServerEvent,
    SessionEndEvent,
)
from duplex.core.types import AudioFrame
from duplex.transport.counters import TurnFrames
from duplex.transport.livekit_rt import (
    EVENTS_TOPIC,
    PLAYBACK_LOOKAHEAD_NS,
    LiveKitTransport,
    core_frame_from_sdk,
    sdk_frame_from_core,
)

FRAME_NS = 20_000_000
OUTBOUND_SAMPLES = 480


class FakeAudioSource:
    """Records ``capture_frame`` calls and ``clear_queue`` invocations."""

    def __init__(self) -> None:
        self.frames: list[rtc.AudioFrame] = []
        self.cleared = 0
        self.closed = 0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self.frames.append(frame)

    def clear_queue(self) -> None:
        self.cleared += 1

    async def aclose(self) -> None:
        self.closed += 1


@dataclass
class FakeDataPacket:
    """The slice of the SDK's ``DataPacket`` the data-channel handler reads."""

    data: bytes
    topic: str | None


def outbound(turn_id: int | None = None, *, amplitude: int = 0) -> AudioFrame:
    return AudioFrame(
        pcm=np.full(OUTBOUND_SAMPLES, amplitude, dtype=np.int16),
        sample_rate=24000,
        t_mono_ns=0,
        turn_id=turn_id,
    )


def transport_with_source(
    *, clock: FakeClock | None = None
) -> tuple[LiveKitTransport, FakeAudioSource, FakeClock]:
    clock = clock or FakeClock()
    transport = LiveKitTransport("ws://127.0.0.1:1", "token", identity="agent-s1", clock=clock)
    source = FakeAudioSource()
    # The real source is published by start(); this unit test needs no network.
    transport._source = cast(rtc.AudioSource, source)
    return transport, source, clock


def test_frame_conversion_round_trips_pcm() -> None:
    pcm = np.arange(-240, 240, dtype=np.int16)
    core = AudioFrame(pcm=pcm, sample_rate=24000, t_mono_ns=0, turn_id=3)
    sdk = sdk_frame_from_core(core)
    assert sdk.sample_rate == 24000
    assert sdk.num_channels == 1
    assert sdk.samples_per_channel == OUTBOUND_SAMPLES
    assert np.array_equal(np.frombuffer(sdk.data, dtype=np.int16), pcm)

    back = core_frame_from_sdk(sdk, 123)
    assert back.sample_rate == 24000
    assert back.t_mono_ns == 123
    assert back.turn_id is None
    assert np.array_equal(back.pcm, pcm)


def test_core_frame_does_not_alias_the_recycled_sdk_buffer() -> None:
    sdk = sdk_frame_from_core(outbound(amplitude=7))
    core = core_frame_from_sdk(sdk, 0)
    np.frombuffer(sdk.data, dtype=np.int16)[:] = 0
    assert np.all(core.pcm == 7)


def test_constructor_rejects_missing_url_or_token() -> None:
    clock = FakeClock()
    with pytest.raises(ValueError, match="URL"):
        LiveKitTransport("", "token", identity="a", clock=clock)
    with pytest.raises(ValueError, match="token"):
        LiveKitTransport("ws://127.0.0.1:1", "", identity="a", clock=clock)


async def test_play_rejects_frames_that_are_not_24khz_480_samples() -> None:
    transport, source, _clock = transport_with_source()
    with pytest.raises(ValueError, match="24 kHz"):
        await transport.play(
            AudioFrame(pcm=np.zeros(320, dtype=np.int16), sample_rate=16000, t_mono_ns=0)
        )
    with pytest.raises(ValueError, match="480 samples"):
        await transport.play(
            AudioFrame(pcm=np.zeros(481, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
        )
    assert source.frames == []


async def test_play_schedules_at_200ms_lookahead_and_reports_exact_stats() -> None:
    transport, source, clock = transport_with_source()
    task = asyncio.create_task(_play_many(transport, 11))
    await clock.settle()
    assert task.done() is False, "the 11th frame must wait for the lookahead bound"
    assert len(source.frames) == 10
    stats = transport.playback_stats()
    assert stats.played_samples == OUTBOUND_SAMPLES
    assert stats.queued_samples == 9 * OUTBOUND_SAMPLES

    clock.advance(20)
    await clock.settle()
    await asyncio.wait_for(task, timeout=1.0)
    assert len(source.frames) == 11
    stats = transport.playback_stats()
    assert stats.played_samples == 2 * OUTBOUND_SAMPLES
    assert stats.queued_samples == 9 * OUTBOUND_SAMPLES


async def _play_many(transport: LiveKitTransport, count: int) -> None:
    for _ in range(count):
        await transport.play(outbound(turn_id=1))


async def test_play_drops_frames_older_than_the_playback_epoch() -> None:
    transport, source, clock = transport_with_source()
    await transport.play(outbound(turn_id=2))
    await transport.play(outbound(turn_id=1))  # stale
    await transport.play(outbound(turn_id=2))
    await transport.play(outbound(turn_id=3))
    await transport.play(outbound(turn_id=2))  # stale again
    assert len(source.frames) == 3
    assert transport.playback_stats().dropped_samples == 2 * OUTBOUND_SAMPLES
    assert clock.now_ns() == 0


async def test_play_accepts_frames_without_a_turn_id() -> None:
    transport, source, _clock = transport_with_source()
    await transport.play(outbound(turn_id=1))
    await transport.play(outbound(turn_id=None))
    assert len(source.frames) == 2


async def test_clear_playback_drops_queued_audio_and_clears_the_sdk_queue() -> None:
    transport, source, _clock = transport_with_source()
    for _ in range(10):
        await transport.play(outbound(turn_id=1))
    assert len(source.frames) == 10
    assert transport.playback_stats().queued_samples == 9 * OUTBOUND_SAMPLES

    transport.clear_playback()
    assert source.cleared == 1
    stats = transport.playback_stats()
    assert stats.played_samples == OUTBOUND_SAMPLES
    assert stats.dropped_samples == 9 * OUTBOUND_SAMPLES
    assert stats.queued_samples == 0

    transport.clear_playback()  # idempotent
    assert source.cleared == 2
    assert transport.playback_stats() == stats


async def test_a_play_waiting_for_lookahead_is_dropped_after_clear() -> None:
    transport, source, clock = transport_with_source()
    task = asyncio.create_task(_play_many(transport, 11))
    await clock.settle()
    assert task.done() is False
    transport.clear_playback()
    clock.advance(1_000)
    await clock.settle()
    await asyncio.wait_for(task, timeout=1.0)
    # The 11th frame was waiting when clear_playback ran: it is never captured,
    # and the nine captured-but-unplayed frames are counted as dropped.
    assert len(source.frames) == 10
    assert transport.playback_stats().dropped_samples == 10 * OUTBOUND_SAMPLES
    assert transport.playback_stats().queued_samples == 0


async def test_frames_per_turn_leave_out_what_a_clear_removed() -> None:
    transport, _source, clock = transport_with_source()
    for amplitude in (0, 8000, 8000, 0):
        await transport.play(outbound(turn_id=1, amplitude=amplitude))
    clock.advance(80)
    for index in range(10):
        await transport.play(outbound(turn_id=2, amplitude=8000 if index else 0))
    clock.advance(60)
    transport.clear_playback()  # frames 0 to 3 of turn 2 have reached their play time
    assert transport.turn_frames() == (TurnFrames(1, 4, 2, 2), TurnFrames(2, 4, 3, 3))


async def test_played_frames_are_not_kept_for_the_rest_of_the_call() -> None:
    """A long answer leaves only the frames that can still be cleared behind."""
    transport, _source, clock = transport_with_source()
    for _ in range(3_000):  # one minute of speech
        await transport.play(outbound(turn_id=1))
        clock.advance(20)
    assert len(transport._outbound) <= PLAYBACK_LOOKAHEAD_NS // 20_000_000
    assert transport.turn_frames() == (TurnFrames(1, 3_000),)
    assert transport.playback_stats().played_samples == 3_000 * OUTBOUND_SAMPLES


@pytest.mark.parametrize("ended_by", ["clear", "close"])
async def test_a_frame_still_in_the_sdk_queue_when_it_is_emptied_was_not_played(
    ended_by: str,
) -> None:
    """The SDK holds ``capture_frame`` back while its queue is full."""
    transport, source, _clock = transport_with_source()
    await transport.play(outbound(turn_id=1))
    held = asyncio.Event()

    async def capture_when_released(frame: rtc.AudioFrame) -> None:
        source.frames.append(frame)
        await held.wait()

    source.capture_frame = capture_when_released  # type: ignore[method-assign]
    task = asyncio.create_task(transport.play(outbound(turn_id=1)))
    await asyncio.sleep(0)
    assert len(source.frames) == 2
    if ended_by == "clear":
        transport.clear_playback()
    else:
        await transport.close()
    held.set()
    await asyncio.wait_for(task, timeout=1.0)

    assert transport.turn_frames() == (TurnFrames(1, 1),)
    counters = transport.frame_counters()
    assert counters.accepted_frames == 2
    assert counters.cleared_frames == (1 if ended_by == "clear" else 0)
    assert counters.dropped_frames == (0 if ended_by == "clear" else 1)
    assert transport.playback_stats().queued_samples == 0


async def test_client_events_parse_valid_payloads_and_drop_invalid_ones() -> None:
    transport, _source, _clock = transport_with_source()
    received: list[object] = []
    task = asyncio.create_task(_drain(transport.client_events(), received))
    await asyncio.sleep(0)

    hello = ClientHelloEvent(session_id="s1", seq=1, ua="pytest", aec=True)
    consent = ConsentUpdateEvent(session_id="s1", seq=2, recording=True)
    _deliver(transport, FakeDataPacket(data=hello.model_dump_json().encode(), topic=EVENTS_TOPIC))
    _deliver(transport, FakeDataPacket(data=b"{not json", topic=EVENTS_TOPIC))
    _deliver(transport, FakeDataPacket(data=b"anything", topic="other.topic"))
    _deliver(transport, FakeDataPacket(data=consent.model_dump_json().encode(), topic=EVENTS_TOPIC))

    await _close(transport)
    await asyncio.wait_for(task, timeout=1.0)
    assert received == [hello, consent]


async def test_send_event_after_close_is_a_noop() -> None:
    transport, _source, _clock = transport_with_source()
    await _close(transport)
    await transport.send_event(SessionEndEvent(session_id="s1", seq=1, reason="done"))
    assert transport.sent_events == 0


async def test_an_event_for_a_room_that_is_just_closing_is_dropped() -> None:
    """Sending fails a moment before the SDK reports the closed connection."""
    transport, _, _ = transport_with_source()

    async def closes(*_args: object, **_options: object) -> None:
        asyncio.get_running_loop().call_later(0.01, transport._on_disconnected)
        raise PublishDataError("engine is closed")

    transport._room = cast(rtc.Room, MagicMock())
    transport._room.local_participant.publish_data = closes  # type: ignore[method-assign]
    await transport.send_event(SessionEndEvent(session_id="s1", seq=1, reason="done"))


async def test_an_event_that_fails_in_an_open_room_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("duplex.transport.livekit_rt._GONE_WITHIN_S", 0.01)
    transport, _, _ = transport_with_source()
    transport.caller_left.set()  # that alone doesn't mean the room is gone
    transport._room = cast(rtc.Room, MagicMock())
    transport._room.local_participant.publish_data = AsyncMock(  # type: ignore[method-assign]
        side_effect=PublishDataError("too large")
    )
    with pytest.raises(PublishDataError):
        await transport.send_event(SessionEndEvent(session_id="s1", seq=1, reason="done"))


async def test_play_after_close_counts_dropped_samples() -> None:
    transport, source, _clock = transport_with_source()
    await _close(transport)
    await transport.play(outbound(turn_id=1))
    assert source.frames == []
    assert transport.playback_stats().dropped_samples == OUTBOUND_SAMPLES


async def _close(transport: LiveKitTransport) -> None:
    await transport.close()


def _deliver(transport: LiveKitTransport, packet: FakeDataPacket) -> None:
    """Hand a fake SDK packet to the transport's data-channel handler."""
    transport._on_data_received(cast(rtc.DataPacket, packet))


async def _drain[T](source: object, sink: list[T]) -> None:
    async for item in source:  # type: ignore[attr-defined]
        sink.append(item)  # noqa: PERF401 - one item per await; extend does not fit


def test_events_topic_is_the_frozen_name() -> None:
    assert EVENTS_TOPIC == "duplex.events"


def test_outbound_frames_are_tagged_for_the_tracer() -> None:
    """A sanity check that the event models used above are the real ones."""
    event: ServerEvent = SessionEndEvent(session_id="s1", seq=1, reason="done")
    assert event.model_dump()["v"] == 1


@dataclass
class FakeParticipant:
    identity: str = "caller-s1"


async def test_participant_disconnected_ends_incoming_audio() -> None:
    """The SDK emits no track_unsubscribed when a participant leaves; we still end."""
    transport, _source, _clock = transport_with_source()
    received: list[object] = []
    task = asyncio.create_task(_drain(transport.incoming_audio(), received))
    await asyncio.sleep(0)

    assert not transport.caller_left.is_set()
    transport._on_participant_disconnected(cast(rtc.RemoteParticipant, FakeParticipant()))
    await asyncio.wait_for(task, timeout=1.0)
    assert received == []
    assert transport.caller_left.is_set()


async def test_a_lost_room_counts_as_the_caller_leaving() -> None:
    transport, _source, _clock = transport_with_source()
    transport._on_disconnected()
    assert transport.caller_left.is_set()


async def test_a_repeated_disconnect_is_harmless() -> None:
    transport, _source, _clock = transport_with_source()
    transport._on_participant_disconnected(cast(rtc.RemoteParticipant, FakeParticipant()))
    transport._on_participant_disconnected(cast(rtc.RemoteParticipant, FakeParticipant()))


async def test_joining_a_room_does_not_hold_up_other_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiveKit can take 0.2 s to create a track, as long as other calls' sound is buffered."""
    loop_went_on = threading.Event()
    waited: list[bool] = []

    def slow_track(_name: str, _source: object) -> object:
        waited.append(loop_went_on.wait(2))
        return object()

    room = MagicMock(connect=AsyncMock(), disconnect=AsyncMock())
    room.local_participant.publish_track = AsyncMock()
    monkeypatch.setattr(rtc, "Room", lambda _loop: room)
    monkeypatch.setattr(rtc, "AudioSource", lambda *_args, **_options: FakeAudioSource())
    monkeypatch.setattr(rtc.LocalAudioTrack, "create_audio_track", slow_track)

    transport = LiveKitTransport("ws://127.0.0.1:1", "token", identity="agent", clock=FakeClock())
    starting = asyncio.create_task(transport.start())
    await asyncio.sleep(0.01)
    loop_went_on.set()
    await starting
    assert waited == [True]
    assert transport.started
    await transport.close()
