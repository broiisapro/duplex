"""Headless WebRTC caller: joins a room, publishes caller audio, records the call.

The caller asks the agent server for a session (``POST /api/session``), joins
the returned room with the LiveKit SDK as an ordinary participant, publishes a
16 kHz mono microphone track and subscribes to the agent's 24 kHz track. It runs
the transport-agnostic :class:`~duplex_eval.driver.ScenarioDriver` over a
:class:`LiveKitChannel`, and returns the same call record shape as the loopback
caller.

Timestamps: every received frame is stamped with ``time.monotonic_ns()`` at
receipt (the driver's clock), and every data-channel event with the same clock.
Server timestamps stay inside ``turn.metrics`` and are never compared with
caller times.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx
import numpy as np

from duplex.core.clock import Clock, MonotonicClock
from duplex.core.events import ClientEvent, ServerEvent, server_event_from_json
from duplex.core.types import AudioFrame
from duplex.schemas.scenario import Scenario
from duplex_eval.driver import (
    DriverOutcome,
    Hearer,
    ScenarioDriver,
    TurnSource,
)
from duplex_eval.synth import CallerSynthesizer

if TYPE_CHECKING:
    from duplex_eval.records import CallRecord

__all__ = [
    "CallerError",
    "EvalScript",
    "LiveKitCaller",
    "LiveKitChannel",
    "SessionOffer",
    "eval_script_for",
    "fetch_clinic_state",
    "request_session",
    "scenario_asr_turns",
]

EVENTS_TOPIC: Final = "duplex.events"
CALLER_SAMPLE_RATE: Final = 16_000
AGENT_SAMPLE_RATE: Final = 24_000
FRAME_SAMPLES: Final = 320
#: Received-audio queue bound: 5 s of 20 ms frames.
AUDIO_QUEUE_FRAMES: Final = 250
#: Data-channel queue bound.
EVENT_QUEUE_MAX: Final = 256
#: Publish queue: keep the SDK's own queue short; the driver paces the stream.
SDK_QUEUE_MS: Final = 100


class CallerError(RuntimeError):
    """The caller could not start or complete a call."""


@dataclass(frozen=True, slots=True)
class SessionOffer:
    """The agent server's ``POST /api/session`` response."""

    session_id: str
    room: str
    token: str
    livekit_url: str


@dataclass(frozen=True, slots=True)
class EvalScript:
    """The per-session script for a server with fake engines.

    A fake-engine server has no scenario context, so the caller supplies the
    committed user turns the session's ``FakeASR`` should return, plus the
    recorded LLM fixture directory to replay. ``llm_fixtures_dir`` is ``None``
    when the server's default fake provider should answer instead.
    """

    scenario_id: str
    asr_turns: tuple[str, ...]
    llm_fixtures_dir: str | None = None

    def as_payload(self) -> dict[str, Any]:
        """The JSON object ``POST /api/session`` expects under ``eval``."""
        return {
            "scenario_id": self.scenario_id,
            "asr_turns": list(self.asr_turns),
            "llm_fixtures_dir": self.llm_fixtures_dir,
        }


def scenario_asr_turns(scenario: Scenario) -> list[str]:
    """The caller utterances that become committed user turns, in order.

    Backchannels ("mm-hm" during the agent's read-back) and noise-only turns
    are deliberately excluded: the session's backchannel path does not commit
    a user turn for them, so a per-committed-turn ``FakeASR`` script must not
    consume an entry. Genuine turns and interruptions do commit.
    """
    turns: list[str] = []
    for turn in scenario.turns:
        text = turn.say.strip()
        if not text:
            continue
        if turn.backchannel_at_agent_audio_ms is not None:
            continue
        turns.append(text)
    return turns


def eval_script_for(scenario: Scenario, *, llm_fixtures_dir: str | None = None) -> EvalScript:
    """Build the eval script a fake-engine server needs for ``scenario``."""
    return EvalScript(
        scenario_id=scenario.id,
        asr_turns=tuple(scenario_asr_turns(scenario)),
        llm_fixtures_dir=llm_fixtures_dir,
    )


async def request_session(
    agent_base_url: str,
    *,
    client: httpx.AsyncClient | None = None,
    voice: str | None = None,
    eval_script: EvalScript | None = None,
    timeout_s: float = 10.0,
) -> SessionOffer:
    """Ask the agent server for a room and a caller token.

    ``429`` means the server is at capacity; any other non-200 is a
    :class:`CallerError` carrying the server's message. An ``eval_script`` is
    only meaningful for a server running ``--engines fake``; a real-engine
    server rejects it with ``400 eval_scripts_require_fake_engines``.
    """
    payload: dict[str, Any] = {} if voice is None else {"voice": voice}
    if eval_script is not None:
        payload["eval"] = eval_script.as_payload()
    owned = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        response = await http.post(f"{agent_base_url.rstrip('/')}/api/session", json=payload)
    except httpx.HTTPError as exc:
        msg = f"agent server at {agent_base_url} is not reachable: {exc}"
        raise CallerError(msg) from exc
    finally:
        if owned:
            await http.aclose()
    if response.status_code == 429:
        msg = f"agent server at {agent_base_url} is at capacity"
        raise CallerError(msg)
    if response.status_code != 200:
        msg = (
            f"POST /api/session on {agent_base_url} returned "
            f"{response.status_code}: {response.text[:200]}"
        )
        raise CallerError(msg)
    try:
        data = response.json()
        return SessionOffer(
            session_id=str(data["session_id"]),
            room=str(data["room"]),
            token=str(data["token"]),
            livekit_url=str(data["livekit_url"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        msg = f"POST /api/session returned a malformed body: {response.text[:200]}"
        raise CallerError(msg) from exc


async def fetch_clinic_state(
    clinic_base_url: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 5.0,
) -> tuple[dict[str, Any], str | None]:
    """Read the final clinic state; returns ``(state, error)``."""
    owned = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        response = await http.get(f"{clinic_base_url.rstrip('/')}/admin/state")
    except httpx.HTTPError as exc:
        return {}, f"clinic state unavailable: {exc}"
    finally:
        if owned:
            await http.aclose()
    if response.status_code != 200:
        return {}, f"clinic state returned HTTP {response.status_code} (is CLINIC_ADMIN=1?)"
    try:
        payload = response.json()
    except ValueError as exc:
        return {}, f"clinic state is not JSON: {exc}"
    return (payload if isinstance(payload, dict) else {}, None)


class LiveKitChannel:
    """A :class:`CallerChannel` over one LiveKit room connection."""

    def __init__(self, offer: SessionOffer, *, clock: Clock) -> None:
        self._offer = offer
        self._clock = clock
        self._room: Any = None
        self._source: Any = None
        self._track: Any = None
        self._stream: Any = None
        self._audio_task: asyncio.Task[None] | None = None
        self._audio_queue: asyncio.Queue[AudioFrame | None] = asyncio.Queue(
            maxsize=AUDIO_QUEUE_FRAMES
        )
        self._event_queue: asyncio.Queue[ServerEvent | None] = asyncio.Queue(
            maxsize=EVENT_QUEUE_MAX
        )
        self.dropped_audio_frames = 0
        self.dropped_events = 0
        self.agent_track_seen = False
        self._agent_track_ready = asyncio.Event()

    @property
    def offer(self) -> SessionOffer:
        return self._offer

    async def connect(self, *, timeout_s: float = 10.0) -> None:
        """Join the room and subscribe to the agent track (the caller track is not published yet).

        Publishing the caller's microphone track makes the SDK send its initial
        silent frames, which is the server's signal to start the disclosure.
        A caller must finish subscribing to the agent's audio first, or
        it loses the start of the disclosure; :meth:`publish` is therefore a
        separate step after :meth:`wait_for_agent_audio`.
        """
        # Loaded before the SDK is first used, so that the transport's handling
        # of the SDK's shutdown also covers a process that is only a caller.
        from livekit import rtc

        import duplex.transport.livekit_rt  # noqa: F401

        room = rtc.Room()
        self._room = room
        room.on("track_subscribed", self._on_track_subscribed)
        room.on("data_received", self._on_data_received)
        try:
            async with asyncio.timeout(timeout_s):
                await room.connect(self._offer.livekit_url, self._offer.token)
        except TimeoutError as exc:
            msg = f"timed out joining room {self._offer.room}"
            raise CallerError(msg) from exc
        except Exception as exc:
            msg = f"could not join room {self._offer.room}: {exc}"
            raise CallerError(msg) from exc

    async def publish(self) -> None:
        """Publish the caller's 16 kHz microphone track (after subscribing)."""
        from livekit import rtc

        if self._room is None:
            msg = "the channel is not connected"
            raise CallerError(msg)
        source = rtc.AudioSource(CALLER_SAMPLE_RATE, 1, queue_size_ms=SDK_QUEUE_MS)
        track = rtc.LocalAudioTrack.create_audio_track("caller", source)
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE
        await self._room.local_participant.publish_track(track, options)
        self._source = source
        self._track = track

    async def send_audio(self, frame: AudioFrame) -> None:
        """Publish one 16 kHz 20 ms frame."""
        from livekit import rtc

        if self._source is None:
            msg = "the channel is not connected"
            raise CallerError(msg)
        if frame.sample_rate != CALLER_SAMPLE_RATE or len(frame.pcm) != FRAME_SAMPLES:
            msg = "caller frames must be 16 kHz with 320 samples"
            raise ValueError(msg)
        live = rtc.AudioFrame.create(CALLER_SAMPLE_RATE, 1, FRAME_SAMPLES)
        np.frombuffer(live.data, dtype=np.int16)[:] = frame.pcm
        await self._source.capture_frame(live)

    async def send_event(self, event: ClientEvent) -> None:
        """Publish one client event, as the browser does."""
        if self._room is None:
            msg = "the channel is not connected"
            raise CallerError(msg)
        await self._room.local_participant.publish_data(
            event.model_dump_json(), reliable=True, topic=EVENTS_TOPIC
        )

    def received_audio(self) -> AsyncIterator[AudioFrame]:
        return self._audio_iter()

    async def _audio_iter(self) -> AsyncIterator[AudioFrame]:
        while True:
            frame = await self._audio_queue.get()
            if frame is None:
                return
            yield frame

    def events(self) -> AsyncIterator[ServerEvent]:
        return self._event_iter()

    async def _event_iter(self) -> AsyncIterator[ServerEvent]:
        while True:
            event = await self._event_queue.get()
            if event is None:
                return
            yield event

    async def wait_for_agent_audio(self, *, timeout_s: float = 5.0) -> bool:
        """Wait until the agent's audio track is subscribed.

        LiveKit sends nothing to a participant that has not subscribed yet, so
        the caller must be listening before it starts publishing speech. The
        session starts its disclosure on the caller's first frame; a
        caller that publishes before subscribing loses the start of it.
        """
        try:
            await asyncio.wait_for(self._agent_track_ready.wait(), timeout=timeout_s)
        except TimeoutError:
            return False
        return True

    async def close(self) -> None:
        """Stop the pump, unpublish and disconnect; idempotent."""
        if self._room is None:
            return
        if self._audio_task is not None:
            self._audio_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._audio_task
            self._audio_task = None
        self._put_sentinel(self._audio_queue)
        self._put_sentinel(self._event_queue)
        with contextlib.suppress(Exception):
            if self._track is not None:
                await self._room.local_participant.unpublish_track(self._track.sid)
        with contextlib.suppress(Exception):
            await self._room.disconnect()
        if self._source is not None:
            with contextlib.suppress(Exception):
                await self._source.aclose()
        self._room = None

    # -- SDK callbacks -------------------------------------------------------

    def _on_track_subscribed(self, track: Any, publication: Any, participant: Any) -> None:
        del publication, participant
        from livekit import rtc

        if self.agent_track_seen or track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        self.agent_track_seen = True
        self._agent_track_ready.set()
        self._stream = rtc.AudioStream(
            track,
            sample_rate=AGENT_SAMPLE_RATE,
            num_channels=1,
            frame_size_ms=20,
            capacity=AUDIO_QUEUE_FRAMES,
        )
        self._audio_task = asyncio.create_task(self._pump_audio(), name="caller-audio")

    async def _pump_audio(self) -> None:
        stream = self._stream
        if stream is None:
            return
        try:
            async for event in stream:
                frame = event.frame
                pcm = np.frombuffer(bytes(frame.data), dtype=np.int16).copy()
                audio = AudioFrame(
                    pcm=pcm,
                    sample_rate=frame.sample_rate,
                    t_mono_ns=self._clock.now_ns(),
                    turn_id=None,
                )
                if self._audio_queue.full():
                    self.dropped_audio_frames += 1
                    with contextlib.suppress(asyncio.QueueEmpty):
                        self._audio_queue.get_nowait()
                self._audio_queue.put_nowait(audio)
        finally:
            self._put_sentinel(self._audio_queue)

    def _on_data_received(self, packet: Any) -> None:
        if getattr(packet, "topic", "") not in ("", EVENTS_TOPIC):
            return
        payload = packet.data
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        try:
            event = server_event_from_json(payload)
        except Exception:
            self.dropped_events += 1
            return
        if self._event_queue.full():
            self.dropped_events += 1
            with contextlib.suppress(asyncio.QueueEmpty):
                self._event_queue.get_nowait()
        self._event_queue.put_nowait(event)

    @staticmethod
    def _put_sentinel(queue: asyncio.Queue[Any]) -> None:
        if queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(None)


class LiveKitCaller:
    """Run one scenario as a headless WebRTC participant."""

    def __init__(
        self,
        agent_base_url: str,
        *,
        clock: Clock | None = None,
        clinic_base_url: str | None = None,
        connect_timeout_s: float = 10.0,
        llm_fixtures_dir: str | Path | None = None,
        eval_scripts: bool = True,
        ask: Callable[[], Awaitable[SessionOffer]] | None = None,
    ) -> None:
        self.agent_base_url = agent_base_url.rstrip("/")
        #: Gets the room from somewhere else than the agent server.
        self._ask = ask
        self._clock = clock or MonotonicClock()
        self._clinic_base_url = clinic_base_url
        self._connect_timeout_s = connect_timeout_s
        self._llm_fixtures_dir = None if llm_fixtures_dir is None else str(llm_fixtures_dir)
        #: Whether to ask the server for a fake-engine eval script. A real
        #: server rejects the ``eval`` field, so real-engine runs turn it off.
        self._eval_scripts = eval_scripts

    async def run(
        self,
        scenario: Scenario,
        synth: CallerSynthesizer,
        *,
        turn_source: TurnSource | None = None,
        hearer: Hearer | None = None,
        agent_audio_path: Path | None = None,
        timeout_s: float = 120.0,
        tail_silence_ms: float | None = None,
        echo: bool | None = None,
    ) -> CallRecord:
        """Call the agent through LiveKit and return the call record.

        ``echo``: whether the caller's device sends the agent's voice back;
        ``None`` leaves it to the scenario.
        """
        script = (
            eval_script_for(scenario, llm_fixtures_dir=self._llm_fixtures_dir)
            if self._eval_scripts
            else None
        )
        if self._ask is not None:
            offer = await self._ask()
        else:
            offer = await request_session(self.agent_base_url, eval_script=script)
        channel = LiveKitChannel(offer, clock=self._clock)
        await channel.connect(timeout_s=self._connect_timeout_s)
        # Subscribe before publishing the caller track: the server starts the
        # disclosure on the caller's first inbound frame, and LiveKit does not
        # replay media to a participant that was not listening.
        await channel.wait_for_agent_audio()
        await channel.publish()
        outcome: DriverOutcome
        try:
            driver = ScenarioDriver(
                scenario,
                synth,
                self._clock,
                timeout_s=timeout_s,
                turn_source=turn_source,
                hearer=hearer,
                tail_silence_ms=1_500.0 if tail_silence_ms is None else tail_silence_ms,
                echo=echo,
            )
            outcome = await driver.run(channel)
        finally:
            await channel.close()
        return await build_call_record(
            scenario,
            outcome,
            session_id=offer.session_id,
            clinic_base_url=self._clinic_base_url,
            agent_audio_path=agent_audio_path,
            extra_errors=[f"dropped {channel.dropped_audio_frames} agent frames"]
            if channel.dropped_audio_frames
            else [],
        )


async def build_call_record(
    scenario: Scenario,
    outcome: DriverOutcome,
    *,
    session_id: str,
    clinic_base_url: str | None,
    agent_audio_path: Path | None = None,
    extra_errors: list[str] | None = None,
) -> CallRecord:
    """Assemble the eval record, including the final clinic state and audio WAV."""
    from duplex_eval.records import CallRecord

    clinic_state: dict[str, Any] = {}
    errors: list[str] = list(outcome.errors) + list(extra_errors or [])
    if clinic_base_url:
        clinic_state, clinic_error = await fetch_clinic_state(clinic_base_url)
        if clinic_error:
            errors.append(clinic_error)
    written: str | None = None
    if agent_audio_path is not None and outcome.agent_pcm.size:
        import soundfile as sf

        agent_audio_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(
            str(agent_audio_path),
            outcome.agent_pcm,
            outcome.agent_sample_rate,
            subtype="PCM_16",
        )
        written = str(agent_audio_path)
    return CallRecord(
        scenario_id=scenario.id,
        session_id=session_id or outcome.session_id,
        caller_voice=scenario.caller_voice,
        utterances=list(outcome.utterances),
        frames=list(outcome.frames),
        events=list(outcome.events),
        agent_audio_path=written,
        clinic_state=clinic_state,
        ended_reason=outcome.ended_reason,
        errors=errors,
    )
