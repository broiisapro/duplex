"""A caller on the phone line: the same scenarios as over WebRTC, dialled by SIP.

It calls ``sip:clinic@<address>``, where LiveKit's phone service
(``infra/compose.sip.yml``) puts the call into a room and ``duplex serve
--phone`` answers. The sound both ways is G.711 mu-law with 8,000 samples a
second, like on a real line.

A phone line carries no events, and the scoring needs the agent's words and
timings. So a listener that nobody sees joins the call's room and only reads
the data channel. The latencies still come from the sound the phone received.

``loss=0.05`` leaves out 5 % of the sound packets, picked by ``seed``, each way.
Nothing on a phone line sends sound again, so to both ends that is the same as
packets lost on the way. The messages that start and end the call get through.
With ``in_a_row=5`` the same share is lost, but five packets (100 ms) at a time
on average, as real lines do.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import secrets
import struct
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from duplex.core.clock import Clock, MonotonicClock
from duplex.core.events import ClientEvent, ServerEvent, server_event_from_json
from duplex.core.types import AudioFrame
from duplex.schemas.scenario import Scenario
from duplex_eval.caller import (
    AGENT_SAMPLE_RATE,
    AUDIO_QUEUE_FRAMES,
    CALLER_SAMPLE_RATE,
    EVENT_QUEUE_MAX,
    EVENTS_TOPIC,
    FRAME_SAMPLES,
    CallerError,
    build_call_record,
)
from duplex_eval.driver import Hearer, ScenarioDriver, TurnSource
from duplex_eval.synth import CallerSynthesizer

if TYPE_CHECKING:
    from duplex.server.tokens import LiveKitCredentials
    from duplex_eval.records import CallRecord

__all__ = ["PhoneChannel", "SipCaller", "mu_law_decode", "mu_law_encode"]

PHONE_RATE: Final = 8_000
PACKET_SAMPLES: Final = 160
#: G.711 mu-law in RTP.
PAYLOAD_TYPE: Final = 0
#: Both filters delay the sound by 1 ms.
FILTER_DELAY_S: Final = 0.001
_CUTOFF_HZ: Final = 3_600.0
_BIAS: Final = 132
_LOUDEST: Final = 32_635
_POLL_S: Final = 0.05
#: ``sip-_clinic_<session id>``, the rooms of ``duplex.server.phone``.
_ROOM: Final = re.compile(r"sip-_clinic_([A-Za-z0-9]+)")


# --- sound ------------------------------------------------------------------


def mu_law_encode(pcm: np.ndarray) -> bytes:
    """int16 samples as G.711 mu-law, one byte each."""
    samples = np.asarray(pcm).astype(np.int32)
    biased = np.minimum(np.abs(samples), _LOUDEST) + _BIAS
    exponent = np.frexp(biased)[1] - 8
    mantissa = (biased >> (exponent + 3)) & 0x0F
    code = np.where(samples < 0, 0x80, 0) | (exponent << 4) | mantissa
    return bytes((~code & 0xFF).astype(np.uint8))


def mu_law_decode(data: bytes) -> np.ndarray:
    """G.711 mu-law bytes as int16 samples."""
    code = ~np.frombuffer(data, dtype=np.uint8).astype(np.int32) & 0xFF
    level = ((((code & 0x0F) << 3) + _BIAS) << ((code >> 4) & 0x07)) - _BIAS
    decoded: np.ndarray = np.where(code & 0x80, -level, level).astype(np.int16)
    return decoded


class _LowPass:
    """Removes what a phone line can't carry, frame by frame, 1 ms late."""

    def __init__(self, rate: int, gain: float = 1.0) -> None:
        half = round(rate * FILTER_DELAY_S)
        at = np.arange(-half, half + 1)
        taps = np.sinc(2 * _CUTOFF_HZ / rate * at) * np.hamming(2 * half + 1)
        self._taps = taps * gain / taps.sum()
        self._past = np.zeros(2 * half)

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        joined = np.concatenate([self._past, samples])
        self._past = joined[len(samples) :]
        filtered: np.ndarray = np.convolve(joined, self._taps, mode="valid")
        return filtered


def _int16(samples: np.ndarray) -> np.ndarray:
    clipped: np.ndarray = np.clip(np.rint(samples), -32_768, 32_767).astype(np.int16)
    return clipped


# --- the call ---------------------------------------------------------------


class _Datagrams(asyncio.DatagramProtocol):
    def __init__(self, received: Callable[[bytes], None]) -> None:
        self._received = received

    def datagram_received(self, data: bytes, _addr: tuple[str, int]) -> None:
        self._received(data)


def _header(name: str, message: str) -> str:
    match = re.search(rf"(?im)^{name}:\s*(.*?)\r?$", message)
    return match[1] if match else ""


class _Losses:
    """Which packets of one direction get lost: ``share`` of all, in runs when asked."""

    def __init__(self, share: float, in_a_row: float | None, seed: list[int]) -> None:
        if not 0 <= share < 1 or (in_a_row is not None and in_a_row < 1):
            msg = f"can't lose {share} of the packets, {in_a_row} in a row"
            raise ValueError(msg)
        self._random = np.random.default_rng(seed)
        self._losing = False
        # Each one on its own, or a run that begins and ends by chance.
        self._begin = share if in_a_row is None else share / (in_a_row * (1 - share))
        self._go_on = share if in_a_row is None else 1 - 1 / in_a_row

    def next(self) -> bool:
        self._losing = bool(self._random.random() < (self._go_on if self._losing else self._begin))
        return self._losing


class PhoneChannel:
    """A ``CallerChannel`` over one phone call and its unseen listener."""

    def __init__(
        self,
        credentials: LiveKitCredentials,
        *,
        clock: Clock,
        host: str = "127.0.0.1",
        port: int = 5060,
        loss: float = 0.0,
        in_a_row: float | None = None,
        seed: int = 0,
    ) -> None:
        self._credentials = credentials
        self._clock = clock
        # One for each direction, so that neither depends on the other's timing.
        self._losses_out = _Losses(loss, in_a_row, [seed, 0])
        self._losses_in = _Losses(loss, in_a_row, [seed, 1])
        self._server = (host, port)
        self._call_id = secrets.token_hex(16)
        self._tag = secrets.token_hex(4)
        self._to_tag = ""
        self._signal: asyncio.DatagramTransport | None = None
        self._sound: asyncio.DatagramTransport | None = None
        self._media: tuple[str, int] | None = None
        self._answer: asyncio.Future[None] | None = None
        self._hung_up = False
        self._listener: Any = None
        self._audio: asyncio.Queue[AudioFrame | None] = asyncio.Queue(maxsize=AUDIO_QUEUE_FRAMES)
        self._events: asyncio.Queue[ServerEvent | None] = asyncio.Queue(maxsize=EVENT_QUEUE_MAX)
        self._out = _LowPass(CALLER_SAMPLE_RATE)
        # Two of three samples are filled in as zeros, so the filter adds them back.
        self._in = _LowPass(AGENT_SAMPLE_RATE, gain=AGENT_SAMPLE_RATE / PHONE_RATE)
        self._sequence = secrets.randbelow(1 << 15)
        self._stream = secrets.randbits(32)
        self._sent = 0
        self._last_sequence: int | None = None
        self.session_id = ""
        self.dropped_audio_frames = 0
        self.lost_packets = 0
        #: Left out on purpose (``loss``), of the caller's and of the agent's sound.
        self.withheld = [0, 0]
        self.saw_the_start = False

    async def connect(self, *, timeout_s: float = 20.0) -> None:
        """Dial, let the listener into the room, and wait until the agent answers."""
        loop = asyncio.get_running_loop()
        self._answer = loop.create_future()
        self._signal, _ = await loop.create_datagram_endpoint(
            lambda: _Datagrams(self._on_signal), remote_addr=self._server
        )
        self._sound, _ = await loop.create_datagram_endpoint(
            lambda: _Datagrams(self._on_sound),
            local_addr=(self._signal.get_extra_info("sockname")[0], 0),
        )
        try:
            async with asyncio.timeout(timeout_s):
                self._send("INVITE", 1, self._offer())
                await self._listen(await self._find_room())
                await self._answer
        except TimeoutError as exc:
            msg = f"nobody answered at {self._server[0]}:{self._server[1]} in {timeout_s:.0f} s"
            raise CallerError(msg) from exc

    async def send_audio(self, frame: AudioFrame) -> None:
        """Send one 16 kHz 20 ms frame down the line."""
        if frame.sample_rate != CALLER_SAMPLE_RATE or len(frame.pcm) != FRAME_SAMPLES:
            msg = "caller frames must be 16 kHz with 320 samples"
            raise ValueError(msg)
        if self._sound is None or self._media is None or self._hung_up:
            return
        packet = struct.pack(
            "!BBHII",
            0x80,
            PAYLOAD_TYPE,
            (self._sequence + self._sent) & 0xFFFF,
            (self._sent * PACKET_SAMPLES) & 0xFFFFFFFF,
            self._stream,
        )
        self._sent += 1
        payload = mu_law_encode(_int16(self._out(frame.pcm.astype(np.float64))[::2]))
        if self._losses_out.next():
            self.withheld[0] += 1
            return
        self._sound.sendto(packet + payload, self._media)

    async def send_event(self, event: ClientEvent) -> None:
        """A phone has nothing to tell the agent but its sound."""
        del event

    def received_audio(self) -> AsyncIterator[AudioFrame]:
        return _until_none(self._audio)

    def events(self) -> AsyncIterator[ServerEvent]:
        return _until_none(self._events)

    async def close(self) -> None:
        """Hang up and let go of everything; idempotent."""
        if self._signal is not None:
            if not self._hung_up:
                self._send("BYE" if self._to_tag else "CANCEL", 2 if self._to_tag else 1)
            self._signal.close()
            self._signal = None
        if self._sound is not None:
            self._sound.close()
            self._sound = None
        listener, self._listener = self._listener, None
        if listener is not None:
            with contextlib.suppress(Exception):
                await listener.disconnect()
        self._end()

    def _end(self) -> None:
        self._hung_up = True
        _put(self._audio, None)
        _put(self._events, None)

    # -- signalling ----------------------------------------------------------

    def _offer(self) -> str:
        assert self._sound is not None
        host, port = self._sound.get_extra_info("sockname")
        lines = [
            "v=0",
            f"o=- 1 1 IN IP4 {host}",
            "s=-",
            f"c=IN IP4 {host}",
            "t=0 0",
            f"m=audio {port} RTP/AVP {PAYLOAD_TYPE}",
            f"a=rtpmap:{PAYLOAD_TYPE} PCMU/{PHONE_RATE}",
            "a=ptime:20",
            "a=sendrecv",
        ]
        return "\r\n".join(lines) + "\r\n"

    def _send(self, method: str, number: int, body: str = "") -> None:
        assert self._signal is not None
        host, port = self._signal.get_extra_info("sockname")
        to_host, to_port = self._server
        lines = [
            f"{method} sip:clinic@{to_host}:{to_port} SIP/2.0",
            f"Via: SIP/2.0/UDP {host}:{port};rport;branch=z9hG4bK{self._tag}{number}",
            "Max-Forwards: 70",
            f"From: <sip:eval@{host}>;tag={self._tag}",
            f"To: <sip:clinic@{to_host}>{self._to_tag}",
            f"Call-ID: {self._call_id}",
            f"CSeq: {number} {method}",
            f"Contact: <sip:eval@{host}:{port}>",
            *(["Content-Type: application/sdp"] if body else []),
            f"Content-Length: {len(body)}",
        ]
        self._signal.sendto(("\r\n".join(lines) + "\r\n\r\n" + body).encode())

    def _on_signal(self, data: bytes) -> None:
        message = data.decode("utf-8", "replace")
        if message.startswith("BYE "):
            kept = [f"{name}: {_header(name, message)}" for name in ("Via", "From", "To")]
            kept += [f"{name}: {_header(name, message)}" for name in ("Call-ID", "CSeq")]
            if self._signal is not None:
                reply = ["SIP/2.0 200 OK", *kept, "Content-Length: 0", "", ""]
                self._signal.sendto("\r\n".join(reply).encode())
            self._end()
            return
        status = re.match(r"SIP/2\.0 (\d{3})", message)
        if status is None or not _header("CSeq", message).endswith("INVITE"):
            return
        code, answer = int(status[1]), self._answer
        if answer is None or code < 200:
            return
        if code >= 300:
            if not answer.done():
                answer.set_exception(
                    CallerError(f"the call was refused: {message.splitlines()[0]}")
                )
            return
        tag = re.search(r";tag=([^;\s]+)", _header("To", message))
        address = re.search(r"(?m)^c=IN IP4 (\S+)", message)
        port = re.search(r"(?m)^m=audio (\d+)", message)
        if tag is None or address is None or port is None:
            if not answer.done():
                answer.set_exception(CallerError("the call was answered without sound"))
            return
        self._to_tag = f";tag={tag[1]}"
        self._media = (address[1], int(port[1]))
        self._send("ACK", 1)
        if not answer.done():
            answer.set_result(None)

    # -- sound in ------------------------------------------------------------

    def _on_sound(self, packet: bytes) -> None:
        if len(packet) <= 12 or packet[1] & 0x7F != PAYLOAD_TYPE:
            return
        if self._losses_in.next():
            self.withheld[1] += 1
            return
        sequence = int.from_bytes(packet[2:4], "big")
        if self._last_sequence is not None:
            step = (sequence - self._last_sequence) & 0xFFFF
            if step == 0 or step > 0x7FFF:
                return  # twice, or too late to be played
            self.lost_packets += step - 1
        self._last_sequence = sequence
        line = mu_law_decode(packet[12:])
        spread = np.zeros(len(line) * (AGENT_SAMPLE_RATE // PHONE_RATE))
        spread[:: AGENT_SAMPLE_RATE // PHONE_RATE] = line
        frame = AudioFrame(
            pcm=_int16(self._in(spread)),
            sample_rate=AGENT_SAMPLE_RATE,
            t_mono_ns=self._clock.now_ns(),
            turn_id=None,
        )
        self.dropped_audio_frames += _put(self._audio, frame)

    # -- the listener --------------------------------------------------------

    async def _find_room(self) -> str:
        """The room LiveKit made for this call, found by the call's id."""
        from livekit import api

        livekit = api.LiveKitAPI(
            self._credentials.url,
            self._credentials.api_key,
            self._credentials.api_secret,
            failover=False,
        )
        others: set[str] = set()
        try:
            while True:
                if self._answer is not None and self._answer.done():
                    self._answer.result()  # raises when the call was refused
                rooms = await livekit.room.list_rooms(api.ListRoomsRequest())
                for name in (room.name for room in rooms.rooms):
                    match = _ROOM.fullmatch(name)
                    if match is None or name in others:
                        continue
                    people = await livekit.room.list_participants(
                        api.ListParticipantsRequest(room=name)
                    )
                    ids = {
                        person.attributes.get("sip.callIDFull") for person in people.participants
                    }
                    if self._call_id in ids:
                        self.session_id = match[1]
                        return name
                    if ids - {None}:
                        others.add(name)
                await asyncio.sleep(_POLL_S)
        finally:
            await livekit.aclose()

    async def _listen(self, room_name: str) -> None:
        """Join unseen, and take no sound: LiveKit answers once somebody hears the caller."""
        from livekit import api, rtc

        import duplex.transport.livekit_rt  # noqa: F401  (handles the SDK's shutdown)

        grants = api.VideoGrants(
            room_join=True, room=room_name, hidden=True, can_publish=False, can_subscribe=True
        )
        token = (
            api.AccessToken(self._credentials.api_key, self._credentials.api_secret)
            .with_identity(f"listener-{self._tag}")
            .with_grants(grants)
            .to_jwt()
        )
        self._listener = rtc.Room()
        self._listener.on("data_received", self._on_data)
        await self._listener.connect(
            self._credentials.url, token, rtc.RoomOptions(auto_subscribe=False)
        )

    def _on_data(self, packet: Any) -> None:
        if packet.topic != EVENTS_TOPIC:
            return
        event = server_event_from_json(packet.data)
        self.saw_the_start = self.saw_the_start or event.type == "session.ready"
        _put(self._events, event)


async def _until_none[T](queue: asyncio.Queue[T | None]) -> AsyncIterator[T]:
    while (item := await queue.get()) is not None:
        yield item


def _put[T](queue: asyncio.Queue[T], item: T) -> int:
    """Add ``item``, dropping the oldest when full; returns how many were dropped."""
    dropped = 0
    if queue.full():
        queue.get_nowait()
        dropped = 1
    queue.put_nowait(item)
    return dropped


class SipCaller:
    """Run one scenario as a caller on the phone; the counterpart of ``LiveKitCaller``."""

    def __init__(
        self,
        credentials: LiveKitCredentials,
        *,
        clock: Clock | None = None,
        clinic_base_url: str | None = None,
        host: str = "127.0.0.1",
        port: int = 5060,
        loss: float = 0.0,
        in_a_row: float | None = None,
        seed: int = 0,
    ) -> None:
        self._credentials = credentials
        self._loss = loss
        self._in_a_row = in_a_row
        self._seed = seed
        self._clock = clock or MonotonicClock()
        self._clinic_base_url = clinic_base_url
        self._host = host
        self._port = port

    async def run(
        self,
        scenario: Scenario,
        synth: CallerSynthesizer,
        *,
        turn_source: TurnSource | None = None,
        hearer: Hearer | None = None,
        agent_audio_path: Path | None = None,
        timeout_s: float = 120.0,
        tail_silence_ms: float = 1_500.0,
    ) -> CallRecord:
        """Call the clinic and return the call record."""
        channel = PhoneChannel(
            self._credentials,
            clock=self._clock,
            host=self._host,
            port=self._port,
            loss=self._loss,
            in_a_row=self._in_a_row,
            seed=self._seed,
        )
        try:
            await channel.connect()
            driver = ScenarioDriver(
                scenario,
                synth,
                self._clock,
                timeout_s=timeout_s,
                turn_source=turn_source,
                hearer=hearer,
                tail_silence_ms=tail_silence_ms,
            )
            outcome = await driver.run(channel)
        finally:
            await channel.close()
        if not channel.saw_the_start:
            msg = "the listener was not in the room when the call started; its record has a gap"
            raise CallerError(msg)
        errors = []
        lost = channel.lost_packets - channel.withheld[1]
        if lost > 0 or channel.dropped_audio_frames:
            errors.append(
                f"lost {lost} and dropped {channel.dropped_audio_frames} "
                "packets of the agent's sound"
            )
        return await build_call_record(
            scenario,
            outcome,
            session_id=channel.session_id,
            clinic_base_url=self._clinic_base_url,
            agent_audio_path=agent_audio_path,
            extra_errors=errors,
        )
