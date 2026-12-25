"""The phone caller without LiveKit: its sound, and a call to a small fake phone server."""

from __future__ import annotations

import asyncio
import re
import struct
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import pytest

from duplex.audio.phone import mu_law
from duplex.core.clock import MonotonicClock
from duplex.core.types import AudioFrame
from duplex.server.tokens import LiveKitCredentials
from duplex_eval.caller import CallerError
from duplex_eval.sip_caller import PhoneChannel, _Losses, mu_law_decode, mu_law_encode

CREDENTIALS = LiveKitCredentials(api_key="devkey", api_secret="secret", url="ws://127.0.0.1:1")


def test_the_coding_is_the_phone_lines() -> None:
    every_sample = np.arange(-32_768, 32_768, dtype=np.int32).astype(np.int16)
    coded = mu_law_encode(every_sample)
    assert len(coded) == len(every_sample)
    assert np.array_equal(mu_law_decode(coded), mu_law(every_sample))
    # From the G.711 table: silence and both ends.
    assert mu_law_encode(np.array([0, 32_767, -32_768], dtype=np.int16)) == b"\xff\x80\x00"


class FakePhoneServer(asyncio.DatagramProtocol):
    """Answers a call, keeps the sound it gets and plays packets it is told to."""

    def __init__(self, answer: str = "200 OK") -> None:
        self.answer = answer
        self.requests: list[str] = []
        self.replies: list[str] = []
        self.sound: list[bytes] = []
        self.caller: Any = None
        self.caller_sound = ("", 0)

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport: Any = transport

    @property
    def port(self) -> int:
        return int(self.transport.get_extra_info("sockname")[1])

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if data[0] == 0x80:
            self.sound.append(data)
            return
        message = data.decode()
        if message.startswith("SIP/2.0"):
            self.replies.append(message.splitlines()[0])
            return
        self.requests.append(message.split(" ")[0])
        self.caller = addr
        if message.startswith("INVITE"):
            offered = re.search(r"m=audio (\d+)", message)
            assert offered
            self.caller_sound = (addr[0], int(offered[1]))
            kept = [line for line in message.split("\r\n") if line.startswith(("Via", "From"))]
            kept += [line for line in message.split("\r\n") if line.startswith(("Call-ID", "CSeq"))]
            to = "To: <sip:clinic@127.0.0.1>;tag=server"
            body = f"v=0\r\nc=IN IP4 127.0.0.1\r\nm=audio {self.port} RTP/AVP 0\r\n"
            for status in ("180 Ringing", self.answer):
                reply = [f"SIP/2.0 {status}", *kept, to, "", body]
                self.transport.sendto("\r\n".join(reply).encode(), addr)

    def play(self, sequence: int, sound: bytes) -> None:
        packet = struct.pack("!BBHII", 0x80, 0, sequence & 0xFFFF, 0, 1) + sound
        self.transport.sendto(packet, self.caller_sound)

    def hang_up(self) -> None:
        lines = ["BYE sip:eval SIP/2.0", "Via: x", "From: a", "To: b", "Call-ID: c", "CSeq: 1 BYE"]
        self.transport.sendto(("\r\n".join(lines) + "\r\n\r\n").encode(), self.caller)


@pytest.fixture
async def server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakePhoneServer]:
    async def room(_channel: PhoneChannel) -> str:
        return "sip-_clinic_abc"

    async def listen(_channel: PhoneChannel, _room: str) -> None:
        return

    monkeypatch.setattr(PhoneChannel, "_find_room", room)
    monkeypatch.setattr(PhoneChannel, "_listen", listen)
    transport, protocol = await asyncio.get_running_loop().create_datagram_endpoint(
        FakePhoneServer, local_addr=("127.0.0.1", 0)
    )
    yield protocol
    transport.close()


def tone(hertz: float, rate: int, samples: int) -> np.ndarray:
    wave: np.ndarray = (8_000 * np.sin(2 * np.pi * hertz * np.arange(samples) / rate)).astype(
        np.int16
    )
    return wave


def loudness(pcm: np.ndarray) -> float:
    return float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))


async def _until(check: Any) -> None:
    for _ in range(1_000):
        if check():
            return
        await asyncio.sleep(0.005)
    pytest.fail("did not happen within 5 s")


async def test_a_call_carries_sound_both_ways(server: FakePhoneServer) -> None:
    channel = PhoneChannel(CREDENTIALS, clock=MonotonicClock(), port=server.port)
    await channel.connect()

    # Out: 1 kHz comes through as it was, 6 kHz doesn't fit through a phone line.
    for hertz in (1_000, 6_000):
        sent = tone(hertz, 16_000, 3_200)
        for start in range(0, 3_200, 320):
            frame = AudioFrame(pcm=sent[start : start + 320], sample_rate=16_000, t_mono_ns=0)
            await channel.send_audio(frame)
    await _until(lambda: len(server.sound) == 20)
    numbers = [int.from_bytes(packet[2:4], "big") for packet in server.sound]
    assert [(number - numbers[0]) & 0xFFFF for number in numbers] == list(range(20))
    assert {len(packet) for packet in server.sound} == {172}
    heard = [mu_law_decode(b"".join(p[12:] for p in part)) for part in _halves(server.sound)]
    assert loudness(heard[0][160:]) == pytest.approx(loudness(tone(1_000, 8_000, 800)), rel=0.03)
    assert loudness(heard[1][160:]) < 0.02 * loudness(heard[0])

    # In: 24 kHz frames of 20 ms, equally loud; a gap is counted, a repeat isn't played.
    answer = mu_law_encode(tone(1_000, 8_000, 1_600))
    for index, number in enumerate([65_534, 65_535, 0, 0, 1, 4]):
        server.play(number, answer[index * 160 : index * 160 + 160])
    frames = [frame async for frame in _first(channel, 5)]
    assert {(len(frame.pcm), frame.sample_rate) for frame in frames} == {(480, 24_000)}
    assert loudness(frames[1].pcm) == pytest.approx(loudness(tone(1_000, 24_000, 480)), rel=0.05)
    assert channel.lost_packets == 2

    await channel.close()
    await _until(lambda: server.requests == ["INVITE", "ACK", "BYE"])


def _halves(packets: list[bytes]) -> tuple[list[bytes], list[bytes]]:
    return packets[:10], packets[10:]


async def _first(channel: PhoneChannel, count: int) -> AsyncIterator[AudioFrame]:
    async with asyncio.timeout(5):
        async for frame in channel.received_audio():
            yield frame
            count -= 1
            if count == 0:
                return


@pytest.mark.parametrize(("share", "in_a_row", "run"), [(0.05, None, 1 / 0.95), (0.05, 5, 5.0)])
def test_as_much_is_lost_as_asked_for(share: float, in_a_row: float | None, run: float) -> None:
    losses = _Losses(share, in_a_row, [1, 0])
    lost = np.array([False, *(losses.next() for _ in range(200_000)), False])
    runs = np.count_nonzero(lost[1:] & ~lost[:-1])
    assert lost.mean() == pytest.approx(share, rel=0.06)
    assert lost.sum() / runs == pytest.approx(run, rel=0.05)


def test_an_impossible_loss_is_refused() -> None:
    for share, in_a_row in ((1.0, None), (-0.1, None), (0.05, 0.5)):
        with pytest.raises(ValueError, match="can't lose"):
            _Losses(share, in_a_row, [1, 0])


async def test_a_bad_line_loses_packets_both_ways(server: FakePhoneServer) -> None:
    channel = PhoneChannel(CREDENTIALS, clock=MonotonicClock(), port=server.port, loss=0.2, seed=3)
    await channel.connect()
    frame = AudioFrame(pcm=np.zeros(320, dtype=np.int16), sample_rate=16_000, t_mono_ns=0)
    for number in range(200):
        await channel.send_audio(frame)
        server.play(number, b"\xff" * 160)
        if number % 20 == 0:
            await asyncio.sleep(0.001)  # neither end's buffer runs over
    await _until(lambda: len(server.sound) + channel.withheld[0] == 200)
    await _until(lambda: channel._audio.qsize() + channel.withheld[1] == 200)
    assert 20 < channel.withheld[0] < 60
    assert 20 < channel.withheld[1] < 60
    # The numbers go on, so the other end knows that something is missing.
    numbers = [int.from_bytes(packet[2:4], "big") for packet in server.sound]
    assert (numbers[-1] - numbers[0]) & 0xFFFF > len(numbers)
    await channel.close()


async def test_the_agent_can_hang_up(server: FakePhoneServer) -> None:
    channel = PhoneChannel(CREDENTIALS, clock=MonotonicClock(), port=server.port)
    await channel.connect()
    await _until(lambda: "ACK" in server.requests)
    server.hang_up()
    async with asyncio.timeout(5):
        assert [frame async for frame in channel.received_audio()] == []
        assert [event async for event in channel.events()] == []
    await _until(lambda: server.replies == ["SIP/2.0 200 OK"])
    await channel.close()
    assert "BYE" not in server.requests  # it is over already


async def test_a_refused_call_is_an_error(server: FakePhoneServer) -> None:
    server.answer = "486 Busy Here"
    channel = PhoneChannel(CREDENTIALS, clock=MonotonicClock(), port=server.port)
    with pytest.raises(CallerError, match="486 Busy Here"):
        await channel.connect()
    await channel.close()
