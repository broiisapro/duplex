"""A real phone call: SIP and G.711 sound into LiveKit's phone service, with the agent answering.

It starts its own containers and its own agent, on ports of their own, and
stops them again.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import socket
import struct
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from duplex.agent.factory import FakeScripts, load_engines
from duplex.config_ports import resolve_ports
from duplex.core.clock import MonotonicClock
from duplex.core.config import Settings
from duplex.core.types import Done, TextDelta
from duplex.llm.scripted import ScriptedProvider
from duplex.schemas.scenario import load_scenario_file
from duplex.server.phone import phone_host, set_up_phone
from duplex.server.room_host import LiveKitRooms
from duplex.server.session_manager import SessionManager
from duplex.server.tokens import LiveKitCredentials
from duplex_eval.metrics import measure_call
from duplex_eval.runner import DEFAULT_CACHE_DIR, DEFAULT_EXPORT_DIR
from duplex_eval.sip_caller import SipCaller
from duplex_eval.synth import CallerSynth

pytestmark = pytest.mark.livekit

INFRA = Path(__file__).parents[2] / "infra"
PORTS = resolve_ports(23_000)
SIP_PORT, RTP_PORTS = 23_060, "23200-23219"
CALLER = "+15145550123"
COMPOSE = ["docker", "compose", "-f", str(INFRA / "compose.yml")]
COMPOSE += ["-f", str(INFRA / "compose.sip.yml")]
ENV = {
    **os.environ,
    **{name: str(port) for name, port in PORTS.port_env().items()},
    "COMPOSE_PROJECT_NAME": "duplex-phone-test",
    "DUPLEX_PORT_BASE": "23000",
    "SIP_PORT": str(SIP_PORT),
    "SIP_RTP_PORTS": RTP_PORTS,
}


def compose(*words: str) -> str:
    done = subprocess.run([*COMPOSE, *words], env=ENV, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


@pytest.fixture(scope="module")
def containers() -> Iterator[None]:
    try:
        compose("up", "-d", "--wait", "--wait-timeout", "120")
        assert compose("ps", "--format", "{{.Status}}").count("(healthy)") == 4
        yield
    finally:
        compose("down", "--volumes")


@pytest.fixture
def agent(containers: None, tmp_path: Path) -> Iterator[Path]:
    """A running ``duplex serve --phone``; yields its log."""
    del containers
    log = tmp_path / "agent.log"
    command = [str(Path(sys.executable).with_name("duplex")), "serve", "--engines", "fake"]
    with log.open("w") as output:
        server = subprocess.Popen([*command, "--phone"], env=ENV, stdout=output, stderr=output)
    try:
        _wait_for(lambda: "answering calls" in log.read_text() and _active() == 0, 60)
        yield log
    finally:
        server.terminate()
        server.wait(20)


def _active() -> int | None:
    try:
        health = httpx.get(f"http://127.0.0.1:{PORTS.agent}/api/health", timeout=2).json()
    except httpx.TransportError:
        return None
    return int(health["sessions"]["active"])


def _wait_for(check: object, limit_s: float) -> None:
    assert callable(check)
    end = time.monotonic() + limit_s
    while not check():
        assert time.monotonic() < end, "did not happen in time"
        time.sleep(0.2)


class Phone:
    """The least a phone needs: one call out, sound both ways, hang up."""

    def __init__(self) -> None:
        self.signal = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sound = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for item in (self.signal, self.sound):
            item.bind(("127.0.0.1", 0))
        self.signal.settimeout(20)
        self.sound.settimeout(0.02)
        self.call_id, self.tag, self.to_tag = uuid.uuid4().hex, uuid.uuid4().hex[:8], ""

    def _send(self, method: str, number: int, body: str = "") -> None:
        port = self.signal.getsockname()[1]
        lines = [
            f"{method} sip:clinic@127.0.0.1:{SIP_PORT} SIP/2.0",
            f"Via: SIP/2.0/UDP 127.0.0.1:{port};rport;branch=z9hG4bK{uuid.uuid4().hex[:10]}",
            "Max-Forwards: 70",
            f"From: <sip:{CALLER}@127.0.0.1>;tag={self.tag}",
            f"To: <sip:clinic@127.0.0.1>{self.to_tag}",
            f"Call-ID: {self.call_id}",
            f"CSeq: {number} {method}",
            f"Contact: <sip:{CALLER}@127.0.0.1:{port}>",
            *(["Content-Type: application/sdp"] if body else []),
            f"Content-Length: {len(body)}",
        ]
        message = "\r\n".join(lines) + "\r\n\r\n" + body
        self.signal.sendto(message.encode(), ("127.0.0.1", SIP_PORT))

    def call(self) -> None:
        offer = [
            "v=0",
            "o=- 1 1 IN IP4 127.0.0.1",
            "s=-",
            "c=IN IP4 127.0.0.1",
            "t=0 0",
            f"m=audio {self.sound.getsockname()[1]} RTP/AVP 0",
            "a=rtpmap:0 PCMU/8000",
            "a=ptime:20",
            "a=sendrecv",
        ]
        self._send("INVITE", 1, "\r\n".join(offer) + "\r\n")
        answer = ""
        while not answer.startswith("SIP/2.0 2"):
            answer = self.signal.recv(65_535).decode()
            assert not re.match(r"SIP/2\.0 [3-6]", answer), answer
        self.to_tag = ";tag=" + _find(r"(?im)^To:.*tag=([^;\s]+)", answer)
        self.media = ("127.0.0.1", int(_find(r"m=audio (\d+)", answer)))
        self._send("ACK", 1)

    def listen(self, seconds: float) -> int:
        """Send silence and return how many packets with sound came back."""
        loud = 0
        for index in range(round(seconds * 50)):
            started = time.monotonic()
            header = struct.pack("!BBHII", 0x80, 0, index, index * 160, 7)
            self.sound.sendto(header + b"\xff" * 160, self.media)
            while (left := started + 0.02 - time.monotonic()) > 0:
                self.sound.settimeout(left)
                try:
                    loud += len(set(self.sound.recv(2048)[12:])) > 8
                except TimeoutError:
                    break
        return loud

    def hang_up(self) -> None:
        self._send("BYE", 2)


def _find(pattern: str, text: str) -> str:
    match = re.search(pattern, text)
    assert match, text
    return match[1]


def test_the_agent_answers_a_phone_call(agent: Path) -> None:
    phone = Phone()
    phone.call()
    loud = phone.listen(8)
    assert loud > 25, f"only {loud} packets with sound: the agent didn't speak"
    assert _active() == 1
    phone.hang_up()
    _wait_for(lambda: _active() == 0, 10)

    log = agent.read_text()
    assert re.search(r"phone: call [A-Za-z0-9]+ started", log)
    containers = subprocess.run(
        [*COMPOSE, "logs", "--no-color"], env=ENV, capture_output=True, text=True, check=False
    ).stdout
    assert "livekit" in containers
    for output in (log, containers):
        assert CALLER.removeprefix("+") not in output, "the caller's number is in a log"


@pytest.mark.parametrize("loss", [0.0, 0.05])
async def test_the_evaluation_can_call_by_phone(containers: None, loss: float) -> None:
    """One scenario over the line, with everything the scoring reads.

    Also when 5 % of the sound packets get lost each way.

    The agent runs in this process, because only so can its fake speech
    recognition and language model be told what is said.
    """
    del containers
    settings = Settings.from_env({"DUPLEX_PORT_BASE": ENV["DUPLEX_PORT_BASE"]})
    credentials = LiveKitCredentials.from_settings(settings, env={})
    clock = MonotonicClock()
    scenario = load_scenario_file(str(INFRA.parent / "evals/scenarios/faq_hours.yaml"))
    question = scenario.turns[0].say
    answer = "We're open Monday to Friday until 6 PM, and Saturday from 9 AM to 1 PM."
    engines = replace(
        (await load_engines(settings, "fake")).with_fake_scripts(FakeScripts((question,))),
        llm_factory=lambda: ScriptedProvider([[TextDelta(answer), Done({}, "stop")]]),
    )
    manager = SessionManager(
        engines, settings, clock=clock, credentials=credentials, recording_root=None
    )
    said: list[str] = []
    await set_up_phone(credentials)
    async with LiveKitRooms(credentials) as rooms:
        host = asyncio.create_task(phone_host(manager, rooms, clock, say=said.append).run())
        try:
            synth = CallerSynth(None, DEFAULT_CACHE_DIR, export_dir=DEFAULT_EXPORT_DIR)
            record = await SipCaller(credentials, port=SIP_PORT, loss=loss, seed=1).run(
                scenario, synth, timeout_s=60
            )
        finally:
            host.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await host
            await manager.aclose()

    call = measure_call(record, scenario)
    print("PHONE EVAL", record.ended_reason, record.errors, call)
    assert f"phone: call {record.session_id} started" in said
    assert record.errors == []
    assert not call.session_leak
    assert call.disclosure_seen is True
    assert call.wer_hypotheses == call.wer_references
    assert len(call.v2v_ms) == 1
    assert 200 < call.v2v_ms[0] < 3_000
