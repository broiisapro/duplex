"""A real phone call: SIP and G.711 sound into LiveKit's phone service, with the agent answering.

It starts its own containers and its own ``duplex serve --phone``, on ports of
their own, and stops them again.
"""

from __future__ import annotations

import os
import re
import socket
import struct
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from duplex.config_ports import resolve_ports

pytestmark = pytest.mark.livekit

INFRA = Path(__file__).parents[2] / "infra"
PORTS = resolve_ports(23_000)
LAN = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()[0]
print("LAN", LAN)
SIP_PORT, RTP_PORTS = 23_060, "23200-23219"
CALLER = "+15145550123"
COMPOSE = ["docker", "compose", "-f", str(INFRA / "compose.yml")]
COMPOSE += ["-f", str(INFRA / "compose.sip.yml")]
ENV = {
    **os.environ,
    **{name: str(port) for name, port in PORTS.port_env().items()},
    "COMPOSE_PROJECT_NAME": "duplex-phone-test",
    "DUPLEX_PORT_BASE": "23000",
    "SIP_ADDRESS": LAN,
    "SIP_PORT": str(SIP_PORT),
    "SIP_RTP_PORTS": RTP_PORTS,
}


def compose(*words: str) -> str:
    done = subprocess.run([*COMPOSE, *words], env=ENV, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


@pytest.fixture(scope="module")
def agent(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The containers and the agent; yields the agent's log."""
    log = tmp_path_factory.mktemp("phone") / "agent.log"
    try:
        compose("up", "-d", "--wait", "--wait-timeout", "120")
        assert "unhealthy" not in compose("ps", "--format", "{{.Status}}")
        assert compose("ps", "--format", "{{.Status}}").count("(healthy)") == 4
        command = [
            str(Path(sys.executable).with_name("duplex")),
            "serve",
            "--engines",
            "fake",
            "--phone",
        ]
        with log.open("w") as output:
            server = subprocess.Popen(command, env=ENV, stdout=output, stderr=output)
        try:
            _wait_for(lambda: "answering calls" in log.read_text() and _active() == 0, 60)
            yield log
        finally:
            server.terminate()
            server.wait(20)
    finally:
        compose("down", "--volumes")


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
            item.bind((LAN, 0))
        self.signal.settimeout(20)
        self.sound.settimeout(0.02)
        self.call_id, self.tag, self.to_tag = uuid.uuid4().hex, uuid.uuid4().hex[:8], ""

    def _send(self, method: str, number: int, body: str = "") -> None:
        port = self.signal.getsockname()[1]
        lines = [
            f"{method} sip:clinic@{LAN}:{SIP_PORT} SIP/2.0",
            f"Via: SIP/2.0/UDP {LAN}:{port};rport;branch=z9hG4bK{uuid.uuid4().hex[:10]}",
            "Max-Forwards: 70",
            f"From: <sip:{CALLER}@{LAN}>;tag={self.tag}",
            f"To: <sip:clinic@{LAN}>{self.to_tag}",
            f"Call-ID: {self.call_id}",
            f"CSeq: {number} {method}",
            f"Contact: <sip:{CALLER}@{LAN}:{port}>",
            *(["Content-Type: application/sdp"] if body else []),
            f"Content-Length: {len(body)}",
        ]
        message = "\r\n".join(lines) + "\r\n\r\n" + body
        self.signal.sendto(message.encode(), (LAN, SIP_PORT))

    def call(self) -> None:
        offer = [
            "v=0",
            "o=- 1 1 IN IP4 127.0.0.1",
            "s=-",
            f"c=IN IP4 {LAN}",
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
        print("ANSWER", answer)
        self.media = (_find(r"c=IN IP4 (\S+)", answer), int(_find(r"m=audio (\d+)", answer)))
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
    print("LOUD", loud)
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
