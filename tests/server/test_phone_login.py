"""A phone app logs in before it calls; the answer has to fit its request."""

from __future__ import annotations

import socket

import pytest

from duplex.server.phone_login import accept_logins, answer

LOGIN = "\r\n".join(
    [
        "REGISTER sip:192.168.1.23:5070 SIP/2.0",
        "Via: SIP/2.0/UDP 192.168.1.40:41000;branch=z9hG4bK.abc;rport",
        "From: <sip:phone@192.168.1.23>;tag=one",
        "To: sip:phone@192.168.1.23",
        "CSeq: 20 REGISTER",
        "Call-ID: call-1",
        "Contact: <sip:phone@192.168.1.40:41000;transport=udp>;+sip.instance=x",
        "Expires: 600",
        "",
        "",
    ]
)


def test_a_login_is_accepted() -> None:
    reply = answer(LOGIN.encode(), "192.168.1.40", 52_000)
    assert reply is not None
    lines = reply.decode().split("\r\n")
    assert lines[0] == "SIP/2.0 200 OK"
    assert (
        "Via: SIP/2.0/UDP 192.168.1.40:41000;branch=z9hG4bK.abc;rport=52000;received=192.168.1.40"
        in lines
    )
    assert "From: <sip:phone@192.168.1.23>;tag=one" in lines
    assert any(line.startswith("To: sip:phone@192.168.1.23;tag=") for line in lines)
    assert "CSeq: 20 REGISTER" in lines
    assert "Call-ID: call-1" in lines
    assert "Contact: <sip:phone@192.168.1.40:41000;transport=udp>;+sip.instance=x" in lines
    assert "Expires: 600" in lines
    assert lines[-2:] == ["", ""]


def test_logging_out_is_accepted_too() -> None:
    logout = LOGIN.replace("Expires: 600", "Expires: 0")
    assert b"\r\nExpires: 0\r\n" in (answer(logout.encode(), "192.168.1.40", 5060) or b"")


@pytest.mark.parametrize(
    ("message", "host"),
    [
        (LOGIN, "8.8.8.8"),  # not from the local network
        (LOGIN.replace("REGISTER", "INVITE"), "192.168.1.40"),
        (LOGIN.replace("Call-ID: call-1\r\n", ""), "192.168.1.40"),
        ("\r\n\r\n", "192.168.1.40"),  # what a phone sends to keep the line open
        ("\xff\x00", "192.168.1.40"),
    ],
)
def test_anything_else_gets_no_answer(message: str, host: str) -> None:
    assert answer(message.encode("latin-1"), host, 5060) is None


async def test_it_answers_on_the_network_and_stops() -> None:
    import asyncio

    loop = asyncio.get_running_loop()
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as phone,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe,
    ):
        phone.bind(("127.0.0.1", 0))
        phone.setblocking(False)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        async with accept_logins("127.0.0.1", port):
            phone.sendto(b"\r\n\r\n", ("127.0.0.1", port))
            phone.sendto(LOGIN.encode(), ("127.0.0.1", port))
            reply = await asyncio.wait_for(loop.sock_recv(phone, 4096), 5)
        assert reply.startswith(b"SIP/2.0 200 OK")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as again:
            again.bind(("127.0.0.1", port))  # the port is free again
