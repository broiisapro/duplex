"""Lets a phone app log in, so that it can call the agent.

Linphone only shows its call screen after an account was accepted, and
LiveKit's phone service doesn't answer such requests (SIP REGISTER). This says
yes to every one from the local network. It remembers nothing, and the login
gives no rights: calls go to LiveKit's phone service, which takes them anyway.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import re
import uuid
from collections.abc import AsyncIterator
from typing import Final

__all__ = ["accept_logins", "answer"]

#: How long a login lasts if the phone doesn't say.
LOGIN_S: Final = 3600
_SHORT_NAMES: Final = {"v": "via", "f": "from", "t": "to", "i": "call-id", "m": "contact"}


def answer(request: bytes, host: str, port: int) -> bytes | None:
    """The reply to one SIP message from ``host``:``port``, or nothing."""
    if not ipaddress.ip_address(host).is_private:
        return None
    first, *lines = request.decode("utf-8", "replace").partition("\r\n\r\n")[0].split("\r\n")
    if not re.fullmatch(r"REGISTER \S+ SIP/2\.0", first):
        return None
    headers: dict[str, list[str]] = {}
    for line in lines:
        name, _, value = line.partition(":")
        name = name.strip().lower()
        headers.setdefault(_SHORT_NAMES.get(name, name), []).append(value.strip())
    if any(name not in headers for name in ("via", "from", "to", "call-id", "cseq")):
        return None

    via, *more_vias = headers["via"]
    # The phone learns here which address its message came from (RFC 3581).
    via = re.sub(r";rport(?=;|$)", f";rport={port}", via) + f";received={host}"
    contacts = [contact for contact in headers.get("contact", []) if contact != "*"]
    asked = re.search(r";expires=(\d+)", ",".join(contacts))
    expires = asked[1] if asked else headers.get("expires", [str(LOGIN_S)])[0]
    reply = [
        "SIP/2.0 200 OK",
        *(f"Via: {value}" for value in (via, *more_vias)),
        f"From: {headers['from'][0]}",
        f"To: {headers['to'][0]};tag={uuid.uuid4().hex[:8]}",
        f"Call-ID: {headers['call-id'][0]}",
        f"CSeq: {headers['cseq'][0]}",
        *(f"Contact: {contact}" for contact in contacts),
        f"Expires: {expires}",
        "Content-Length: 0",
    ]
    return ("\r\n".join(reply) + "\r\n\r\n").encode()


class _Logins(asyncio.DatagramProtocol):
    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        assert isinstance(transport, asyncio.DatagramTransport)
        self._transport = transport

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        reply = answer(data, addr[0], addr[1])
        if reply is not None:
            self._transport.sendto(reply, addr)


@contextlib.asynccontextmanager
async def accept_logins(host: str, port: int) -> AsyncIterator[None]:
    """Answer logins on ``host``:``port`` (UDP) while the block runs."""
    loop = asyncio.get_running_loop()
    transport, _ = await loop.create_datagram_endpoint(_Logins, local_addr=(host, port))
    try:
        yield
    finally:
        transport.close()
        await asyncio.sleep(0)  # the port is only free one step later
