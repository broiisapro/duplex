"""Test calls through the hosted demo.

The demo's Worker gives out the rooms, behind a human check and with limits.
Test callers can't solve that check, so they send a secret instead. It comes
from ``TEST_BYPASS_SECRET`` and is never printed or written down.

A whole suite also skips the daily limit per address. Nothing skips the limits
on calls at once and per month.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Final
from urllib.parse import urlsplit

import httpx

from duplex_eval.caller import CallerError, SessionOffer

__all__ = [
    "CALLS_AT_ONCE",
    "CALLS_PER_DAY",
    "CloudError",
    "HostedDemo",
    "join_and_leave",
    "probe_daily_limit",
]

#: The Worker's own limits (``infra/worker/src/calls.ts``).
CALLS_AT_ONCE: Final = 2
CALLS_PER_DAY: Final = 3

#: A place is free again about 30 seconds after the caller has left.
PLACE_WAIT_S: Final = 90.0
PLACE_POLL_S: Final = 5.0

URL_ENV: Final = "DUPLEX_WORKER_URL"
SECRET_ENV: Final = "TEST_BYPASS_SECRET"

_REFUSALS: Final = {
    "ip_daily": "this address has used up its calls for today (they count per day in UTC)",
    "capacity": "the demo takes two calls at once and no place got free",
    "monthly": "the demo has used up its minutes for this month",
    "turnstile": f"the Worker doesn't accept {SECRET_ENV}, or has none set",
}


class CloudError(CallerError):
    """The hosted demo gave no call; ``reason`` is the Worker's own word for it."""

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason


class HostedDemo:
    """The Worker of the hosted demo, as a test caller sees it."""

    def __init__(
        self,
        url: str,
        secret: str,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        parts = urlsplit(url)
        local = parts.hostname in ("127.0.0.1", "localhost", "::1")
        if parts.scheme != "https" and not (local and parts.scheme == "http"):
            msg = f"{URL_ENV} must start with https://, because the secret is sent there"
            raise CloudError(msg)
        self.url = url.rstrip("/")
        self._secret = secret
        self._client = client
        self._sleep = sleep
        self._now = now

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> HostedDemo:
        """The demo named in the environment; raises with the names that are missing."""
        env = os.environ if env is None else env
        values = {name: env.get(name, "").strip() for name in (URL_ENV, SECRET_ENV)}
        missing = [name for name, value in values.items() if not value]
        if missing:
            msg = f"the hosted demo needs {' and '.join(missing)} in the environment"
            raise CloudError(msg)
        return cls(values[URL_ENV], values[SECRET_ENV])

    async def require_live(self) -> None:
        """Raise unless the computer that answers the calls is online."""
        response = await self._send("GET", "/status")
        try:
            status = response.json()
            live, beat = status["live"], status["last_heartbeat_s"]
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"GET /status returned a malformed body (HTTP {response.status_code})"
            raise CloudError(msg) from exc
        if live is not True:
            seen = "never" if beat is None else f"{beat} s ago"
            msg = f"the hosted demo is offline (last heartbeat: {seen}); start `duplex host`"
            raise CloudError(msg)

    async def ask(self, *, suite: bool) -> SessionOffer:
        """Ask for one call, and wait for a place while both are taken.

        ``suite`` skips the daily limit per address.
        """
        deadline = self._now() + PLACE_WAIT_S
        while True:
            try:
                return await self._ask_once(suite=suite)
            except CloudError as refused:
                if refused.reason != "capacity" or self._now() >= deadline:
                    raise
            await self._sleep(PLACE_POLL_S)

    async def _ask_once(self, *, suite: bool) -> SessionOffer:
        headers = {"x-duplex-test-bypass": self._secret}
        if suite:
            headers["x-duplex-test-run"] = "suite"
        response = await self._send("POST", "/session", headers=headers, json={})
        try:
            data = response.json()
            if response.status_code in (403, 429):
                reason = str(data["error"])
                raise CloudError(
                    _REFUSALS.get(reason, f"the Worker refused the call: {reason}"), reason=reason
                )
            return SessionOffer(
                session_id=str(data["session_id"]),
                room=str(data["room"]),
                token=str(data["token"]),
                livekit_url=str(data["livekit_url"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"POST /session returned a malformed body (HTTP {response.status_code})"
            raise CloudError(msg) from exc

    async def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        client = self._client or httpx.AsyncClient(timeout=15.0)
        try:
            return await client.request(method, f"{self.url}{path}", **kwargs)
        except httpx.HTTPError as exc:
            msg = f"the Worker at {self.url} is not reachable: {type(exc).__name__}"
            raise CloudError(msg) from exc
        finally:
            if self._client is None:
                await client.aclose()


async def join_and_leave(offer: SessionOffer) -> None:
    """Enter the room and leave it, so that the Worker gives the place back.

    A room nobody ever enters keeps its place for five minutes.
    """
    from duplex.core.clock import MonotonicClock
    from duplex_eval.caller import LiveKitChannel

    channel = LiveKitChannel(offer, clock=MonotonicClock())
    try:
        await channel.connect()
    finally:
        await channel.close()


async def probe_daily_limit(
    demo: HostedDemo,
    visit: Callable[[SessionOffer], Awaitable[None]],
    say: Callable[[str], None],
) -> bool:
    """Start calls until the Worker should refuse one; True when it does.

    ``visit`` joins and leaves a room. Any refusal but the daily one is raised,
    because it says nothing about the daily limit.
    """
    last = CALLS_PER_DAY + 1
    for number in range(1, last + 1):
        name = f"{number}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(number, 'th') } session from same IP"
        try:
            offer = await demo.ask(suite=False)
        except CloudError as refused:
            if refused.reason != "ip_daily":
                raise
            if number == last:
                say(f"{name} → 429 OK")
                return True
            say(
                f"{name} → 429 too early: this address may have called earlier today, "
                "then try again tomorrow (UTC)"
            )
            return False
        await visit(offer)
        if number == last:
            say(f"{name} → 200, but the limit is {CALLS_PER_DAY} a day")
            return False
        say(f"{name} → 200")
    raise AssertionError("unreachable")
