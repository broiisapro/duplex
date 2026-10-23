"""LiveKit access tokens for the agent and its callers.

Every session needs two tokens: the browser (or eval caller) joins as
``caller-<session_id>`` and the agent joins as ``agent-<session_id>``. Both are
minted locally with the dev API key/secret of the Docker LiveKit server
(``infra/livekit.yaml``); the key and secret can be overridden with
``LIVEKIT_API_KEY``/``LIVEKIT_API_SECRET`` (the public hosted demo in Phase 2
uses the same code against LiveKit Cloud's project keys).

The URL is derived from the port scheme (``ws://127.0.0.1:B+880``) unless
``LIVEKIT_URL`` overrides it. Tokens are signed JWTs with a configurable TTL and
room-join, publish, subscribe and data grants, so a caller can speak, listen
and send consent updates, and nothing else.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from typing import Final

from livekit import api

from duplex.core.config import Settings

__all__ = [
    "DEFAULT_TOKEN_TTL_S",
    "DEV_KEY",
    "DEV_SECRET",
    "LiveKitCredentials",
]

#: The development credentials in ``infra/livekit.yaml`` (local server only).
DEV_KEY: Final = "devkey"
DEV_SECRET: Final = "secret"
#: Default token lifetime: one hour covers a local demo session with room to spare.
DEFAULT_TOKEN_TTL_S: Final = 3600


@dataclass(frozen=True, slots=True)
class LiveKitCredentials:
    """The LiveKit endpoint and the key used to sign tokens for it."""

    api_key: str
    api_secret: str
    url: str

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        env: dict[str, str] | None = None,
    ) -> LiveKitCredentials:
        """Read the URL from ``LIVEKIT_URL`` or the port scheme and the dev keys.

        The dev key/secret are the documented local defaults, not secrets: the
        server in ``infra/livekit.yaml`` ships them. Deployments override both
        through the environment.
        """
        values = os.environ if env is None else env
        url = (values.get("LIVEKIT_URL") or "").strip()
        if not url:
            url = f"ws://127.0.0.1:{settings.ports.livekit_signal}"
        return cls(
            api_key=(values.get("LIVEKIT_API_KEY") or "").strip() or DEV_KEY,
            api_secret=(values.get("LIVEKIT_API_SECRET") or "").strip() or DEV_SECRET,
            url=url,
        )

    def token(
        self,
        *,
        room: str,
        identity: str,
        ttl_s: int = DEFAULT_TOKEN_TTL_S,
    ) -> str:
        """Sign a room-join token with publish, subscribe and data grants."""
        if not room:
            msg = "a LiveKit token needs a room name"
            raise ValueError(msg)
        if not identity:
            msg = "a LiveKit token needs an identity"
            raise ValueError(msg)
        if ttl_s <= 0:
            msg = f"token ttl must be positive (got {ttl_s})"
            raise ValueError(msg)
        grants = api.VideoGrants(
            room_join=True,
            room=room,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True,
        )
        return (
            api.AccessToken(self.api_key, self.api_secret)
            .with_identity(identity)
            .with_name(identity)
            .with_grants(grants)
            .with_ttl(timedelta(seconds=ttl_s))
            .to_jwt()
        )

    def caller_token(
        self,
        *,
        room: str,
        identity: str,
        ttl_s: int = DEFAULT_TOKEN_TTL_S,
    ) -> str:
        """The token ``POST /api/session`` hands to the caller (mic + data)."""
        return self.token(room=room, identity=identity, ttl_s=ttl_s)

    def agent_token(
        self,
        *,
        room: str,
        identity: str,
        ttl_s: int = DEFAULT_TOKEN_TTL_S,
    ) -> str:
        """The token the agent uses for its own participant (same grants, own identity)."""
        return self.token(room=room, identity=identity, ttl_s=ttl_s)
