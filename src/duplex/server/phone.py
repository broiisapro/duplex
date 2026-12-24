"""Phone calls: a softphone calls ``sip:clinic@<address>`` and the agent answers.

LiveKit's phone service (``infra/compose.sip.yml``) puts every call into a room
of its own. LiveKit usually names that room after the caller's number, and the
name would reach session ids, logs and traces. The rule here names it after the
number that was called, plus a random part, and hides the caller's number.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from typing import Final

from livekit import api

from duplex.core.clock import Clock
from duplex.server.room_host import ANSWER_S, RoomHost, Rooms
from duplex.server.session_manager import SessionManager
from duplex.server.tokens import LiveKitCredentials

__all__ = ["PHONE_NAME", "NoPhoneService", "phone_host", "set_up_phone"]

#: What is called: ``sip:clinic@<address>``.
PHONE_NAME: Final = "clinic"
#: LiveKit builds ``<prefix>_<called>_<random>``.
_PHONE_ROOM: Final = re.compile(rf"sip-_{PHONE_NAME}_([A-Za-z0-9]+)")


class NoPhoneService(RuntimeError):
    """LiveKit runs without the phone service."""


async def set_up_phone(credentials: LiveKitCredentials) -> None:
    """Tell LiveKit to accept calls to ``clinic``; does nothing if it already does."""
    livekit = api.LiveKitAPI(
        credentials.url, credentials.api_key, credentials.api_secret, failover=False
    )
    try:
        async with asyncio.timeout(ANSWER_S * 2):
            trunks = await livekit.sip.list_inbound_trunk(api.ListSIPInboundTrunkRequest())
            trunk = next((item for item in trunks.items if PHONE_NAME in item.numbers), None)
            if trunk is None:
                trunk = await livekit.sip.create_inbound_trunk(
                    api.CreateSIPInboundTrunkRequest(
                        trunk=api.SIPInboundTrunkInfo(name=PHONE_NAME, numbers=[PHONE_NAME])
                    )
                )
            rules = await livekit.sip.list_dispatch_rule(api.ListSIPDispatchRuleRequest())
            if any(trunk.sip_trunk_id in rule.trunk_ids for rule in rules.items):
                return
            await livekit.sip.create_dispatch_rule(
                api.CreateSIPDispatchRuleRequest(dispatch_rule=_rule(trunk.sip_trunk_id))
            )
    except (api.TwirpError, TimeoutError) as error:
        raise NoPhoneService(str(error) or "no answer") from error
    finally:
        await livekit.aclose()


def _rule(trunk_id: str) -> api.SIPDispatchRuleInfo:
    by_called_number = api.SIPDispatchRuleCallee(room_prefix="sip-", randomize=True)
    return api.SIPDispatchRuleInfo(
        name=PHONE_NAME,
        trunk_ids=[trunk_id],
        hide_phone_number=True,
        rule=api.SIPDispatchRule(dispatch_rule_callee=by_called_number),
    )


def phone_host(
    manager: SessionManager, rooms: Rooms, clock: Clock, *, say: Callable[[str], None]
) -> RoomHost:
    """Answers phone calls. Without a time limit: they come from this network."""
    return RoomHost(
        manager, rooms, clock, name="phone", room_pattern=_PHONE_ROOM, call_s=None, say=say
    )
