"""What the tools tell the model in an English call, compared word for word.

The recorded replies, the measured calls and the prompt's examples all depend on
these texts. ``data/english_results.json`` holds one tour through the clinic. If a
change to it is wanted, record it again with
``uv run python -m tests.tools.test_english_results``, and measure the calls again.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from clinic.app import create_app
from duplex.core.types import ToolError
from duplex.tools.clinic_client import ClinicClient

RECORDED = Path(__file__).parent / "data" / "english_results.json"


async def tour() -> list[dict[str, Any]]:
    """Every kind of tool result once, with ids and times of day made stable."""
    results: list[dict[str, Any]] = []
    ids: dict[str, str] = {}

    def stable(entry: dict[str, Any]) -> dict[str, Any]:
        text = json.dumps(entry, ensure_ascii=False)
        for found in re.findall(r"(?:prop|bk)_\w+", text):
            ids.setdefault(found, f"ID{len(ids) + 1}")
        for found, name in ids.items():
            text = text.replace(found, name)
        text = re.sub(r'("(?:expires|created)_at": )"[^"]*"', r'\1"TIME"', text)
        loaded: dict[str, Any] = json.loads(text)
        return loaded

    app = create_app(seed=1234, today=date(2026, 10, 18), admin=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic.test") as http:
        clinic = ClinicClient("http://clinic.test", client=http)

        async def do(name: str, **args: Any) -> dict[str, Any]:
            try:
                result = await clinic.call(name, args)
            except ToolError as error:
                result = {"error": error.code, "message": error.message}
            results.append(stable({"call": name, "args": args, "result": result}))
            return result

        await do("get_services")
        for s in (
            "initial_assessment",
            "follow_up",
            "sports_massage",
            "vestibular_assessment",
            "acupuncture",
            "therapeutic_massage",
        ):
            await do("find_slots", service=s, day="next wednesday")
        await do("find_slots", service="initial_assessment", day="sunday")
        await do("find_slots", service="initial_assessment", day="tuesday", after="afternoon")
        await do("find_slots", service="initial_assessment", day="tuesday", time="7 am")
        await do("find_slots", service="initial_assessment", day="someday")
        await do("find_slots", service="initial_assessment", day="tuesday", time="whenever")
        f = await do("find_slots", service="initial_assessment", day="tuesday", time="two")
        b = await do("confirm_booking", proposal_id=f["proposal_id"])
        await do("get_booking", booking_id=b["booking_id"])
        m = await do(
            "find_slots",
            service="initial_assessment",
            day="wednesday",
            time="one",
            moving_booking_id=b["booking_id"],
        )
        await do(
            "find_slots",
            service="initial_assessment",
            day="wednesday",
            moving_booking_id=b["booking_id"],
        )
        n = await do("confirm_booking", proposal_id=m["proposal_id"])
        await do("confirm_cancellation", booking_id=b["booking_id"], proposal_id="prop_wrong")
        await do(
            "confirm_cancellation",
            booking_id=b["booking_id"],
            proposal_id=m["cancellation"]["proposal_id"],
        )
        p = await do("propose_cancellation", booking_id=n["booking_id"])
        await do("confirm_cancellation", booking_id=n["booking_id"], proposal_id=p["proposal_id"])
        await do("propose_cancellation", booking_id="bk_none")
        for q in (
            "What are your opening hours?",
            "Where are you?",
            "Is there parking?",
            "How much is a massage?",
            "What are your prices?",
            "Do you take insurance?",
            "What should I bring?",
            "What's your cancellation policy?",
            "What happens at the first visit?",
            "Is it wheelchair accessible?",
            "Who works there?",
            "What services do you offer?",
            "Is this a real clinic?",
            "How can I pay?",
            "What's your phone number?",
            "Do you have a pool?",
            "dizziness",
            "Can I bring my dog?",
            "parking and hours",
        ):
            await do("clinic_faq", q=q)
        await do("end_call")
        await do("order_pizza")

    return results


async def test_english_results_are_what_they_were() -> None:
    recorded = json.loads(RECORDED.read_text("utf-8"))
    assert await tour() == recorded


if __name__ == "__main__":
    RECORDED.write_text(
        json.dumps(asyncio.run(tour()), ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
