"""The filler is for the caller: the model never gets to see it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from duplex.agent.prompts import FILLER_TEXT
from duplex.core.types import Done, TextDelta, ToolCallEvent
from duplex.tools.registry import SLOW_TOOLS


async def test_no_request_holds_the_filler(make_harness: Callable[..., Any]) -> None:
    find = ToolCallEvent(id="call-1", name="clinic_faq", args_json='{"q": "hours"}')
    harness = make_harness(
        transcripts=["what are your hours", "thanks"],
        scripts=[
            [find, Done({}, "tool_calls")],
            [TextDelta("We are open Monday to Friday."), Done({}, "stop")],
            [TextDelta("You're welcome."), Done({}, "stop")],
        ],
        slow_tools=SLOW_TOOLS,
    )
    session = harness.session
    try:
        await harness.start()
        for turn in (1, 2):
            await harness.run_until(lambda: session.state == "listening")
            await harness.speak_then_silence(20, 0)
            await harness.run_until(lambda turn=turn: session.turns_committed == turn)
        await harness.run_until(lambda: session.state == "listening", max_steps=2000)
        heard = [event.text for event in harness.events_of("agent.text") if event.played]
        assert FILLER_TEXT in heard
        requests = harness.llm.requests
        assert len(requests) == 3
        assert FILLER_TEXT not in repr(requests)
        said = [m.content for m in session.history.messages_for_llm() if m.role == "assistant"]
        assert said[-2:] == ["We are open Monday to Friday.", "You're welcome."]
    finally:
        await harness.close()
