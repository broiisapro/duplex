"""Trial, not for merging: how fast the language model answers on this machine."""

import time

import mlx.core as mx
import pytest

from duplex.agent.prompts import system_prompt
from duplex.core.cancel import CancelToken
from duplex.core.types import Message, TextDelta
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.tools.registry import TOOL_SPECS

SAID = [
    "Hi, I'd like to book an initial assessment for next Tuesday afternoon.",
    "Two o'clock would be perfect.",
    "Yes, please book it.",
]


@pytest.mark.mlx
async def test_speed() -> None:
    provider = MLXLocalProvider(max_tokens=128)
    for call in (1, 2):
        messages = [Message(role="system", content=system_prompt("2026-11-02"))]
        for turn, said in enumerate(SAID, 1):
            messages.append(Message(role="user", content=said))
            start = time.perf_counter()
            first = None
            text = ""
            events = []
            async for event in provider.stream(messages, list(TOOL_SPECS), cancel=CancelToken()):
                first = first or time.perf_counter() - start
                events.append(type(event).__name__)
                if isinstance(event, TextDelta):
                    text += event.text
            total = time.perf_counter() - start
            print(
                f"SPEED call {call} turn {turn}: first {first:.1f} s, all {total:.1f} s, "
                f"{len(events)} events, last {events[-1]}, peak {mx.get_peak_memory() / 1e9:.1f} GB, {text[:60]!r}"
            )
            messages.append(Message(role="assistant", content=text or "One moment."))
