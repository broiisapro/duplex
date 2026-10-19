"""FR-1.8: audio for the first chunk starts before the LLM finishes.

With a provider emitting a token every 30 ms, the first TTS frame must be
published to the transport before the provider yields ``Done``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolSpec
from duplex.testing.fakes import ScriptedProvider

SCRIPT = [
    TextDelta("Hello, this is the clinic. "),
    TextDelta("How can I help you today? "),
    TextDelta("I can look that up for you."),
    Done({}, "stop"),
]


class ObservedProvider:
    """Wraps a provider and records when ``Done`` came out of the stream."""

    name = "observed"

    def __init__(self, inner: ScriptedProvider, clock: Any) -> None:
        self._inner = inner
        self._clock = clock
        self.done_ns: int | None = None

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        return self._watch(self._inner.stream(messages, tools, cancel))

    async def _watch(self, iterator: AsyncIterator[LLMEvent]) -> AsyncIterator[LLMEvent]:
        async for event in iterator:
            if isinstance(event, Done) and self.done_ns is None:
                self.done_ns = self._clock.now_ns()
            yield event


async def test_first_tts_frame_published_before_the_llm_finishes(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["hello"],
        scripts=[SCRIPT],
        token_delay_ms=30.0,
        provider_wrapper=lambda inner, clock: ObservedProvider(inner, clock),
    )
    observed = harness.llm
    assert isinstance(observed, ObservedProvider)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)

    first_frame_ns: int | None = None
    for _ in range(300):
        response_frames = [
            out for out in harness.transport.accepted_frames() if out.frame.turn_id == 1
        ]
        if first_frame_ns is None and response_frames:
            first_frame_ns = harness.clock.now_ns()
        if observed.done_ns is not None and first_frame_ns is not None:
            break
        if harness.session.turns_committed == 0:
            harness.inject_silence()
        await harness.pump()

    assert observed.done_ns is not None, "the provider never finished"
    assert first_frame_ns is not None, "no TTS frame was ever published"
    assert first_frame_ns < observed.done_ns, (
        f"first frame at {first_frame_ns} ns, Done at {observed.done_ns} ns"
    )
    await harness.close()
