"""``MLXLocalProvider``: pure-helper and bridge tests on every platform, the
real-model tests behind the ``mlx`` marker (GPU lock, never in CI).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from typing import Any, ClassVar, cast

import pytest

from duplex.agent.prompts import system_prompt
from duplex.core.cancel import CancelToken
from duplex.core.types import (
    Done,
    LLMEvent,
    Message,
    Priority,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    ToolCallStarted,
    ToolSpec,
)
from duplex.llm.mlx_local import (
    _PROMPT_STARTS,
    MLXLocalProvider,
    _begins_with,
    _common_prefix_len,
    _Finished,
    _prompt_tokens,
    _start_length,
    _to_chat_message,
    _to_chat_tool,
    _TokenBridge,
)
from duplex.models.host import ModelHost
from duplex.tools.registry import TOOL_SPECS

FIND_SLOTS_TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="find_slots",
        description="Find free appointment slots for a service on a day.",
        parameters={
            "type": "object",
            "properties": {
                "service": {"type": "string", "description": "Service id, e.g. initial_assessment"},
                "day": {"type": "string", "description": "Weekday name or ISO date"},
            },
            "required": ["service", "day"],
        },
    )
]


# --- pure helpers -----------------------------------------------------------


def test_chat_message_conversion_covers_every_field() -> None:
    assistant = Message(
        role="assistant",
        content="Sure.",
        tool_calls=(ToolCall(id="c1", name="find_slots", args_json='{"day": "tuesday"}'),),
    )
    assert _to_chat_message(assistant) == {
        "role": "assistant",
        "content": "Sure.",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "find_slots", "arguments": {"day": "tuesday"}},
            }
        ],
    }
    tool_result = Message(role="tool", content='{"slots": []}', tool_call_id="c1")
    assert _to_chat_message(tool_result) == {
        "role": "tool",
        "content": '{"slots": []}',
        "tool_call_id": "c1",
    }
    user = Message(role="user", content="Hello")
    assert _to_chat_message(user) == {"role": "user", "content": "Hello"}


def test_chat_tool_conversion_is_openai_style() -> None:
    payload = _to_chat_tool(FIND_SLOTS_TOOLS[0])
    assert payload["type"] == "function"
    function = payload["function"]
    assert function["name"] == "find_slots"
    assert function["description"] == "Find free appointment slots for a service on a day."
    assert function["parameters"]["required"] == ["service", "day"]


def test_common_prefix_len() -> None:
    assert _common_prefix_len([], []) == 0
    assert _common_prefix_len([1, 2, 3], [1, 2, 3]) == 3
    assert _common_prefix_len([1, 2, 3], [1, 9, 3]) == 1
    assert _common_prefix_len([1, 2], [1, 2, 3]) == 2
    assert _common_prefix_len([9], [1, 2, 3]) == 0


class _WordTokenizer:
    """Turns a prompt into one number per word, tools first, like the real template."""

    def __init__(self) -> None:
        self._numbers: dict[str, int] = {}

    def apply_chat_template(
        self, messages: list[dict[str, Any]], *, tools: Any, **_kwargs: object
    ) -> list[int]:
        words = json.dumps(tools).split()
        for message in messages:
            words += [f"<{message['role']}>", *message["content"].split(), "</>"]
        return [self._numbers.setdefault(word, len(self._numbers)) for word in words]


def test_the_shared_start_is_the_system_prompt_and_the_tools() -> None:
    tokenizer = _WordTokenizer()
    messages = [
        Message(role="system", content="You are the clinic."),
        Message(role="user", content="Hello there"),
    ]
    tokens = _prompt_tokens(tokenizer, messages, FIND_SLOTS_TOOLS)
    start = _start_length(tokenizer, messages, FIND_SLOTS_TOOLS, tokens)
    # Everything but "Hello there" and the end of the caller's message.
    assert tokens[start:] == _prompt_tokens(tokenizer, messages[1:], [])[-3:]
    assert _begins_with(tokens, tokens[:start])


def test_a_prompt_without_a_system_message_shares_nothing() -> None:
    tokenizer = _WordTokenizer()
    messages = [Message(role="user", content="Hello"), Message(role="user", content="there")]
    tokens = _prompt_tokens(tokenizer, messages, [])
    assert _start_length(tokenizer, messages, [], tokens) == 0


def test_a_start_needs_the_same_tokens_and_something_after_them() -> None:
    assert _begins_with([1, 2, 3], [1, 2])
    assert not _begins_with([1, 2], [1, 2])
    assert not _begins_with([1, 9, 3], [1, 2])
    assert not _begins_with([1], [1, 2])


def test_constructor_rejects_nonsense_bounds() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        MLXLocalProvider(max_tokens=0)
    with pytest.raises(ValueError, match="queue_capacity"):
        MLXLocalProvider(queue_capacity=0)


# --- the worker/loop bridge -------------------------------------------------


async def test_bridge_preserves_order_and_closes() -> None:
    bridge = _TokenBridge(asyncio.get_running_loop(), 4)
    assert bridge.put("a")
    assert bridge.put("b")
    assert await bridge.get() == "a"
    assert await bridge.get() == "b"
    bridge.close()
    assert await bridge.get() is None
    assert bridge.put("c") is False


async def test_bridge_applies_backpressure_until_the_consumer_drains() -> None:
    loop = asyncio.get_running_loop()
    bridge = _TokenBridge(loop, capacity=1)
    assert bridge.put("a")
    third_done = asyncio.Event()

    def worker() -> None:
        bridge.put("b")
        loop.call_soon_threadsafe(third_done.set)

    thread = threading.Thread(target=worker)
    thread.start()
    await asyncio.sleep(0.05)
    assert not third_done.is_set()  # the producer is blocked while full
    assert await bridge.get() == "a"
    await asyncio.wait_for(third_done.wait(), timeout=1.0)
    thread.join(timeout=1.0)
    assert await bridge.get() == "b"


async def test_bridge_close_releases_a_blocked_producer() -> None:
    loop = asyncio.get_running_loop()
    bridge = _TokenBridge(loop, capacity=1)
    assert bridge.put("a")
    result: list[bool] = []

    def worker() -> None:
        result.append(bridge.put("b"))

    thread = threading.Thread(target=worker)
    thread.start()
    await asyncio.sleep(0.05)
    bridge.close()
    thread.join(timeout=1.0)
    assert result == [False]


async def test_bridge_fail_jumps_the_queue() -> None:
    bridge = _TokenBridge(asyncio.get_running_loop(), 4)
    assert bridge.put("a")
    error = RuntimeError("boom")
    bridge.fail(error)
    assert await bridge.get() is error


# --- tool call numbers -------------------------------------------------------


class _SayingProvider(MLXLocalProvider):
    """The real provider with the model replaced by one fixed tool call."""

    def _generate(self, pair: Any, **kwargs: Any) -> None:
        bridge = kwargs["bridge"]
        bridge.put('<tool_call>{"name": "find_slots", "arguments": {}}</tool_call>')
        bridge.put(_Finished(prompt_tokens=1, completion_tokens=1, finish_reason="stop"))


class _InlineHost:
    async def submit(self, runner: Callable[[Any], None], **_kwargs: object) -> None:
        runner(None)


async def _call_ids(provider: MLXLocalProvider, messages: list[Message]) -> list[str]:
    events = await _collect(provider, messages, FIND_SLOTS_TOOLS)
    return [event.id for event in events if isinstance(event, ToolCallEvent)]


async def test_the_same_request_always_gets_the_same_call_id() -> None:
    """Recordings are found by a hash of the request, which includes call ids."""
    provider = _SayingProvider(host=cast("Any", _InlineHost()))
    ask = [Message(role="user", content="Anything on Tuesday?")]
    assert await _call_ids(provider, ask) == ["call_1"]
    assert await _call_ids(provider, ask) == ["call_1"]


async def test_a_call_written_as_text_is_not_spoken() -> None:
    class Writing(MLXLocalProvider):
        def _generate(self, pair: Any, **kwargs: Any) -> None:
            for piece in ("find_", "slots(", '{"day": "tuesday"}', ")"):
                kwargs["bridge"].put(piece)
            kwargs["bridge"].put(_Finished(1, 1, "stop"))

    provider = Writing(host=cast("Any", _InlineHost()))
    events = await _collect(provider, [Message(role="user", content="Tuesday?")], FIND_SLOTS_TOOLS)
    assert not [event for event in events if isinstance(event, TextDelta)]
    assert [event.name for event in events if isinstance(event, ToolCallEvent)] == ["find_slots"]


class _WritingProvider(MLXLocalProvider):
    """The real provider with the model's answers replaced, one per attempt."""

    answers: ClassVar[list[list[str]]] = []

    def _generate(self, pair: Any, **kwargs: Any) -> None:
        for piece in self.answers.pop(0):
            kwargs["bridge"].put(piece)
        kwargs["bridge"].put(_Finished(1, 1, "stop"))


BEGUN = '<tool_call>{"name": "find_slots", "arguments": '


async def _events_of(*answers: list[str]) -> list[LLMEvent]:
    provider = _WritingProvider(host=cast("Any", _InlineHost()))
    provider.answers[:] = answers
    asked = [Message(role="user", content="Hm, Tuesday?")]
    return await _collect(provider, asked, FIND_SLOTS_TOOLS)


async def test_a_call_the_model_writes_is_announced() -> None:
    events = await _events_of([BEGUN, '{"day": "tuesday"}}</tool_call>'])
    assert [type(event) for event in events] == [ToolCallStarted, ToolCallEvent, Done]
    assert events[-1] == Done(
        usage={"prompt_tokens": 1, "completion_tokens": 1}, finish_reason="tool_calls"
    )


async def test_an_unreadable_call_is_still_tried_again_and_announced_once() -> None:
    events = await _events_of(
        [BEGUN, "tuesday or so</tool_call>"], [BEGUN, '{"day": "tuesday"}}</tool_call>']
    )
    assert [type(event) for event in events] == [ToolCallStarted, ToolCallEvent, Done]


async def test_call_ids_stay_unique_within_a_conversation() -> None:
    provider = _SayingProvider(host=cast("Any", _InlineHost()))
    calls = tuple(ToolCall(id=f"call_{n}", name="find_slots", args_json="{}") for n in (1, 4))
    history = [
        Message(role="user", content="Anything on Tuesday?"),
        Message(role="assistant", content="", tool_calls=calls),
        Message(role="assistant", content="", tool_calls=(ToolCall("other", "end_call", "{}"),)),
    ]
    assert await _call_ids(provider, history) == ["call_5"]


# --- real model (mlx marker, GPU lock) --------------------------------------


async def _collect(
    provider: MLXLocalProvider,
    messages: list[Message],
    tools: list[ToolSpec],
    cancel: CancelToken | None = None,
) -> list[LLMEvent]:
    return [event async for event in provider.stream(messages, tools, cancel or CancelToken())]


async def _collect_with_ttft(
    provider: MLXLocalProvider,
    messages: list[Message],
    tools: list[ToolSpec],
) -> tuple[list[LLMEvent], int | None]:
    start_ns = time.monotonic_ns()
    ttft_ns: int | None = None
    events: list[LLMEvent] = []
    async for event in provider.stream(messages, tools, CancelToken()):
        if ttft_ns is None and isinstance(event, TextDelta) and event.text:
            ttft_ns = time.monotonic_ns() - start_ns
        events.append(event)
    return events, ttft_ns


def _reply(events: list[LLMEvent]) -> str:
    return "".join(event.text for event in events if isinstance(event, TextDelta))


@pytest.mark.mlx
async def test_find_slots_tool_call_from_a_real_prompt() -> None:
    provider = MLXLocalProvider(max_tokens=128)
    messages = [
        Message(role="system", content=system_prompt("2026-10-18")),
        Message(
            role="user",
            content="Hi, I'd like an initial assessment on Tuesday. What times are free?",
        ),
    ]
    events = await _collect(provider, messages, FIND_SLOTS_TOOLS)
    calls = [event for event in events if isinstance(event, ToolCallEvent)]
    assert calls, f"expected a tool call, got {events!r}"
    assert all(call.name == "find_slots" for call in calls)
    for call in calls:
        assert isinstance(json.loads(call.args_json), dict)
    assert isinstance(events[-1], Done)


@pytest.mark.mlx
@pytest.mark.parametrize(
    ("said", "first_tool"),
    [
        ("Hi, I'd like an initial assessment on Tuesday. What times are free?", "find_slots"),
        ("I'd like to book an initial assessment for next Tuesday afternoon.", "find_slots"),
        ("Do you have a sports massage on Friday morning?", "find_slots"),
        ("How much is a sports massage?", "clinic_faq"),
        ("What services do you have?", "clinic_faq"),
    ],
)
async def test_the_services_are_only_looked_up_when_the_caller_asks_about_them(
    said: str, first_tool: str
) -> None:
    """Looking them up before every search costs the caller a whole extra reply.

    Questions about prices and services go to the clinic's own answers, without
    the model (see ``duplex.llm.lookup``).
    """
    provider = MLXLocalProvider(max_tokens=128)
    messages = [
        Message(role="system", content=system_prompt("2026-10-18")),
        Message(role="user", content=said),
    ]
    events = await _collect(provider, messages, list(TOOL_SPECS))
    calls = [event.name for event in events if isinstance(event, ToolCallEvent)]
    assert calls == [first_tool]


#: Every weekday, several months, the end of a year and a leap day.
_DATES = (
    "2026-10-18",
    "2026-11-02",
    "2026-11-24",
    "2026-12-10",
    "2026-12-24",
    "2026-12-25",
    "2026-12-31",
    "2027-01-06",
    "2027-02-13",
    "2027-03-29",
    "2027-07-01",
    "2028-02-29",
)


@pytest.mark.mlx
@pytest.mark.parametrize(
    "said",
    [
        # Plain enough for a search without the model, and one for the model itself.
        "Hi, I'd like to book an initial assessment for next Tuesday afternoon.",
        "Hi, I'd like to book an initial assessment with Dana for next Tuesday afternoon.",
    ],
)
async def test_a_booking_starts_with_find_slots_on_any_date(said: str) -> None:
    """The date in the prompt must not decide which tool is called first."""
    first: dict[str, list[str]] = {}
    for today in _DATES:
        provider = MLXLocalProvider(max_tokens=128)
        messages = [
            Message(role="system", content=system_prompt(today)),
            Message(role="user", content=said),
        ]
        events = await _collect(provider, messages, list(TOOL_SPECS))
        first[today] = [event.name for event in events if isinstance(event, ToolCallEvent)][:1]
        print(today, first[today] or _reply(events))
    assert first == {today: ["find_slots"] for today in _DATES}


@pytest.mark.mlx
async def test_two_turns_reuse_the_prompt_cache() -> None:
    provider = MLXLocalProvider(max_tokens=48)
    messages = [
        Message(role="system", content=system_prompt("2026-10-18")),
        Message(role="user", content="Hello! What does the clinic offer?"),
    ]
    first, ttft_cold = await _collect_with_ttft(provider, messages, [])
    assert isinstance(first[-1], Done)
    reply = _reply(first)
    assert reply
    prefill_cold = provider.last_prefill_tokens
    cached_after_first = provider.cached_prompt_tokens

    messages2 = [
        *messages,
        Message(role="assistant", content=reply),
        Message(role="user", content="Thanks! Are you open on Saturday?"),
    ]
    second, ttft_warm = await _collect_with_ttft(provider, messages2, [])
    assert isinstance(second[-1], Done)
    assert _reply(second)
    prefill_warm = provider.last_prefill_tokens
    assert provider.last_common_prefix == cached_after_first  # the whole cache was reused
    assert prefill_warm < prefill_cold

    cold_ms = (ttft_cold or 0) / 1e6
    warm_ms = (ttft_warm or 0) / 1e6
    print(
        f"TTFT cold={cold_ms:.0f} ms ({prefill_cold} prefill tokens), "
        f"warm={warm_ms:.0f} ms ({prefill_warm} prefill tokens, "
        f"{provider.last_common_prefix} cached)"
    )


@pytest.mark.mlx
async def test_a_new_call_starts_from_the_prompt_another_call_processed() -> None:
    system = Message(role="system", content=system_prompt("2026-10-18"))
    tools = list(TOOL_SPECS)
    _PROMPT_STARTS.clear()

    async def ask(said: str) -> tuple[MLXLocalProvider, list[LLMEvent], float]:
        provider = MLXLocalProvider(max_tokens=64)
        messages = [system, Message(role="user", content=said)]
        start_ns = time.monotonic_ns()
        events = await _collect(provider, messages, tools)
        assert provider._prompt_cache[0].offset == provider.cached_prompt_tokens
        return provider, events, (time.monotonic_ns() - start_ns) / 1e6

    # Plain requests and questions about the clinic are answered without the model.
    booking = "I'd like a sports massage with Marcus on Friday at ten."
    alone, first, cold_ms = await ask(booking)
    assert alone.last_common_prefix == 0
    other, _, _ = await ask("Could I book a follow-up with Dana next Wednesday morning?")
    third, again, warm_ms = await ask(booking)
    for provider in (other, third):
        assert provider.last_common_prefix > 0.9 * alone.last_prefill_tokens
        assert provider.last_prefill_tokens < 60
    assert first[0] == again[0]  # the other call in between changed nothing
    print(f"first request of a call: {cold_ms:.0f} ms alone, {warm_ms:.0f} ms from the start")

    # The call that left the start behind goes on with its own cache.
    more = [system, Message(role="user", content=booking), Message(role="user", content="Hello?")]
    await _collect(alone, more, tools)
    assert alone.last_common_prefix > 0.9 * alone.cached_prompt_tokens


@pytest.mark.mlx
async def test_interrupted_history_trims_the_cache_to_the_common_prefix() -> None:
    provider = MLXLocalProvider(max_tokens=48)
    messages = [
        Message(role="system", content=system_prompt("2026-10-18")),
        Message(role="user", content="Hello! Please tell me about the clinic."),
    ]
    first = await _collect(provider, messages, [])
    assert isinstance(first[-1], Done)
    reply = _reply(first)
    assert reply
    cached_before = provider.cached_prompt_tokens

    truncated = reply[: max(1, len(reply) // 2)].rstrip() + "—"
    messages2 = [
        *messages,
        Message(role="assistant", content=truncated, interrupted=True),
        Message(role="user", content="Sorry, go on — are you open on Saturday?"),
    ]
    second = await _collect(provider, messages2, [])
    assert isinstance(second[-1], Done)
    assert _reply(second)
    assert provider.last_common_prefix < cached_before
    assert provider.last_prefill_tokens > 0


@pytest.mark.mlx
async def test_cancel_stops_generation_without_done() -> None:
    provider = MLXLocalProvider(max_tokens=256)
    cancel = CancelToken()
    received: list[LLMEvent] = []
    async for event in provider.stream(
        [Message(role="user", content="Tell me a long story about the clinic.")], [], cancel
    ):
        received.append(event)
        cancel.set()
    assert len(received) <= 1
    assert not any(isinstance(event, Done) for event in received)


@pytest.mark.mlx
async def test_done_carries_usage_and_tool_calls_get_sequential_ids() -> None:
    provider = MLXLocalProvider(max_tokens=128)
    events = await _collect(
        provider,
        [
            Message(role="system", content=system_prompt("2026-10-18")),
            Message(role="user", content="Find me a follow-up slot on Thursday, please."),
        ],
        FIND_SLOTS_TOOLS,
    )
    done = events[-1]
    assert isinstance(done, Done)
    assert done.usage["prompt_tokens"] > 0
    assert done.usage["completion_tokens"] > 0
    calls = [event for event in events if isinstance(event, ToolCallEvent)]
    assert len({call.id for call in calls}) == len(calls)  # ids are unique
    assert all(call.id.startswith("call_") for call in calls)


# -- leaving the queue ---------------------------------------------------------


async def test_a_cancelled_reply_does_not_wait_for_another_calls_reply() -> None:
    """The caller interrupts while the model is still busy with someone else."""
    busy, release = threading.Event(), threading.Event()

    def other_call(_model: object) -> None:
        busy.set()
        release.wait(5)

    async with ModelHost[Any]("test-queue", lambda: (None, None)) as host:
        other = asyncio.create_task(host.submit(other_call, priority=Priority.LLM))
        try:
            await asyncio.to_thread(busy.wait, 5)
            provider = MLXLocalProvider(host=host)
            messages = [Message(role="user", content="hello")]
            reply = asyncio.create_task(_collect(provider, messages, []))
            await asyncio.sleep(0.05)  # its request is in the queue now
            reply.cancel()
            done, _ = await asyncio.wait({reply}, timeout=1)
            assert done == {reply}
            assert reply.cancelled()
            assert not other.done()
        finally:
            release.set()
            await other
