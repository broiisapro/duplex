# ruff: noqa
# mypy: ignore-errors
"""Time to the first event of each caller turn, with and without the shared prompt start."""

import asyncio, os, statistics, time
from datetime import date
import httpx
import pytest
from clinic.app import create_app
from duplex.agent import prompts
from duplex.agent.history import History
from duplex.agent.tools_loop import parse_tool_args, tool_error_content, tool_result_content
from duplex.core.cancel import CancelToken
from duplex.core.types import TextDelta, ToolCall, ToolCallEvent, ToolError
from duplex.llm import mlx_local
from duplex.tools import clinic_client, registry
from duplex.tools.policy import ToolPolicy, TurnContext

TODAY = date(2026, 11, 2)
CALLS = [
    [
        "Hi, I'd like to book an initial assessment for next Tuesday afternoon.",
        "Is that with Dana?",
        "Two o'clock would be perfect.",
        "What should I bring?",
        "Thank you, bye.",
    ],
    [
        "What time do you close on Saturday?",
        "A sports massage on Friday at ten, please.",
        "Yes, please.",
        "Where can I park?",
        "That's all, thanks.",
    ],
    [
        "Acupuncture on Thursday afternoon, please.",
        "Do you have anything later?",
        "Yes, please book it.",
        "Could you cancel that again?",
        "Yes, please.",
    ],
    [
        "I need a follow-up on Wednesday.",
        "In the afternoon, please.",
        "Yes, that's fine.",
        "What does it cost?",
        "Great, bye.",
    ],
]
SPECS = registry.tool_specs()


async def call(lines, rows):
    provider = mlx_local.MLXLocalProvider()
    app = create_app(seed=1234, today=TODAY, admin=True)
    policy, history = ToolPolicy(), History(prompts.system_prompt(TODAY.isoformat()))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://clinic"
    ) as http:
        tools = clinic_client.ClinicClient("http://clinic", client=http, today=TODAY)
        history.begin_assistant_turn(0)
        history.append_assistant_text(prompts.DISCLOSURE_TEXT)
        history.commit_assistant_turn(prompts.DISCLOSURE_TEXT, interrupted=False)
        for turn, line in enumerate(lines, 1):
            history.append_user_turn(line, turn_id=turn)
            history.begin_assistant_turn(turn)
            for step in range(6):
                started, first, calls, text = time.monotonic(), None, [], ""
                async for event in provider.stream(
                    history.messages_for_llm(), SPECS, CancelToken()
                ):
                    first = first or time.monotonic() - started
                    if isinstance(event, TextDelta):
                        text += event.text
                    elif isinstance(event, ToolCallEvent):
                        calls.append(event)
                if step == 0:
                    rows.append(
                        (
                            turn,
                            first * 1000,
                            provider.last_prefill_tokens,
                            provider.last_common_prefix,
                        )
                    )
                if text:
                    history.append_assistant_text(text)
                for c in calls:
                    args = parse_tool_args(c.args_json)
                    history.record_tool_call(ToolCall(id=c.id, name=c.name, args_json=c.args_json))
                    d = policy.check(
                        c.name, args, TurnContext(history.previous_agent_text_played(), line)
                    )
                    if not d.allowed:
                        history.record_tool_result(
                            c.id, tool_error_content(ToolError(d.code, d.message))
                        )
                        continue
                    try:
                        result = await tools.call(c.name, args)
                    except ToolError as error:
                        history.record_tool_result(c.id, tool_error_content(error))
                        continue
                    policy.observe(c.name, args, result)
                    history.record_tool_result(c.id, tool_result_content(result))
                if not calls:
                    break
            history.commit_assistant_turn(history.current_text(), interrupted=False)


def show(name, values):
    v = sorted(values)
    print(
        f"{name}: median {statistics.median(v):.0f} ms, p95 {v[min(len(v) - 1, round(0.95 * len(v)) - 1)]:.0f} ms (n={len(v)})",
        flush=True,
    )


async def main():
    await call(["Hello."], [])  # loads the model
    for mode in ("before", "after", "before", "after"):
        rows = []
        for lines in CALLS:
            if mode == "before":
                mlx_local._PROMPT_STARTS.clear()
            await call(lines, rows)
        print(f"-- {mode}, load {os.getloadavg()}")
        show("  all turns", [r[1] for r in rows])
        show("  first turns", [r[1] for r in rows if r[0] == 1])
        show("  later turns", [r[1] for r in rows if r[0] > 1])
        print("  prefilled:", [r[2] for r in rows])


import re
import statistics as st

marks = []
inner = mlx_local._stream_responses


def timed(*a, **k):
    text, t0, begun, named, n = "", time.monotonic(), None, None, 0
    for r in inner(*a, **k):
        n += 1
        text += r.text or ""
        now = time.monotonic() - t0
        if begun is None and "<tool_call>" in text:
            begun = now
        if named is None and re.search(r'"name":\s*"\w+"', text):
            named = now
        yield r
    if begun is not None:
        marks.append((begun * 1000, (named or 0) * 1000, (time.monotonic() - t0) * 1000, n))


async def main2():
    await call(["Hello."], [])
    marks.clear()
    for lines in CALLS * 2:
        await call(lines, [])
    print("load", os.getloadavg(), "tool calls", len(marks))
    for i, name in enumerate(("call begins", "name is known", "call complete")):
        v = sorted(m[i] for m in marks)
        print(f"  {name}: median {st.median(v):.0f} ms, p95 {v[round(0.95 * len(v)) - 1]:.0f} ms")
    v = [m[2] - m[1] for m in marks]
    print(
        f"  saved if said when the name is known: median {st.median(v):.0f} ms, tokens {st.median([m[3] for m in marks])}"
    )


@pytest.mark.mlx
async def test_first_word() -> None:
    await main()


@pytest.mark.mlx
async def test_tool_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlx_local, "_stream_responses", timed)
    await main2()
