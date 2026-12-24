"""Trial, not for main: how close the first tool of a booking is, per date."""

from __future__ import annotations

from dataclasses import replace

import pytest

from duplex.agent.prompts import system_prompt
from duplex.core.types import Message
from duplex.llm.mlx_local import MLXLocalProvider, _prompt_tokens
from duplex.models.host import Priority
from duplex.tools.registry import TOOL_SPECS

OLD = (
    "List the clinic's services (ids, names, durations, prices in CAD) and "
    "its practitioners. Use before recommending a service or quoting a price."
)
SAID = (
    "Hi, I'd like to book an initial assessment for next Tuesday afternoon.",
    "I'd like to book a sports massage for Friday morning, please.",
)
DATES = ("2026-11-02", "2026-12-24", "2026-12-25", "2027-01-06", "2027-03-29")


@pytest.mark.mlx
@pytest.mark.parametrize("wording", ["old", "new"])
async def test_margin(wording: str) -> None:
    import mlx.core as mx

    tools = list(TOOL_SPECS)
    if wording == "old":
        tools = [replace(t, description=OLD) if t.name == "get_services" else t for t in tools]
    provider = MLXLocalProvider()

    def score(pair, messages):  # type: ignore[no-untyped-def]
        model, tokenizer = pair
        lead = tokenizer.encode('<tool_call>\n{"name": "', add_special_tokens=False)
        tokens = _prompt_tokens(tokenizer, messages, tools) + list(lead)
        logits = model(mx.array([tokens]))[0]
        last = logits[-1].astype(mx.float32)
        # Whether it calls a tool at all: the first token after the prompt.
        begin = logits[-1 - len(lead)].astype(mx.float32)
        begin = begin - mx.logsumexp(begin)
        ids = {
            n: tokenizer.encode(n, add_special_tokens=False)[0]
            for n in ("find_slots", "get_services")
        }
        return (
            float(last[ids["find_slots"]] - last[ids["get_services"]]),
            float(begin[lead[0]]),
        )

    host = provider._resolve_host()
    for said in SAID:
        for today in DATES:
            messages = [
                Message(role="system", content=system_prompt(today)),
                Message(role="user", content=said),
            ]
            margin, begins = await host.submit(
                lambda pair, m=messages: score(pair, m), priority=Priority.LLM
            )
            print(
                f"MARGIN {wording} {today} find-get={margin:+.2f} p(tool)={begins:.2f} {said[:40]}"
            )
