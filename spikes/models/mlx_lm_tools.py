"""Question (e): mlx-lm tool calling with Qwen3-4B-Instruct-2507-4bit.

Answers, against the pinned model:

  * the exact raw output format for a tool call (2 OpenAI-style tool schemas
    passed through the chat template),
  * whether mlx_lm parses that output (TokenizerWrapper.tool_parser) or the
    caller must,
  * time-to-first-token for a ~1k-token prompt: cold cache vs prompt-cache
    reuse across two turns, 5 runs, median + p95,
  * tokens/s and RSS.

    uv run python spikes/models/mlx_lm_tools.py
"""

from __future__ import annotations

import json
import re
import sys

from common import Timings, now_ns, peak_rss_mb, result_line, rss_mb
from gpu_lock import gpu_lock

MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
FILLER = (
    "Harbourview Physio is a fictional demonstration clinic used by the Duplex "
    "voice-agent evaluation harness. It offers initial assessments and follow-up "
    "treatments, keeps a small team of practitioners, and answers common questions "
    "about parking, opening hours and insurance. "
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "find_slots",
            "description": "Find available appointment slots for a service on a day.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {
                        "type": "string",
                        "description": "Service id, e.g. initial_assessment",
                    },
                    "day": {"type": "string", "description": "Weekday or ISO date"},
                },
                "required": ["service", "day"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clinic_faq",
            "description": "Answer a question about Harbourview Physio policies.",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        },
    },
]

SYSTEM = "You are the Harbourview Physio phone assistant. Keep replies short."
USER1 = "Hi, I'd like to book an initial assessment for next Tuesday afternoon."
USER2 = "Thanks. What are your opening hours on weekends?"


def first_token_ttft(
    model: object, tokenizer: object, prompt: object, cache: object
) -> tuple[str, float, dict]:
    """Stream one response; return (text, ttft_ms, last_response_meta)."""
    from mlx_lm import stream_generate

    start = now_ns()
    ttft_ms = None
    text = ""
    meta: dict = {}
    for response in stream_generate(model, tokenizer, prompt, max_tokens=160, prompt_cache=cache):
        if ttft_ms is None and response.text:
            ttft_ms = (now_ns() - start) / 1e6
        text += response.text
        meta = {
            "prompt_tokens": response.prompt_tokens,
            "prompt_tps": round(response.prompt_tps, 1),
            "generation_tokens": response.generation_tokens,
            "generation_tps": round(response.generation_tps, 1),
            "finish_reason": response.finish_reason,
            "peak_memory_gb": round(response.peak_memory, 2),
        }
    return text, (ttft_ms if ttft_ms is not None else float("nan")), meta


def extract_tool_call(text: str) -> tuple[str | None, dict | None]:
    """Return (payload inside <tool_call>, parsed JSON or an error dict)."""
    match = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if not match:
        return None, None
    payload = match.group(1).strip()
    try:
        return payload, json.loads(payload)
    except json.JSONDecodeError as exc:
        return payload, {"parse_error": str(exc), "raw": payload}


def main() -> None:
    with gpu_lock("mlx-lm"):
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        load_start = now_ns()
        model, tokenizer = load(MODEL_ID)
        load_ms = (now_ns() - load_start) / 1e6
        rss = rss_mb()
        print(f"loaded in {load_ms:.0f} ms, rss {rss} MiB")
        print(f"tool parser: {tokenizer.tool_parser} start={tokenizer.tool_call_start!r}")

        filler = FILLER * 26  # ~1k tokens with the tool schemas
        messages1 = [
            {"role": "system", "content": f"{SYSTEM}\n\nClinic briefing:\n{filler}"},
            {"role": "user", "content": USER1},
        ]
        prompt1 = tokenizer.apply_chat_template(
            messages1, tools=TOOLS, add_generation_prompt=True, tokenize=False
        )
        prompt1_tokens = len(tokenizer.encode(prompt1))
        print(f"prompt1: {prompt1_tokens} tokens")

        # Cold start: first ever generate with this model.
        cache = make_prompt_cache(model)
        reply1, ttft_first, meta_first = first_token_ttft(model, tokenizer, prompt1, cache)
        print(f"first-ever reply ({ttft_first:.0f} ms TTFT):\n{reply1!r}")
        raw_tool_text = reply1
        payload, parsed = extract_tool_call(reply1)
        mlx_parsed = None
        if tokenizer.tool_parser is not None and payload is not None:
            try:
                mlx_parsed = tokenizer.tool_parser(payload)
            except Exception as exc:
                mlx_parsed = f"raised: {exc}"

        # Turn 2: same conversation, new user turn, reusing the turn-1 cache.
        messages2 = [
            *messages1,
            {"role": "assistant", "content": reply1},
            {"role": "user", "content": USER2},
        ]
        prompt2 = tokenizer.apply_chat_template(
            messages2, tools=TOOLS, add_generation_prompt=True, tokenize=False
        )
        assert prompt2.startswith(prompt1), "chat template is not prefix-stable"
        suffix2 = prompt2[len(prompt1) :]
        print(f"suffix2: {len(tokenizer.encode(suffix2))} new tokens")
        reply2, ttft_cached_first, meta2 = first_token_ttft(model, tokenizer, suffix2, cache)
        print(f"turn-2 reply ({ttft_cached_first:.0f} ms TTFT with reused cache):\n{reply2!r}")

        # 5 runs: fresh-cache cold TTFT and cache-reuse TTFT.
        cold_ttft = Timings("cold_ttft_ms")
        cached_ttft = Timings("cached_ttft_ms")
        for run in range(5):
            run_cache = make_prompt_cache(model)
            _, cold_ms, cold_meta = first_token_ttft(model, tokenizer, prompt1, run_cache)
            cold_ttft.add_ns(int(cold_ms * 1e6))
            _, warm_ms, _ = first_token_ttft(model, tokenizer, suffix2, run_cache)
            cached_ttft.add_ns(int(warm_ms * 1e6))
            print(
                f"run {run + 1}: cold {cold_ms:.0f} ms (prefill {cold_meta['prompt_tps']} tok/s), "
                f"reused-cache {warm_ms:.0f} ms"
            )

        result_line(
            {
                "model": MODEL_ID,
                "load_ms": round(load_ms, 1),
                "rss_after_load_mb": rss,
                "peak_rss_mb": peak_rss_mb(),
                "prompt1_tokens": prompt1_tokens,
                "raw_tool_call_text": raw_tool_text,
                "extracted_tool_call": parsed,
                "mlx_lm_tool_parser_type": str(tokenizer.tool_parser),
                "mlx_lm_parsed": mlx_parsed,
                "turn2_reply": reply2,
                "first_ever_ttft_ms": round(ttft_first, 1),
                "first_meta": meta_first,
                "turn2_meta": meta2,
                "cold_ttft": cold_ttft.summary(),
                "cached_ttft": cached_ttft.summary(),
            }
        )


if __name__ == "__main__":
    print("mlx-lm tool spike; python", sys.version.split()[0])
    main()
