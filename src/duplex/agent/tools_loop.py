"""Helpers for the session's tool loop (FR-1.16-FR-1.18).

The loop itself lives in :mod:`duplex.agent.session` because it shares the
turn worker, the history and the event outbox with the response pipeline.
This module holds the pure pieces:

* ``parse_tool_args`` -- a JSON object from the provider's ``args_json``
  (never raises: a malformed payload becomes an empty mapping and the tool
  call then fails through its normal error path);
* ``mask_args`` -- the PII-masked arguments the ``tool.call`` event carries
  (phone-like values become ``***-***-1234``);
* ``summarize_result`` / ``summarize_error`` -- the short, PII-free
  ``tool.result`` summary;
* ``tool_result_content`` -- the JSON text appended to history as the tool
  message the LLM sees next.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from duplex.core.types import ToolError

__all__ = [
    "mask_args",
    "parse_tool_args",
    "summarize_error",
    "summarize_result",
    "tool_error_content",
    "tool_result_content",
]

_MIN_PHONE_DIGITS = 10


def _mask_value(value: object) -> object:
    if isinstance(value, str):
        if any(character.isalpha() for character in value):
            return value  # identifiers such as slot ids contain letters
        digits = "".join(character for character in value if character.isdigit())
        if len(digits) >= _MIN_PHONE_DIGITS:
            return f"***-***-{digits[-4:]}"
        return value
    if isinstance(value, Mapping):
        return {key: _mask_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_mask_value(item) for item in value]
    return value


def mask_args(args: Mapping[str, object]) -> dict[str, object]:
    """Mask phone-like strings anywhere in the arguments (``tool.call`` event)."""
    return {str(key): _mask_value(value) for key, value in args.items()}


def parse_tool_args(args_json: str) -> dict[str, object]:
    """Decode the provider's argument object; malformed JSON becomes ``{}``."""
    try:
        parsed = json.loads(args_json)
    except ValueError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(key): value for key, value in parsed.items()}


def summarize_result(name: str, result: Mapping[str, Any]) -> str:
    """A short, PII-free description for the ``tool.result`` event."""
    summary = result.get("summary")
    if isinstance(summary, str) and summary.strip():
        return summary.strip()
    slots = result.get("slots")
    if isinstance(slots, list):
        return f"{len(slots)} slots available"
    booking_id = result.get("booking_id")
    if isinstance(booking_id, str) and booking_id:
        return f"booking {booking_id}"
    return f"{name}: ok"


def summarize_error(error: ToolError) -> str:
    """A short, PII-free description of a failed tool call."""
    return error.message.strip() or error.code


def tool_result_content(result: Mapping[str, Any]) -> str:
    """The JSON tool message the LLM receives for a successful call."""
    return json.dumps(result, sort_keys=True, default=str)


def tool_error_content(error: ToolError) -> str:
    """The JSON tool message the LLM receives for a failed call."""
    return json.dumps({"error": {"code": error.code, "message": error.message}}, sort_keys=True)
