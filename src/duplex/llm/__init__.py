"""The LLM providers behind the frozen :class:`duplex.core.protocols.LLMProvider`.

``toolcall_parse`` turns Qwen3's ``<tool_call>`` tags into the shared event
types, ``recorded`` replays committed JSONL fixtures (with a record mode),
``scripted`` re-exports the deterministic test double, ``mlx_local`` runs the
local Qwen3 model and ``openai_compat`` talks to the optional remote endpoint.
"""

__all__: list[str] = []
