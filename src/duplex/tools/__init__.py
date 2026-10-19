"""The agent's tools: the LLM-facing registry, the clinic client and the policy.

``registry`` holds the nine :class:`~duplex.core.types.ToolSpec`s,
``clinic_client`` implements :class:`~duplex.core.protocols.ToolBackend` over
the committed clinic API, and ``policy`` is the confirmation gate plus the
deterministic guardrail classifier the session consults every turn.
"""

__all__: list[str] = []
