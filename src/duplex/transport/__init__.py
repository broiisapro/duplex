"""Transports between the agent and a caller.

``LoopbackTransport`` is the in-process transport (tests, evals without
WebRTC); ``livekit_rt.LiveKitTransport`` is the WebRTC one. Both implement
:class:`duplex.core.protocols.Transport` exactly.
"""

from __future__ import annotations

from duplex.transport.loopback import LoopbackCallerEnd, LoopbackTransport, loopback_pair

__all__ = ["LoopbackCallerEnd", "LoopbackTransport", "loopback_pair"]
