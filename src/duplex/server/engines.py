"""Engine access for the agent server (wave-04 interfaces.md §2).

The engine factory belongs to the agent workstream: ``duplex.agent.factory``
loads one shared :class:`~duplex.agent.factory.EngineSet` per process and
wires one pipeline per session. This module is the server's single import
point for both, plus the small :class:`EngineSetLike` shape the session
manager needs, so the server never depends on the factory's internals.

Nothing here loads a model at request time: ``load_engines`` is called once by
``duplex serve`` before the API starts, and every session shares its engines.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from duplex.agent.factory import EngineProfile, EngineSet, build_session, load_engines

__all__ = [
    "EngineProfile",
    "EngineSet",
    "EngineSetLike",
    "build_session",
    "load_engines",
]


class EngineSetLike(Protocol):
    """The part of the cross-agent ``EngineSet`` the server needs.

    ``duplex.agent.factory.EngineSet`` satisfies it; tests use small doubles.
    """

    @property
    def profile(self) -> EngineProfile: ...
    @property
    def names(self) -> Mapping[str, str]: ...
    async def aclose(self) -> None: ...
