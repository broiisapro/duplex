"""The PRD FR-1.7 path for the scripted provider.

``duplex.testing.fakes.ScriptedProvider`` is the single implementation; this
module only re-exports it so production code and the PRD can refer to the
provider by its ``duplex.llm`` path without a second copy ever existing.
"""

from __future__ import annotations

from duplex.testing.fakes import ScriptedProvider

__all__ = ["ScriptedProvider"]
