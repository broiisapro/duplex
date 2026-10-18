"""``duplex-eval roundtrip``: text -> TTS -> ASR -> text sanity check.

Implemented in Epic 04 (real engines and tuning). The command is registered
now so the CLI surface is frozen; the body stays a stub.
"""

from __future__ import annotations

from duplex.cli.stub import stub


def roundtrip_command() -> None:
    """Run text through caller TTS and back through the agent's ASR."""
    stub("roundtrip", "04")
