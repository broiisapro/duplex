"""Every setting of the session does something."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

import duplex
from agent.test_backchannel_session import SCRIPTS, response_underway, speak
from duplex.agent.config import SessionConfig


@pytest.mark.parametrize(
    ("max_s", "frames", "interrupts"),
    [(1.2, 40, False), (0.6, 40, True), (1.2, 70, True), (2.0, 70, False)],
)
async def test_backchannel_max_s_limits_how_long_an_mm_hm_may_be(
    make_harness: Callable[..., Any], max_s: float, frames: int, interrupts: bool
) -> None:
    harness = make_harness(
        transcripts=["hello", "mm hm", "next"],
        scripts=SCRIPTS,
        tts_frame_delay_ms=5.0,
        config=SessionConfig(backchannel_max_s=max_s),
    )
    session = harness.session
    try:
        await harness.start()
        await response_underway(harness)
        await speak(harness, frames)
        await harness.run_until(
            lambda: session.false_pauses + session.bargeins_confirmed == 1, max_steps=60
        )
        assert session.bargeins_confirmed == int(interrupts)
    finally:
        await harness.close()


def test_no_setting_is_only_declared() -> None:
    root = Path(next(iter(duplex.__path__)))
    declared_in = {root / "agent/config.py", root / "agent/settings_file.py"}
    code = "\n".join(p.read_text() for p in sorted(root.rglob("*.py")) if p not in declared_in)
    unused = [f.name for f in fields(SessionConfig) if not re.search(rf"\.{f.name}\b", code)]
    assert unused == []
