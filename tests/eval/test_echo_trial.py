"""Trial, not for merging: the echo scenario with a scripted model."""

from __future__ import annotations

import collections
import socket
from pathlib import Path

import pytest

from duplex.core.types import Done, TextDelta
from duplex.testing.fakes import ScriptedProvider
from duplex_eval.runner import DEFAULT_EXPORT_DIR, RunOptions, run_suite
from duplex_eval.synth import CallerSynth


def _model() -> ScriptedProvider:
    text = "That's an Initial Assessment on Tuesday at 2 PM. Shall I book it?"
    return ScriptedProvider([[TextDelta(text=text), Done(usage={}, finish_reason="stop")]] * 8)


@pytest.mark.parametrize("attempt", range(3))
@pytest.mark.parametrize("slowdown", [1.0, 4.0])
@pytest.mark.parametrize("aec", ["false", "true"])
async def test_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aec: str, slowdown: float, attempt: int
) -> None:
    config = tmp_path / "agent.toml"
    config.write_text(f"[audio]\nserver_aec = {aec}\n")
    monkeypatch.setenv("DUPLEX_AGENT_CONFIG", str(config))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    result = await run_suite(
        RunOptions(
            suite="ci",
            only=("echo_leak_booking_flow",),
            engines="fake",
            llm="mlx",
            transport="loopback",
            slowdown=slowdown,
            timeout_s=60,
            out=tmp_path / "out",
            clinic_url=f"http://127.0.0.1:{port}",
        ),
        synth=CallerSynth(None, tmp_path / "synth", export_dir=DEFAULT_EXPORT_DIR),
        live_llm_factory=_model,
    )
    call = result.records[0]
    events = [e.get("event") or e.get("payload") or e for e in call.events]
    states = collections.Counter(e["state"] for e in events if e.get("type") == "agent.state")
    said = [e["text"][:40] for e in events if e.get("type") in ("transcript.final", "agent.text")]
    print(
        f"TRIAL aec={aec} slower={slowdown:g} #{attempt}: {call.ended_reason} "
        f"paused={states['paused']} cut={states['interrupted']} said={said}"
    )
