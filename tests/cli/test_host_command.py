"""``duplex host``: what keeps it from starting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from duplex.cli import app
from duplex.cli.host import REQUIRED, _host
from duplex.cli.serve import session_manager
from duplex.core.config import Settings

#: The real one; the fixture below puts a stand-in in its place.
HOST = _host


class _Stop(Exception):
    """Ends the host before it connects anywhere."""


ENV = dict.fromkeys(REQUIRED, "https://example.test")


@pytest.fixture(autouse=True)
def never_starts(monkeypatch: pytest.MonkeyPatch, tmp_path: pytest.TempPathFactory) -> None:
    async def fail(*_args: object) -> None:
        pytest.fail("it started")

    monkeypatch.setattr("duplex.cli.host._host", fail)
    monkeypatch.chdir(str(tmp_path))  # no developer's .env
    for name in (*REQUIRED, "DUPLEX_LLM_PROVIDER", "DUPLEX_LLM_RECORD"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("provider", ["openai_compat", "remote", "recorded"])
def test_it_refuses_any_model_but_the_local_one(provider: str) -> None:
    env = {**ENV, "DUPLEX_LLM_PROVIDER": provider}
    result = CliRunner().invoke(app, ["host", "--public"], env=env)
    assert result.exit_code == 2
    assert "local model only" in result.output


@pytest.mark.parametrize("name", REQUIRED)
def test_it_names_a_missing_setting(name: str) -> None:
    result = CliRunner().invoke(app, ["host", "--public"], env={**ENV, name: ""})
    assert result.exit_code == 2
    assert f"not set: {name}" in result.output


def test_it_refuses_to_record_the_model() -> None:
    env = {**ENV, "DUPLEX_LLM_RECORD": "1"}
    result = CliRunner().invoke(app, ["host", "--public"], env=env)
    assert result.exit_code == 2
    assert "DUPLEX_LLM_RECORD" in result.output


async def test_no_words_of_a_public_call_are_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the options the host itself asks for, down to the file a call leaves."""
    asked: dict[str, Any] = {}

    def stop(*_args: object, **options: object) -> None:
        asked.update(options)
        raise _Stop

    monkeypatch.setattr("duplex.cli.serve.session_manager", stop)
    monkeypatch.setattr("duplex.telemetry.otel.setup_tracing", lambda _settings: None)
    with pytest.raises(_Stop):
        await HOST(Settings(), "fake", ENV)

    async with session_manager("host", Settings(), "fake", **asked) as manager:
        trace = manager._tracer_factory("call")
        trace.begin_turn(1, user_text="My name is Dana Whitfield")
        trace.end_turn(1, interrupted=False, agent_text_played="Hello Dana")
        trace.close(session_end_reason="user_hangup")
    text = (tmp_path / "runs" / "call" / "trace.v1.json").read_text()
    assert "user_hangup" in text
    assert "Dana" not in text


def test_it_needs_public() -> None:
    result = CliRunner().invoke(app, ["host"], env=ENV)
    assert result.exit_code == 2
    assert "--public" in result.output
