"""``duplex host``: what keeps it from starting."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from duplex.cli import app
from duplex.cli.host import REQUIRED

ENV = dict.fromkeys(REQUIRED, "https://example.test")


@pytest.fixture(autouse=True)
def never_starts(monkeypatch: pytest.MonkeyPatch, tmp_path: pytest.TempPathFactory) -> None:
    async def fail(*_args: object) -> None:
        pytest.fail("it started")

    monkeypatch.setattr("duplex.cli.host._host", fail)
    monkeypatch.chdir(str(tmp_path))  # no developer's .env
    for name in (*REQUIRED, "DUPLEX_LLM_PROVIDER"):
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


def test_it_needs_public() -> None:
    result = CliRunner().invoke(app, ["host"], env=ENV)
    assert result.exit_code == 2
    assert "--public" in result.output
