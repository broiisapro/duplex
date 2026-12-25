"""The ``clinic`` CLI: help, serve wiring and port resolution."""

from __future__ import annotations

import re

import pytest
import uvicorn
from fastapi import FastAPI
from typer.testing import CliRunner

from clinic import server
from clinic.cli import app

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def test_help_lists_serve() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "serve" in _plain(result.output)


def test_serve_help_lists_seed_host_and_port() -> None:
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0, result.output
    for option in ("--seed", "--host", "--port"):
        assert option in _plain(result.output)


def test_resolve_port_defaults_to_8100(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DUPLEX_PORT_BASE", raising=False)
    assert server.resolve_port() == 8100


def test_resolve_port_follows_the_port_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DUPLEX_PORT_BASE", "13000")
    assert server.resolve_port() == 13100


def test_resolve_port_prefers_an_explicit_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DUPLEX_PORT_BASE", "13000")
    assert server.resolve_port(9999) == 9999


def test_run_serves_the_app_on_the_resolved_port(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    def fake_run(application: FastAPI, **kwargs: object) -> None:
        calls["app"] = application
        calls.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.delenv("DUPLEX_PORT_BASE", raising=False)
    server.run(seed=42, host="127.0.0.1", port=None)

    application = calls["app"]
    assert isinstance(application, FastAPI)
    assert application.state.store.seed == 42
    assert calls["host"] == "127.0.0.1"
    assert calls["port"] == 8100


def test_run_respects_an_explicit_port_and_base(monkeypatch: pytest.MonkeyPatch) -> None:
    ports: list[int] = []

    def fake_run(_application: FastAPI, **kwargs: object) -> None:
        ports.append(int(str(kwargs["port"])))

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setenv("DUPLEX_PORT_BASE", "13000")
    server.run(seed=1)
    server.run(seed=1, port=9999)
    assert ports == [13100, 9999]


def test_no_request_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A clinic question holds the caller's own words, and the log would show them."""
    seen: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda _app, **options: seen.update(options))
    server.run(seed=1)
    assert seen["access_log"] is False
