"""Agent config overlays, effective values and health reporting (issue #175).

A tuning run names one parameter in a small TOML overlay; the committed file
supplies everything else. The effective values and their SHA-256 are what the
server prints at start and reports in ``GET /api/health`` (and what a run
record should carry), so two runs can be compared by exactly what they used.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, cast

import httpx
import pytest
from fastapi.testclient import TestClient

from duplex.agent.config import SessionConfig
from duplex.agent.settings_file import (
    DEFAULT_CONFIG_PATH,
    ConfigFileError,
    load_agent_config,
)
from duplex.core.config import Settings
from duplex.core.types import Done, TextDelta
from duplex.server.app import create_app
from duplex.server.session_manager import SessionManager

OVERLAY = "[session]\nbargein_decide_ms = 275\n"


def write_toml(tmp_path: Path, text: str, name: str = "overlay.toml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_an_overlay_changes_only_the_keys_it_names(tmp_path: Path) -> None:
    base = load_agent_config(env={})
    overlay = write_toml(tmp_path, OVERLAY)

    tuned = load_agent_config(env={}, overlay=overlay)

    assert tuned.path == DEFAULT_CONFIG_PATH
    assert tuned.overlay == overlay
    assert tuned.session.bargein_decide_ms == 275
    assert tuned.session.cancel_budget_ms == base.session.cancel_budget_ms
    assert tuned.endpointer == base.endpointer
    assert tuned.vad == base.vad
    assert tuned.tts == base.tts
    assert tuned.fingerprint() != base.fingerprint()


def test_duplex_agent_config_is_an_overlay_on_the_committed_file(tmp_path: Path) -> None:
    overlay = write_toml(tmp_path, "[playback]\nlookahead_ms = 160\n")
    config = load_agent_config(env={"DUPLEX_AGENT_CONFIG": str(overlay)})
    assert config.overlay == overlay
    assert config.playback.lookahead_ms == 160
    assert config.session.playback_lookahead_ms == 160
    assert config.session.bargein_decide_ms == 600  # still the committed value


def test_an_explicit_overlay_wins_over_the_environment(tmp_path: Path) -> None:
    explicit = write_toml(tmp_path, "[session]\nbargein_decide_ms = 250\n", "a.toml")
    other = write_toml(tmp_path, "[session]\nbargein_decide_ms = 900\n", "b.toml")
    config = load_agent_config(
        env={"DUPLEX_AGENT_CONFIG": str(other)},
        overlay=explicit,
    )
    assert config.overlay == explicit
    assert config.session.bargein_decide_ms == 250


def test_a_missing_overlay_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigFileError, match="not found"):
        load_agent_config(env={}, overlay=tmp_path / "absent.toml")


def test_an_unknown_overlay_key_names_the_overlay_path(tmp_path: Path) -> None:
    overlay = write_toml(tmp_path, "[session]\nbargein = 100\n")
    with pytest.raises(ConfigFileError) as excinfo:
        load_agent_config(env={}, overlay=overlay)
    text = str(excinfo.value)
    assert str(overlay) in text
    assert "bargein" in text


def test_an_unknown_overlay_section_is_rejected(tmp_path: Path) -> None:
    overlay = write_toml(tmp_path, "[nonsense]\nvalue = 1\n")
    with pytest.raises(ConfigFileError, match="nonsense"):
        load_agent_config(env={}, overlay=overlay)


def test_a_non_table_overlay_section_is_rejected(tmp_path: Path) -> None:
    overlay = write_toml(tmp_path, "session = 3\n")
    with pytest.raises(ConfigFileError, match="must be a table"):
        load_agent_config(env={}, overlay=overlay)


def test_a_non_table_base_section_is_rejected_with_an_overlay(tmp_path: Path) -> None:
    base = write_toml(tmp_path, "vad = 3\n", "base.toml")
    overlay = write_toml(tmp_path, "[session]\nbargein_decide_ms = 300\n")
    with pytest.raises(ConfigFileError, match="must be a table"):
        load_agent_config(base, env={}, overlay=overlay)


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("[tts]\nclause_min_words = 0\n", "clause_min_words"),
        ("[tts]\nfirst_chunk_max_words = 2\n", "first_chunk_max_words"),
        ("[session]\nbargein_decide_ms = -1\n", "bargein_decide_ms"),
        ("[playback]\nlookahead_ms = 0\n", "lookahead_ms"),
        ("[asr]\npartial_cadence_ms = 0\n", "partial_cadence_ms"),
        ("[vad]\nexit_threshold = 0.9\nspeech_threshold = 0.5\n", "thresholds"),
        ("[endpointer]\np_complete_threshold = 1.5\n", "p_complete_threshold"),
    ],
)
def test_out_of_range_overlay_values_fail_at_load(tmp_path: Path, text: str, key: str) -> None:
    overlay = write_toml(tmp_path, text)
    with pytest.raises(ConfigFileError, match=key):
        load_agent_config(env={}, overlay=overlay)


def test_the_fingerprint_is_stable_and_ignores_the_session_id() -> None:
    first = load_agent_config(env={})
    second = load_agent_config(env={})
    assert first.session.session_id != second.session.session_id
    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 64
    assert "session_id" not in first.values()["session"]


def test_a_changed_tunable_changes_the_fingerprint(tmp_path: Path) -> None:
    base = load_agent_config(env={})
    paths = [
        "[session]\nbargein_decide_ms = 350\n",
        "[endpointer]\neot_silence_ms = 180\n",
        "[vad]\nspeech_threshold = 0.55\n",
        "[tts]\nclause_min_words = 3\n",
    ]
    prints = {base.fingerprint()}
    for index, text in enumerate(paths):
        overlay = write_toml(tmp_path, text, f"o{index}.toml")
        prints.add(load_agent_config(env={}, overlay=overlay).fingerprint())
    assert len(prints) == len(paths) + 1


def test_effective_values_expose_every_documented_tunable() -> None:
    values = load_agent_config(env={}).values()
    assert values["vad"] == {
        "speech_threshold": 0.5,
        "exit_threshold": 0.35,
        "min_speech_ms": 120,
        "min_silence_ms": 200,
    }
    assert values["endpointer"]["eot_silence_ms"] == 200
    assert values["endpointer"]["p_complete_threshold"] == 0.5
    assert values["endpointer"]["max_silence_ms"] == 1500
    assert values["session"]["bargein_decide_ms"] == 600
    assert values["session"]["bargein_words_after_ms"] == 400
    assert values["session"]["backchannel_max_s"] == pytest.approx(1.2)
    assert values["playback"] == {"lookahead_ms": 200, "max_chunks": 4}
    assert values["audio"] == {"server_aec": False}
    assert values["asr"] == {
        "partial_cadence_ms": 300,
        "max_turn_seconds": 45.0,
        "preroll_ms": 300,
        "tail_pad_ms": 300,
    }
    assert values["tts"] == {
        "voice": "af_heart",
        "clause_min_words": 4,
        "first_chunk_max_words": 12,
    }


class _Stats:
    active = 0

    def as_dict(self) -> dict[str, int]:
        return {"active": 0, "capacity": 8, "total": 0}


class _Runtime:
    def health(self, *, sessions_active: int) -> dict[str, float | int]:
        return {"rss_mb": 0.0, "loop_lag_p99_ms": 0.0, "sessions_active": sessions_active}


class _Engines:
    profile = "fake"
    names: ClassVar[dict[str, str]] = {"vad": "silero"}

    def __init__(self, summary: dict[str, Any]) -> None:
        self._summary = summary

    def config_summary(self) -> dict[str, Any]:
        return self._summary


class _Manager:
    def __init__(self, engines: Any) -> None:
        self.engines = engines
        self.runtime = _Runtime()

    def stats(self) -> _Stats:
        return _Stats()

    async def aclose(self) -> None:  # pragma: no cover - lifespan is not run
        return None


def manager_for(engines: Any) -> SessionManager:
    """A typing-level cast: the routes only use ``engines``, ``stats``, ``aclose``."""
    return cast("SessionManager", _Manager(engines))


async def test_health_reports_the_active_config(tmp_path: Path) -> None:
    overlay = write_toml(tmp_path, OVERLAY)
    config = load_agent_config(env={}, overlay=overlay)
    app = create_app(
        manager_for(_Engines(config.summary())),
        Settings(port_base=16_000),
        model_status=lambda engines, settings: {"silero": "loaded"},
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        response = await client.get("/api/health")

    body = response.json()
    assert response.status_code == 200
    assert body["config"]["sha256"] == config.fingerprint()
    assert body["config"]["overlay"] == str(overlay)
    assert body["config"]["values"]["session"]["bargein_decide_ms"] == 275


def test_health_omits_the_config_for_engine_doubles() -> None:
    class _BareEngines:
        profile = "fake"
        names: ClassVar[dict[str, str]] = {"vad": "silero"}

    app = create_app(
        manager_for(_BareEngines()),
        Settings(port_base=16_000),
        model_status=lambda engines, settings: {"silero": "loaded"},
    )
    with TestClient(app) as client:
        body = client.get("/api/health").json()
    assert body["config"] is None


async def test_the_session_uses_the_configured_first_chunk_rules(
    make_harness: Callable[..., Any],
) -> None:
    config = SessionConfig(
        today_iso="2026-10-20",
        session_id="tuned",
        clause_min_words=1,
        first_chunk_max_words=2,
    )
    harness = make_harness(
        transcripts=["hello"],
        scripts=[[TextDelta("one two three four five."), Done({}, "stop")]],
        config=config,
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(
        lambda: len([e for e in harness.events_of("agent.text") if e.turn_id == 1]) >= 2
    )
    chunks = [event.text for event in harness.events_of("agent.text") if event.turn_id == 1]
    assert chunks == ["one two", "three four five."]
    await harness.close()
