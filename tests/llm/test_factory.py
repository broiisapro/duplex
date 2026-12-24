"""``make_provider``: every branch, with no model load and no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.config import Settings
from duplex.core.protocols import LLMProvider
from duplex.llm.factory import DEFAULT_SAMPLING, ConfigError, make_provider
from duplex.llm.lookup import LookUpFirst
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.llm.openai_compat import OpenAICompatProvider
from duplex.llm.recorded import RecordedProvider, RecordingProvider
from duplex.llm.scripted import ScriptedProvider
from duplex.testing.fixtures import drain


def settings(**overrides: str) -> Settings:
    return Settings.from_env(overrides)


def behind_the_lookup(provider: LLMProvider) -> LLMProvider:
    """The provider itself; every one but ``scripted`` looks clinic facts up first."""
    assert isinstance(provider, LookUpFirst)
    return provider.provider


def test_default_is_the_local_mlx_provider() -> None:
    provider = behind_the_lookup(make_provider(settings()))
    assert isinstance(provider, MLXLocalProvider)
    assert provider.name == "mlx"


def test_openai_compat_needs_all_three_values() -> None:
    with pytest.raises(ConfigError) as excinfo:
        make_provider(settings(DUPLEX_LLM_PROVIDER="openai_compat"))
    assert "LLM_BASE_URL" in str(excinfo.value)
    assert "LLM_API_KEY" in str(excinfo.value)
    assert "LLM_MODEL" in str(excinfo.value)


def test_openai_compat_builds_with_all_three_values() -> None:
    provider = behind_the_lookup(
        make_provider(
            settings(
                DUPLEX_LLM_PROVIDER="openai_compat",
                LLM_BASE_URL="https://provider.invalid/v1",
                LLM_API_KEY="sk-test",
                LLM_MODEL="some-model",
                LLM_SESSION_HEADER="x-session",
            )
        )
    )
    assert isinstance(provider, OpenAICompatProvider)
    assert provider.name == "openai_compat"
    assert provider.model == "some-model"
    assert provider.base_url == "https://provider.invalid/v1"
    assert provider.session_id


def test_recorded_requires_a_fixtures_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        make_provider(settings(DUPLEX_LLM_PROVIDER="recorded"), env={})
    assert "DUPLEX_LLM_FIXTURES" in str(excinfo.value)

    with pytest.raises(ConfigError) as excinfo:
        make_provider(
            settings(DUPLEX_LLM_PROVIDER="recorded"),
            env={"DUPLEX_LLM_FIXTURES": str(tmp_path / "missing")},
        )
    assert "does not exist" in str(excinfo.value)


def test_recorded_builds_over_a_file_or_directory(tmp_path: Path) -> None:
    directory = tmp_path / "fixtures"
    directory.mkdir()
    (directory / "one.jsonl").write_text(
        json.dumps(
            {
                "request_hash": "0" * 64,
                "events": [{"type": "done", "usage": {}, "finish_reason": "stop"}],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    provider = behind_the_lookup(
        make_provider(
            settings(DUPLEX_LLM_PROVIDER="recorded"),
            env={"DUPLEX_LLM_FIXTURES": str(directory)},
        )
    )
    assert isinstance(provider, RecordedProvider)
    assert provider.source == directory


def test_scripted_provider_is_built_for_tests() -> None:
    provider = make_provider(settings(DUPLEX_LLM_PROVIDER="scripted"))
    assert isinstance(provider, ScriptedProvider)
    assert provider.name == "scripted"


async def test_record_mode_wraps_the_provider_and_appends(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    provider = make_provider(
        settings(DUPLEX_LLM_PROVIDER="scripted"),
        env={"DUPLEX_LLM_RECORD": "1", "DUPLEX_LLM_RECORD_PATH": str(out)},
    )
    assert isinstance(provider, RecordingProvider)
    assert provider.out_path == out
    events: list[object] = []
    await drain(provider.stream([], [], CancelToken()), events)
    assert out.exists()
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1


async def test_record_mode_prefers_the_fixture_directory(tmp_path: Path) -> None:
    directory = tmp_path / "fixtures"
    directory.mkdir()
    provider = make_provider(
        settings(DUPLEX_LLM_PROVIDER="scripted"),
        env={"DUPLEX_LLM_RECORD": "yes", "DUPLEX_LLM_FIXTURES": str(directory)},
    )
    assert isinstance(provider, RecordingProvider)
    assert provider.out_path == directory / "recorded.jsonl"


def test_the_recorder_sits_behind_the_lookup(tmp_path: Path) -> None:
    """A lookup is not the model's answer, so it is never recorded."""
    provider = make_provider(
        settings(),
        env={"DUPLEX_LLM_RECORD": "1", "DUPLEX_LLM_RECORD_PATH": str(tmp_path / "r.jsonl")},
    )
    assert isinstance(behind_the_lookup(provider), RecordingProvider)


def test_record_mode_without_a_path_is_a_clear_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        make_provider(
            settings(DUPLEX_LLM_PROVIDER="scripted"),
            env={"DUPLEX_LLM_RECORD": "1"},
        )
    assert "DUPLEX_LLM_RECORD_PATH" in str(excinfo.value)


def test_record_mode_off_leaves_the_provider_unwrapped(tmp_path: Path) -> None:
    provider = make_provider(
        settings(DUPLEX_LLM_PROVIDER="scripted"),
        env={"DUPLEX_LLM_RECORD": "0", "DUPLEX_LLM_RECORD_PATH": str(tmp_path / "r.jsonl")},
    )
    assert isinstance(provider, ScriptedProvider)


def test_default_sampling_is_deterministic_and_shared() -> None:
    assert DEFAULT_SAMPLING == {"temperature": 0.0, "top_p": 0.0, "max_tokens": 256}


async def test_record_and_replay_of_a_scripted_run_round_trips(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    recorder = make_provider(
        settings(DUPLEX_LLM_PROVIDER="scripted"),
        env={"DUPLEX_LLM_RECORD": "1", "DUPLEX_LLM_RECORD_PATH": str(out)},
    )
    events: list[object] = []
    await drain(recorder.stream([], [], CancelToken()), events)

    replayed = make_provider(
        settings(DUPLEX_LLM_PROVIDER="recorded"),
        env={"DUPLEX_LLM_FIXTURES": str(out)},
    )
    assert isinstance(behind_the_lookup(replayed), RecordedProvider)
    replayed_events: list[object] = []
    await drain(replayed.stream([], [], CancelToken()), replayed_events)
    assert replayed_events == events
