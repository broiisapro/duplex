"""The validated ``config/agent.toml`` load path."""

from __future__ import annotations

from pathlib import Path

import pytest

from duplex.agent.config import DEFAULT_VOICE
from duplex.agent.settings_file import (
    DEFAULT_CONFIG_PATH,
    AgentFileConfig,
    ConfigFileError,
    load_agent_config,
)

FULL_TOML = """\
[vad]
speech_threshold = 0.6
exit_threshold = 0.4
min_speech_ms = 96
min_silence_ms = 160

[endpointer]
eot_silence_ms = 180
p_complete_threshold = 0.6
max_silence_ms = 1200
max_detector_audio_s = 6.0
pre_roll_ms = 160
silence_only_ms = 650
mode = "silence"

[session]
speculative = true
bargein_decide_ms = 350
backchannel_max_s = 1.0
cancel_budget_ms = 80
teardown_budget_ms = 1500
today_iso = "2026-10-20"

[playback]
lookahead_ms = 180
max_chunks = 3

[audio]
server_aec = true

[asr]
partial_cadence_ms = 250
max_turn_seconds = 12.0

[llm]
model = "qwen3-4b"
max_tokens = 128
temperature = 0.1
top_p = 0.9

[tts]
voice = "af_bella"
clause_min_words = 3
first_chunk_max_words = 9
"""


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "agent.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_committed_file_carries_the_prd_defaults() -> None:
    config: AgentFileConfig = load_agent_config(env={})
    assert config.path == DEFAULT_CONFIG_PATH
    assert (config.vad.speech_threshold, config.vad.exit_threshold) == (0.5, 0.35)
    assert (config.vad.min_speech_ms, config.vad.min_silence_ms) == (120, 200)
    assert config.endpointer.eot_silence_ms == 200
    assert config.endpointer.p_complete_threshold == 0.5
    assert (config.endpointer.eot_recheck_ms, config.endpointer.p_complete_first) == (400, 0.7)
    assert config.endpointer.max_silence_ms == 1500
    assert config.endpointer.max_detector_audio_s == 8.0
    assert config.endpointer.mode == "semantic"
    session = config.session
    assert session.bargein_decide_ms == 600
    assert session.bargein_words_after_ms == 400
    assert session.backchannel_max_s == pytest.approx(1.2)
    assert session.clause_min_words == 4
    assert session.first_chunk_max_words == 12
    assert session.cancel_budget_ms == 100
    assert session.teardown_budget_ms == 2000
    assert session.playback_lookahead_ms == 200
    assert session.chunk_queue_max == 4
    assert session.voice == DEFAULT_VOICE
    assert session.today_iso is None
    assert config.asr.partial_cadence_ms == 300
    assert config.asr.max_turn_seconds == 45.0
    assert config.llm.model == "qwen3-4b"
    assert config.llm.max_tokens == 256
    assert config.llm.temperature == 0.0
    assert config.llm.top_p == 0.0
    assert config.tts.voice == DEFAULT_VOICE
    assert config.tts.clause_min_words == 4
    assert config.tts.first_chunk_max_words == 12
    assert config.overlay is None
    assert config.playback.lookahead_ms == 200
    assert config.playback.max_chunks == 4
    assert config.audio.server_aec is False
    assert config.session.server_aec is False
    assert config.session.speculative is False


def test_every_section_round_trips(tmp_path: Path) -> None:
    config = load_agent_config(write_config(tmp_path, FULL_TOML))
    assert config.vad.speech_threshold == 0.6
    assert config.vad.min_speech_ms == 96
    assert config.endpointer.mode == "silence"
    assert config.endpointer.eot_silence_ms == 180
    assert config.session.bargein_decide_ms == 350
    assert config.session.today_iso == "2026-10-20"
    assert config.session.playback_lookahead_ms == 180
    assert config.session.chunk_queue_max == 3
    assert config.session.voice == "af_bella"
    assert config.session.server_aec is True
    assert config.session.speculative is True
    assert config.playback.lookahead_ms == 180
    assert config.playback.max_chunks == 3
    assert config.asr.partial_cadence_ms == 250
    assert config.asr.max_turn_seconds == 12.0
    assert config.llm.max_tokens == 128
    assert config.llm.temperature == 0.1
    assert config.llm.top_p == 0.9
    assert config.tts.voice == "af_bella"
    assert config.tts.clause_min_words == 3
    assert config.tts.first_chunk_max_words == 9
    assert config.session.clause_min_words == 3
    assert config.session.first_chunk_max_words == 9


def test_duplex_config_overrides_the_default_path(tmp_path: Path) -> None:
    path = write_config(tmp_path, "[session]\nbargein_decide_ms = 275\n")
    config = load_agent_config(env={"DUPLEX_CONFIG": str(path)})
    assert config.path == path
    assert config.session.bargein_decide_ms == 275


def test_explicit_path_wins_over_the_environment(tmp_path: Path) -> None:
    explicit = write_config(tmp_path, "[session]\nbargein_decide_ms = 250\n")
    other = tmp_path / "other.toml"
    other.write_text("[session]\nbargein_decide_ms = 900\n", encoding="utf-8")
    config = load_agent_config(explicit, env={"DUPLEX_CONFIG": str(other)})
    assert config.session.bargein_decide_ms == 250


def test_an_unknown_section_is_named(tmp_path: Path) -> None:
    path = write_config(tmp_path, "[nonsense]\nvalue = 1\n")
    with pytest.raises(ConfigFileError, match="nonsense"):
        load_agent_config(path)


def test_an_unknown_key_is_named_with_its_section(tmp_path: Path) -> None:
    path = write_config(tmp_path, "[session]\nbargein = 100\n")
    with pytest.raises(ConfigFileError, match=r"\[session\].*bargein"):
        load_agent_config(path)


def test_a_wrong_type_names_the_key(tmp_path: Path) -> None:
    path = write_config(tmp_path, '[session]\nbargein_decide_ms = "soon"\n')
    with pytest.raises(ConfigFileError, match="bargein_decide_ms"):
        load_agent_config(path)


def test_a_bool_is_not_an_int(tmp_path: Path) -> None:
    path = write_config(tmp_path, "[playback]\nlookahead_ms = true\n")
    with pytest.raises(ConfigFileError, match="lookahead_ms"):
        load_agent_config(path)


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("[asr]\npartial_cadence_ms = 0\n", "partial_cadence_ms"),
        ("[asr]\nmax_turn_seconds = 0.0\n", "max_turn_seconds"),
        ("[vad]\nspeech_threshold = 1.5\n", "thresholds"),
        ("[endpointer]\np_complete_threshold = 2.0\n", "p_complete_threshold"),
        ("[session]\nbargein_decide_ms = 0\n", "bargein_decide_ms"),
        ("[audio]\nserver_aec = 1\n", "server_aec"),
        ("[session]\nspeculative = 1\n", "speculative"),
        ("[session]\nbargein_words_after_ms = -1\n", "bargein_words_after_ms"),
        ("[session]\ncancel_budget_ms = -5\n", "cancel_budget_ms"),
        ("[playback]\nmax_chunks = 0\n", "max_chunks"),
        ("[llm]\nmax_tokens = 0\n", "max_tokens"),
        ("[llm]\ntemperature = 5\n", "temperature"),
        ('[tts]\nvoice = " "\n', "voice"),
        ("[tts]\nclause_min_words = 0\n", "clause_min_words"),
        ("[tts]\nfirst_chunk_max_words = 2\n", "first_chunk_max_words"),
    ],
)
def test_invalid_values_are_rejected(tmp_path: Path, text: str, key: str) -> None:
    path = write_config(tmp_path, text)
    with pytest.raises(ConfigFileError, match=key):
        load_agent_config(path)


def test_today_iso_must_be_an_iso_date(tmp_path: Path) -> None:
    path = write_config(tmp_path, '[session]\ntoday_iso = "next tuesday"\n')
    with pytest.raises(ConfigFileError, match="today_iso"):
        load_agent_config(path)


def test_a_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigFileError, match="not found"):
        load_agent_config(tmp_path / "absent.toml")


def test_malformed_toml_is_an_error(tmp_path: Path) -> None:
    path = write_config(tmp_path, "[session\nbargein_decide_ms = 1\n")
    with pytest.raises(ConfigFileError, match="TOML"):
        load_agent_config(path)
