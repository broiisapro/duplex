"""The agent's single TOML configuration file (K26; PRD section 5).

``config/agent.toml`` is the one file a human edits to tune the pipeline. Every
section maps onto an existing typed configuration object:

===============  ==========================================================
section          target
===============  ==========================================================
``[vad]``        :class:`duplex.audio.vad.VADConfig`
``[endpointer]`` :class:`duplex.turn.endpointer.EndpointerConfig`
``[session]``    the turn-taking budgets of
                 :class:`duplex.agent.config.SessionConfig`
``[playback]``   the lookahead and chunk bound folded into ``SessionConfig``
``[asr]``        partial cadence and turn cap for the ASR engines
``[llm]``        the local model id and sampling for ``MLXLocalProvider``
``[tts]``        the preset voice folded into ``SessionConfig``
===============  ==========================================================

Engine *selection* stays in the environment (``DUPLEX_ASR``,
``DUPLEX_LLM_PROVIDER``); the file only tunes components. ``DUPLEX_CONFIG``
overrides the path. Unknown sections or keys fail with the offending name in
the message, and every value is validated by the target dataclass (or by the
explicit checks below for the frozen ``SessionConfig``, which has no
``__post_init__``).

From wave 04 the session workstream owns this file (recorded in its header).
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Final

from duplex.agent.config import DEFAULT_VOICE, SessionConfig
from duplex.audio.vad import VADConfig
from duplex.turn.endpointer import EndpointerConfig

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "ASRSettings",
    "AgentFileConfig",
    "ConfigFileError",
    "LLMSettings",
    "PlaybackSettings",
    "TTSSettings",
    "load_agent_config",
]

#: The committed file, resolved from the repository root.
DEFAULT_CONFIG_PATH: Final[Path] = Path(__file__).resolve().parents[3] / "config" / "agent.toml"
#: The PRD defaults of the frozen ``SessionConfig`` (slots hide class access).
_DEFAULT_SESSION: Final = SessionConfig()


class ConfigFileError(ValueError):
    """The agent configuration file is missing, malformed or invalid."""


@dataclass(frozen=True, slots=True)
class ASRSettings:
    """ASR tuning shared by the Parakeet and Whisper engines."""

    partial_cadence_ms: int = 300
    max_turn_seconds: float = 15.0

    def __post_init__(self) -> None:
        if self.partial_cadence_ms <= 0:
            msg = f"partial_cadence_ms must be positive (got {self.partial_cadence_ms})"
            raise ValueError(msg)
        if self.max_turn_seconds <= 0:
            msg = f"max_turn_seconds must be positive (got {self.max_turn_seconds})"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """The local model id and the sampling the recorder and replayer share."""

    model: str = "qwen3-4b"
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 0.0

    def __post_init__(self) -> None:
        if not self.model.strip():
            msg = "model must not be empty"
            raise ValueError(msg)
        if self.max_tokens < 1:
            msg = f"max_tokens must be at least 1 (got {self.max_tokens})"
            raise ValueError(msg)
        if not 0.0 <= self.temperature <= 2.0:
            msg = f"temperature must be in [0, 2] (got {self.temperature})"
            raise ValueError(msg)
        if not 0.0 <= self.top_p <= 1.0:
            msg = f"top_p must be in [0, 1] (got {self.top_p})"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class TTSSettings:
    """The preset Kokoro voice (never reference audio, FR-1.27)."""

    voice: str = DEFAULT_VOICE

    def __post_init__(self) -> None:
        if not self.voice.strip():
            msg = "voice must not be empty"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class PlaybackSettings:
    """The pacer's lookahead and the LLM-to-TTS chunk bound (PRD section 5)."""

    lookahead_ms: int = 200
    max_chunks: int = 4

    def __post_init__(self) -> None:
        if self.lookahead_ms <= 0:
            msg = f"lookahead_ms must be positive (got {self.lookahead_ms})"
            raise ValueError(msg)
        if self.max_chunks < 1:
            msg = f"max_chunks must be at least 1 (got {self.max_chunks})"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class AgentFileConfig:
    """Every section of ``config/agent.toml`` as typed objects."""

    vad: VADConfig = field(default_factory=VADConfig)
    endpointer: EndpointerConfig = field(default_factory=EndpointerConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    asr: ASRSettings = field(default_factory=ASRSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    tts: TTSSettings = field(default_factory=TTSSettings)
    playback: PlaybackSettings = field(default_factory=PlaybackSettings)
    path: Path = DEFAULT_CONFIG_PATH


_SECTION_KEYS: Final[Mapping[str, frozenset[str]]] = {
    "vad": frozenset({"speech_threshold", "exit_threshold", "min_speech_ms", "min_silence_ms"}),
    "endpointer": frozenset(
        {
            "eot_silence_ms",
            "p_complete_threshold",
            "max_silence_ms",
            "max_detector_audio_s",
            "pre_roll_ms",
            "silence_only_ms",
            "mode",
        }
    ),
    "session": frozenset(
        {
            "bargein_decide_ms",
            "backchannel_max_s",
            "filler_threshold_ms",
            "cancel_budget_ms",
            "pause_budget_ms",
            "teardown_budget_ms",
            "today_iso",
        }
    ),
    "playback": frozenset({"lookahead_ms", "max_chunks"}),
    "asr": frozenset({"partial_cadence_ms", "max_turn_seconds"}),
    "llm": frozenset({"model", "max_tokens", "temperature", "top_p"}),
    "tts": frozenset({"voice"}),
}


def load_agent_config(
    path: Path | None = None, *, env: Mapping[str, str] | None = None
) -> AgentFileConfig:
    """Load and validate ``config/agent.toml`` (or ``DUPLEX_CONFIG``).

    ``path`` wins over ``DUPLEX_CONFIG``, which wins over the repository's
    committed file. A missing file is an error: the defaults live in the file,
    not in an implicit fallback, so a deployment can never silently run with a
    different configuration than the one it was given.
    """
    values = os.environ if env is None else env
    resolved = path
    if resolved is None:
        raw = (values.get("DUPLEX_CONFIG") or "").strip()
        resolved = Path(raw) if raw else DEFAULT_CONFIG_PATH
    try:
        text = resolved.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        msg = f"agent config file not found: {resolved}"
        raise ConfigFileError(msg) from exc
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        msg = f"{resolved}: invalid TOML: {exc}"
        raise ConfigFileError(msg) from exc

    unknown_sections = set(document) - set(_SECTION_KEYS)
    if unknown_sections:
        names = ", ".join(sorted(unknown_sections))
        msg = f"{resolved}: unknown section(s): {names}"
        raise ConfigFileError(msg)

    vad_values = _section(document, "vad", resolved)
    endpointer_values = _section(document, "endpointer", resolved)
    session_values = _section(document, "session", resolved)
    playback_values = _section(document, "playback", resolved)
    asr_values = _section(document, "asr", resolved)
    llm_values = _section(document, "llm", resolved)
    tts_values = _section(document, "tts", resolved)

    try:
        vad = VADConfig(
            **_typed_section(
                "vad",
                vad_values,
                {
                    "min_speech_ms": int,
                    "min_silence_ms": int,
                    "speech_threshold": float,
                    "exit_threshold": float,
                },
                resolved,
            )
        )
    except ValueError as exc:
        msg = f"{resolved}: [vad] {exc}"
        raise ConfigFileError(msg) from exc
    try:
        endpointer = EndpointerConfig(
            **_typed_section(
                "endpointer",
                endpointer_values,
                {
                    "eot_silence_ms": int,
                    "p_complete_threshold": float,
                    "max_silence_ms": int,
                    "max_detector_audio_s": float,
                    "pre_roll_ms": int,
                    "silence_only_ms": int,
                    "mode": str,
                },
                resolved,
            )
        )
    except ValueError as exc:
        msg = f"{resolved}: [endpointer] {exc}"
        raise ConfigFileError(msg) from exc

    session_typed = _typed_section(
        "session",
        session_values,
        {
            "bargein_decide_ms": int,
            "backchannel_max_s": float,
            "filler_threshold_ms": int,
            "cancel_budget_ms": int,
            "pause_budget_ms": int,
            "teardown_budget_ms": int,
            "today_iso": str,
        },
        resolved,
    )
    playback = _build_playback(playback_values, resolved)
    asr = _build_asr(asr_values, resolved)
    llm = _build_llm(llm_values, resolved)
    tts = _build_tts(tts_values, resolved)
    session = _build_session(session_typed, playback, tts, resolved)

    return AgentFileConfig(
        vad=vad,
        endpointer=endpointer,
        session=session,
        asr=asr,
        llm=llm,
        tts=tts,
        playback=playback,
        path=resolved,
    )


def _section(document: Mapping[str, Any], name: str, path: Path) -> Mapping[str, Any]:
    raw = document.get(name, {})
    if not isinstance(raw, dict):
        msg = f"{path}: [{name}] must be a table"
        raise ConfigFileError(msg)
    unknown = set(raw) - _SECTION_KEYS[name]
    if unknown:
        names = ", ".join(sorted(unknown))
        msg = f"{path}: unknown key(s) in [{name}]: {names}"
        raise ConfigFileError(msg)
    return raw


def _typed_section(
    section: str,
    values: Mapping[str, Any],
    types: Mapping[str, type],
    path: Path,
) -> dict[str, Any]:
    typed: dict[str, Any] = {}
    for key, value in values.items():
        expected = types.get(key)
        if expected is None:  # pragma: no cover - _section already rejects it
            msg = f"{path}: unknown key in [{section}]: {key}"
            raise ConfigFileError(msg)
        typed[key] = _coerce(section, key, value, expected, path)
    return typed


def _coerce(section: str, key: str, value: Any, expected: type, path: Path) -> Any:
    if expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            msg = f"{path}: [{section}] {key} must be an integer (got {value!r})"
            raise ConfigFileError(msg)
        return value
    if expected is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            msg = f"{path}: [{section}] {key} must be a number (got {value!r})"
            raise ConfigFileError(msg)
        return float(value)
    if expected is str:
        if not isinstance(value, str):
            msg = f"{path}: [{section}] {key} must be a string (got {value!r})"
            raise ConfigFileError(msg)
        return value
    raise AssertionError(f"unhandled type for {section}.{key}")  # pragma: no cover


def _build_playback(values: Mapping[str, Any], path: Path) -> PlaybackSettings:
    typed = _typed_section("playback", values, {"lookahead_ms": int, "max_chunks": int}, path)
    try:
        return PlaybackSettings(**typed)
    except ValueError as exc:
        msg = f"{path}: [playback] {exc}"
        raise ConfigFileError(msg) from exc


def _build_asr(values: Mapping[str, Any], path: Path) -> ASRSettings:
    typed = _typed_section(
        "asr", values, {"partial_cadence_ms": int, "max_turn_seconds": float}, path
    )
    try:
        return ASRSettings(**typed)
    except ValueError as exc:
        msg = f"{path}: [asr] {exc}"
        raise ConfigFileError(msg) from exc


def _build_llm(values: Mapping[str, Any], path: Path) -> LLMSettings:
    typed = _typed_section(
        "llm",
        values,
        {"model": str, "max_tokens": int, "temperature": float, "top_p": float},
        path,
    )
    try:
        return LLMSettings(**typed)
    except ValueError as exc:
        msg = f"{path}: [llm] {exc}"
        raise ConfigFileError(msg) from exc


def _build_tts(values: Mapping[str, Any], path: Path) -> TTSSettings:
    typed = _typed_section("tts", values, {"voice": str}, path)
    try:
        return TTSSettings(**typed)
    except ValueError as exc:
        msg = f"{path}: [tts] {exc}"
        raise ConfigFileError(msg) from exc


def _build_session(
    values: Mapping[str, Any],
    playback: PlaybackSettings,
    tts: TTSSettings,
    path: Path,
) -> SessionConfig:
    today_iso = values.get("today_iso")
    if today_iso:
        try:
            date.fromisoformat(today_iso)
        except ValueError as exc:
            msg = f"{path}: [session] today_iso must be an ISO date (got {today_iso!r})"
            raise ConfigFileError(msg) from exc
    session = SessionConfig(
        bargein_decide_ms=values.get("bargein_decide_ms", _DEFAULT_SESSION.bargein_decide_ms),
        backchannel_max_s=values.get("backchannel_max_s", _DEFAULT_SESSION.backchannel_max_s),
        filler_threshold_ms=values.get("filler_threshold_ms", _DEFAULT_SESSION.filler_threshold_ms),
        cancel_budget_ms=values.get("cancel_budget_ms", _DEFAULT_SESSION.cancel_budget_ms),
        pause_budget_ms=values.get("pause_budget_ms", _DEFAULT_SESSION.pause_budget_ms),
        teardown_budget_ms=values.get("teardown_budget_ms", _DEFAULT_SESSION.teardown_budget_ms),
        playback_lookahead_ms=playback.lookahead_ms,
        chunk_queue_max=playback.max_chunks,
        voice=tts.voice,
        today_iso=today_iso or None,
    )
    _validate_session(session, path)
    return session


def _validate_session(session: SessionConfig, path: Path) -> None:
    non_negative = {
        "filler_threshold_ms": session.filler_threshold_ms,
        "pause_budget_ms": session.pause_budget_ms,
    }
    positive: dict[str, float] = {
        "bargein_decide_ms": session.bargein_decide_ms,
        "backchannel_max_s": session.backchannel_max_s,
        "cancel_budget_ms": session.cancel_budget_ms,
        "teardown_budget_ms": session.teardown_budget_ms,
    }
    for name, non_negative_value in non_negative.items():
        if non_negative_value < 0:
            msg = f"{path}: [session] {name} must be non-negative (got {non_negative_value})"
            raise ConfigFileError(msg)
    for name, positive_value in positive.items():
        if positive_value <= 0:
            msg = f"{path}: [session] {name} must be positive (got {positive_value})"
            raise ConfigFileError(msg)
