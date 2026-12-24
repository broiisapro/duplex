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
``[audio]``      echo cancelling on the server, folded into ``SessionConfig``
``[asr]``        partial cadence and turn cap for the ASR engines
``[llm]``        the local model id and sampling for ``MLXLocalProvider``
``[tts]``        the preset voice and the first-chunk word rules, folded
                 into ``SessionConfig``
===============  ==========================================================

Engine *selection* stays in the environment (``DUPLEX_ASR``,
``DUPLEX_LLM_PROVIDER``); the file only tunes components. ``DUPLEX_CONFIG``
overrides the path, and ``duplex serve --config`` or ``DUPLEX_AGENT_CONFIG``
overlays a second file whose keys win over this one (a tuning run names only
the parameter it is sweeping). Unknown sections or keys fail with the offending
name in the message, and every value is validated by the target dataclass (or
by the explicit checks below for the frozen ``SessionConfig``, which has no
``__post_init__``).

:meth:`AgentFileConfig.fingerprint` is the SHA-256 of the effective values
(base plus overlay), which is what the server reports in ``/api/health`` and
what identifies a tuning point in a run record.

From wave 04 the session workstream owns this file (recorded in its header).
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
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
    "AudioSettings",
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


#: The most audio or silence that may be added at either edge of a turn.
MAX_EDGE_MS: Final = 1000


class ConfigFileError(ValueError):
    """The agent configuration file is missing, malformed or invalid."""


@dataclass(frozen=True, slots=True)
class ASRSettings:
    """ASR tuning shared by the Parakeet and Whisper engines."""

    partial_cadence_ms: int = 300
    max_turn_seconds: float = 15.0
    preroll_ms: int = 300
    tail_pad_ms: int = 300

    def __post_init__(self) -> None:
        if self.partial_cadence_ms <= 0:
            msg = f"partial_cadence_ms must be positive (got {self.partial_cadence_ms})"
            raise ValueError(msg)
        if self.max_turn_seconds <= 0:
            msg = f"max_turn_seconds must be positive (got {self.max_turn_seconds})"
            raise ValueError(msg)
        for name, value in (("preroll_ms", self.preroll_ms), ("tail_pad_ms", self.tail_pad_ms)):
            if not 0 <= value <= MAX_EDGE_MS:
                msg = f"{name} must be in [0, {MAX_EDGE_MS}] (got {value})"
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
    """The preset Kokoro voice and the first-chunk rules (FR-1.8, FR-1.27)."""

    voice: str = DEFAULT_VOICE
    clause_min_words: int = 4
    first_chunk_max_words: int = 12

    def __post_init__(self) -> None:
        if not self.voice.strip():
            msg = "voice must not be empty"
            raise ValueError(msg)
        if self.clause_min_words < 1:
            msg = f"clause_min_words must be at least 1 (got {self.clause_min_words})"
            raise ValueError(msg)
        if self.first_chunk_max_words < self.clause_min_words:
            msg = (
                "first_chunk_max_words must be >= clause_min_words "
                f"(got {self.first_chunk_max_words} < {self.clause_min_words})"
            )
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
class AudioSettings:
    """What the server does to the caller's audio before anything hears it."""

    server_aec: bool = False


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
    audio: AudioSettings = field(default_factory=AudioSettings)
    path: Path = DEFAULT_CONFIG_PATH
    overlay: Path | None = None

    def values(self) -> dict[str, Any]:
        """The effective tunables, grouped by section, as JSON-able data.

        ``session.session_id`` is per-call identity, not configuration, so it is
        deliberately absent: two runs of the same file must fingerprint equal.
        """
        session = self.session
        return {
            "vad": asdict(self.vad),
            "endpointer": asdict(self.endpointer),
            "session": {
                "bargein_decide_ms": session.bargein_decide_ms,
                "bargein_words_after_ms": session.bargein_words_after_ms,
                "backchannel_max_s": session.backchannel_max_s,
                "filler_threshold_ms": session.filler_threshold_ms,
                "clause_min_words": session.clause_min_words,
                "first_chunk_max_words": session.first_chunk_max_words,
                "cancel_budget_ms": session.cancel_budget_ms,
                "pause_budget_ms": session.pause_budget_ms,
                "teardown_budget_ms": session.teardown_budget_ms,
                "playback_lookahead_ms": session.playback_lookahead_ms,
                "chunk_queue_max": session.chunk_queue_max,
                "voice": session.voice,
                "today_iso": session.today_iso,
            },
            "playback": asdict(self.playback),
            "audio": asdict(self.audio),
            "asr": asdict(self.asr),
            "llm": asdict(self.llm),
            "tts": asdict(self.tts),
        }

    def fingerprint(self) -> str:
        """SHA-256 of the effective tunables: one id per tuning point.

        A tuning run changes one value at a time and compares eval runs, so the
        id must describe every effective value (base file plus overlay) and must
        not depend on file formatting, key order or the per-call session id.
        """
        payload = json.dumps(
            self.values(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def summary(self) -> dict[str, Any]:
        """The active configuration for ``GET /api/health`` and the logs."""
        return {
            "path": str(self.path),
            "overlay": str(self.overlay) if self.overlay is not None else None,
            "sha256": self.fingerprint(),
            "values": self.values(),
        }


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
            "bargein_words_after_ms",
            "backchannel_max_s",
            "filler_threshold_ms",
            "cancel_budget_ms",
            "pause_budget_ms",
            "teardown_budget_ms",
            "today_iso",
        }
    ),
    "playback": frozenset({"lookahead_ms", "max_chunks"}),
    "audio": frozenset({"server_aec"}),
    "asr": frozenset({"partial_cadence_ms", "max_turn_seconds", "preroll_ms", "tail_pad_ms"}),
    "llm": frozenset({"model", "max_tokens", "temperature", "top_p"}),
    "tts": frozenset({"voice", "clause_min_words", "first_chunk_max_words"}),
}


def load_agent_config(
    path: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    overlay: Path | None = None,
) -> AgentFileConfig:
    """Load and validate ``config/agent.toml`` (or ``DUPLEX_CONFIG``).

    ``path`` wins over ``DUPLEX_CONFIG``, which wins over the repository's
    committed file. A missing base file is an error: the defaults live in the
    file, not in an implicit fallback, so a deployment can never silently run
    with a different configuration than the one it was given.

    ``overlay`` (``duplex serve --config`` or ``DUPLEX_AGENT_CONFIG``) is a
    second TOML whose keys are merged over the base file, section by section:
    a tuning run can name one parameter and inherit everything else. Unknown
    keys or sections in either file are rejected with that file's path.
    """
    values = os.environ if env is None else env
    resolved = path
    if resolved is None:
        raw = (values.get("DUPLEX_CONFIG") or "").strip()
        resolved = Path(raw) if raw else DEFAULT_CONFIG_PATH
    overlay_path = overlay
    if overlay_path is None:
        raw_overlay = (values.get("DUPLEX_AGENT_CONFIG") or "").strip()
        overlay_path = Path(raw_overlay) if raw_overlay else None

    document = _read_document(resolved)
    if overlay_path is not None:
        document = _merge_documents(
            document,
            _read_document(overlay_path),
            base_path=resolved,
            overlay_path=overlay_path,
        )

    unknown_sections = set(document) - set(_SECTION_KEYS)
    if unknown_sections:
        names = ", ".join(sorted(unknown_sections))
        msg = f"{resolved}: unknown section(s): {names}"
        raise ConfigFileError(msg)

    vad_values = _section(document, "vad", resolved)
    endpointer_values = _section(document, "endpointer", resolved)
    session_values = _section(document, "session", resolved)
    playback_values = _section(document, "playback", resolved)
    audio_values = _section(document, "audio", resolved)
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
            "bargein_words_after_ms": int,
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
    audio = AudioSettings(**_typed_section("audio", audio_values, {"server_aec": bool}, resolved))
    asr = _build_asr(asr_values, resolved)
    llm = _build_llm(llm_values, resolved)
    tts = _build_tts(tts_values, resolved)
    session = _build_session(session_typed, playback, asr, tts, audio, resolved)

    return AgentFileConfig(
        vad=vad,
        endpointer=endpointer,
        session=session,
        asr=asr,
        llm=llm,
        tts=tts,
        playback=playback,
        audio=audio,
        path=resolved,
        overlay=overlay_path,
    )


def _read_document(path: Path) -> dict[str, Any]:
    """Read one TOML configuration file; a missing or invalid file is an error."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        msg = f"agent config file not found: {path}"
        raise ConfigFileError(msg) from exc
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        msg = f"{path}: invalid TOML: {exc}"
        raise ConfigFileError(msg) from exc
    return document


def _merge_documents(
    base: Mapping[str, Any],
    overlay: Mapping[str, Any],
    *,
    base_path: Path,
    overlay_path: Path,
) -> dict[str, Any]:
    """Merge ``overlay`` over ``base`` section by section (overlay keys win)."""
    unknown_sections = set(overlay) - set(_SECTION_KEYS)
    if unknown_sections:
        names = ", ".join(sorted(unknown_sections))
        msg = f"{overlay_path}: unknown section(s): {names}"
        raise ConfigFileError(msg)
    merged: dict[str, Any] = {}
    for name, section in base.items():
        if name in _SECTION_KEYS and not isinstance(section, dict):
            msg = f"{base_path}: [{name}] must be a table"
            raise ConfigFileError(msg)
        merged[name] = dict(section) if isinstance(section, dict) else section
    for name, section in overlay.items():
        if not isinstance(section, dict):
            msg = f"{overlay_path}: [{name}] must be a table"
            raise ConfigFileError(msg)
        unknown = set(section) - _SECTION_KEYS[name]
        if unknown:
            names = ", ".join(sorted(unknown))
            msg = f"{overlay_path}: unknown key(s) in [{name}]: {names}"
            raise ConfigFileError(msg)
        merged.setdefault(name, {}).update(section)
    return merged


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
    if expected is bool:
        if not isinstance(value, bool):
            msg = f"{path}: [{section}] {key} must be true or false (got {value!r})"
            raise ConfigFileError(msg)
        return value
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
        "asr",
        values,
        {
            "partial_cadence_ms": int,
            "max_turn_seconds": float,
            "preroll_ms": int,
            "tail_pad_ms": int,
        },
        path,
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
    typed = _typed_section(
        "tts",
        values,
        {"voice": str, "clause_min_words": int, "first_chunk_max_words": int},
        path,
    )
    try:
        return TTSSettings(**typed)
    except ValueError as exc:
        msg = f"{path}: [tts] {exc}"
        raise ConfigFileError(msg) from exc


def _build_session(
    values: Mapping[str, Any],
    playback: PlaybackSettings,
    asr: ASRSettings,
    tts: TTSSettings,
    audio: AudioSettings,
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
        bargein_words_after_ms=values.get(
            "bargein_words_after_ms", _DEFAULT_SESSION.bargein_words_after_ms
        ),
        backchannel_max_s=values.get("backchannel_max_s", _DEFAULT_SESSION.backchannel_max_s),
        filler_threshold_ms=values.get("filler_threshold_ms", _DEFAULT_SESSION.filler_threshold_ms),
        clause_min_words=tts.clause_min_words,
        first_chunk_max_words=tts.first_chunk_max_words,
        cancel_budget_ms=values.get("cancel_budget_ms", _DEFAULT_SESSION.cancel_budget_ms),
        pause_budget_ms=values.get("pause_budget_ms", _DEFAULT_SESSION.pause_budget_ms),
        teardown_budget_ms=values.get("teardown_budget_ms", _DEFAULT_SESSION.teardown_budget_ms),
        playback_lookahead_ms=playback.lookahead_ms,
        chunk_queue_max=playback.max_chunks,
        preroll_ms=asr.preroll_ms,
        server_aec=audio.server_aec,
        voice=tts.voice,
        today_iso=today_iso or None,
    )
    _validate_session(session, path)
    return session


def _validate_session(session: SessionConfig, path: Path) -> None:
    non_negative = {
        "bargein_words_after_ms": session.bargein_words_after_ms,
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
