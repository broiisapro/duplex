"""One shared engine set per process and one pipeline per session.

``load_engines(settings, profile)`` resolves the process-level choice once:
which ASR engine, which LLM provider and whether the real MLX models or the
fake engines are used. The heavy models are loaded here and shared by every
session (``ParakeetASR``/``WhisperASR`` own a ``ModelHost``; ``KokoroTTS`` and
the MLX provider share theirs per model path), while ``build_session`` creates
the per-session objects: a fresh VAD (its recurrent state is per call), the
endpointer over the shared detector, the LLM provider instance (the prompt
cache is per session), the :class:`~duplex.tools.policy.ToolPolicy`, and the
:class:`~duplex.agent.session.AgentSession` itself.

Profiles:

* ``real``: Silero VAD + Smart Turn + Parakeet (or Whisper via
  ``DUPLEX_ASR``) + Kokoro (warmed up) + the provider from
  :mod:`duplex.llm.factory` + ``ClinicClient``.
* ``fake``: real Silero + Smart Turn (ONNX, CPU — no MLX) + ``FakeASR`` +
  ``FakeTTS`` + the recorded provider when ``DUPLEX_LLM_FIXTURES`` is set,
  else a scripted fallback + ``ClinicClient``.

Component tuning (VAD thresholds, endpointing, budgets, sampling, voice) comes
from ``config/agent.toml`` through :mod:`duplex.agent.settings_file`.

Eval scripts: a fake-profile set can produce a per-session copy
through :meth:`EngineSet.with_fake_scripts`, which swaps only the ASR (a fresh
``FakeASR`` over that call's scripted turns) and, when one is given, the LLM
(a ``RecordedProvider`` over that call's fixture directory). Everything else —
the process's VAD, end-of-turn detector, TTS and clinic client — stays shared.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from duplex.agent.config import SessionConfig, resolve_today_iso
from duplex.agent.ports import Tracer
from duplex.agent.prompts import fixed_texts, system_prompt
from duplex.agent.session import AgentSession
from duplex.agent.settings_file import AgentFileConfig, load_agent_config
from duplex.asr.parakeet import ParakeetASR
from duplex.asr.whisper import WhisperASR
from duplex.audio.vad import SileroVAD, load_silero_session
from duplex.core.cancel import CancelToken
from duplex.core.clock import Clock
from duplex.core.config import Settings
from duplex.core.protocols import (
    LLMProvider,
    StreamingASR,
    ToolBackend,
    Transport,
    TTSEngine,
    TurnDetector,
    VADEngine,
)
from duplex.core.types import AudioFrame, Message
from duplex.llm.factory import DEFAULT_SAMPLING, make_provider
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.llm.recorded import RecordedProvider
from duplex.testing.fakes import FakeASR, FakeTTS
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy
from duplex.tools.registry import TOOL_SPECS
from duplex.tts.kokoro_mlx import KokoroTTS
from duplex.turn.endpointer import Endpointer, EndpointerConfig
from duplex.turn.smart_turn import SmartTurn

__all__ = [
    "DEFAULT_WARM_UP_TOKENS",
    "EngineProfile",
    "EngineSet",
    "FakeScripts",
    "build_session",
    "load_engines",
]

type EngineProfile = Literal["real", "fake"]

#: The LLM warm-up stops well before the configured completion budget.
DEFAULT_WARM_UP_TOKENS: Final = 8
#: The local model the agent speaks through by default.
DEFAULT_LLM_MODEL: Final = "qwen3-4b"


@dataclass(frozen=True, slots=True)
class FakeScripts:
    """One session's eval script for the fake engine profile.

    ``asr_turns`` become that session's ``FakeASR`` transcripts, one per
    committed caller turn (empty once the script is exhausted).
    ``llm_fixtures_dir`` selects a fixture directory replayed by a
    ``RecordedProvider`` for that session alone; ``None`` keeps the server's
    default fake LLM.
    """

    asr_turns: tuple[str, ...] = ()
    llm_fixtures_dir: str | None = None


@dataclass
class EngineSet:
    """The process-wide engines shared by every session."""

    profile: EngineProfile
    names: Mapping[str, str]
    vad_factory: Callable[[], VADEngine]
    detector: TurnDetector
    asr: StreamingASR
    tts: TTSEngine
    llm_factory: Callable[[], LLMProvider]
    tools: ToolBackend
    endpointer_config: EndpointerConfig
    session_config: SessionConfig
    config: AgentFileConfig = field(default_factory=AgentFileConfig)
    _closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    async def aclose(self) -> None:
        """Close every engine host this set owns (idempotent).

        The MLX model host is process-scoped (``duplex.llm.mlx_local`` shares
        one host per model path), so it is deliberately not closed here: it
        outlives any one engine set.
        """
        while self._closers:
            closer = self._closers.pop()
            await closer()

    def config_summary(self) -> dict[str, Any]:
        """The active agent configuration: paths, effective SHA-256 and values."""
        return self.config.summary()

    def with_fake_scripts(self, scripts: FakeScripts) -> EngineSet:
        """A per-session copy of this fake-profile set with its own eval script.

        The copy shares the command's VAD, end-of-turn detector, TTS and tool
        backend but owns a fresh ``FakeASR`` (so one call's script can never
        reach another) and, when ``llm_fixtures_dir`` is set, a
        ``RecordedProvider`` for that directory. It carries no closers: the
        process's engines are closed exactly once, by the set this came from.
        """
        if self.profile != "fake":
            msg = "eval scripts require the fake engine profile"
            raise ValueError(msg)
        names = dict(self.names)
        llm_factory = self.llm_factory
        if scripts.llm_fixtures_dir:
            source = Path(scripts.llm_fixtures_dir)

            def recorded_factory() -> LLMProvider:
                return RecordedProvider(source, **DEFAULT_SAMPLING)

            llm_factory = recorded_factory
            names["llm"] = "recorded"
        return replace(
            self,
            names=names,
            asr=FakeASR(scripts.asr_turns or ("",)),
            llm_factory=llm_factory,
            _closers=[],
        )


async def load_engines(
    settings: Settings,
    profile: EngineProfile,
    *,
    config: AgentFileConfig | None = None,
    env: Mapping[str, str] | None = None,
    clinic_url: str | None = None,
) -> EngineSet:
    """Load the process-level engines for ``profile``.

    ``config`` defaults to the validated ``config/agent.toml``;
    ``env`` defaults to ``os.environ`` and is used for the provider selection
    (``DUPLEX_LLM_FIXTURES``, ``DUPLEX_LLM_PROVIDER`` through ``settings``).
    ``clinic_url`` overrides the tool backend's base URL (``duplex serve
    --clinic-url``); by default it is the port scheme's clinic.
    """
    values = os.environ if env is None else env
    file = config if config is not None else load_agent_config(env=values)
    closers: list[Callable[[], Awaitable[None]]] = []

    detector = SmartTurn()
    closers.append(_sync_closer(detector.close))
    onnx_session = load_silero_session()

    def vad_factory() -> VADEngine:
        return SileroVAD(config=file.vad, session=onnx_session)

    tools = _clinic_client(settings, clinic_url)
    closers.append(tools.aclose)

    asr: StreamingASR
    tts: TTSEngine
    if profile == "real":
        asr = _real_asr(settings, file)
        await _warm_up_asr(asr)
        tts = KokoroTTS()
        await tts.warm_up()
        closers.append(tts.aclose)
        llm_factory = _real_llm_factory(settings, file, values)
        if settings.llm_provider == "mlx":
            await _warm_up_llm(settings, file)
        names = _real_names(settings, file)
    else:
        asr = FakeASR([])
        tts = FakeTTS()
        llm_factory = _fake_llm_factory(settings, values)
        names = {
            "vad": "silero",
            "eot": "smart-turn-v3.2",
            "asr": "fake",
            "llm": "recorded" if _fixtures(values) else "scripted",
            "tts": "fake",
        }

    return EngineSet(
        profile=profile,
        names=names,
        vad_factory=vad_factory,
        detector=detector,
        asr=asr,
        tts=tts,
        llm_factory=llm_factory,
        tools=tools,
        endpointer_config=file.endpointer,
        session_config=file.session,
        config=file,
        _closers=closers,
    )


def build_session(
    engines: EngineSet,
    transport: Transport,
    *,
    session_id: str,
    clock: Clock,
    tracer: Tracer,
    config: SessionConfig | None = None,
    on_recording_changed: Callable[[bool], None] | None = None,
) -> AgentSession:
    """Build one session over the shared engines."""
    session_config = config if config is not None else engines.session_config
    if session_config.session_id != session_id:
        session_config = replace(session_config, session_id=session_id)
    return AgentSession(
        transport,
        engines.vad_factory(),
        Endpointer(engines.detector, clock, engines.endpointer_config),
        engines.asr,
        engines.llm_factory(),
        engines.tts,
        engines.tools,
        ToolPolicy(),
        clock,
        session_config,
        tracer,
        on_recording_changed=on_recording_changed,
        engines=engines.names,
    )


# -- profile helpers ---------------------------------------------------------


def _real_asr(settings: Settings, file: AgentFileConfig) -> StreamingASR:
    if settings.asr == "parakeet":
        return ParakeetASR(
            partial_cadence_ms=file.asr.partial_cadence_ms,
            max_turn_seconds=file.asr.max_turn_seconds,
            tail_pad_ms=file.asr.tail_pad_ms,
        )
    if settings.asr == "whisper":
        return WhisperASR(
            partial_interval_ms=file.asr.partial_cadence_ms,
            max_turn_seconds=file.asr.max_turn_seconds,
        )
    return FakeASR([])


def _real_llm_factory(
    settings: Settings, file: AgentFileConfig, env: Mapping[str, str]
) -> Callable[[], LLMProvider]:
    def factory() -> LLMProvider:
        if settings.llm_provider == "mlx":
            return MLXLocalProvider(
                model=file.llm.model,
                max_tokens=file.llm.max_tokens,
                temperature=file.llm.temperature,
                top_p=file.llm.top_p,
            )
        return make_provider(settings, env=env)

    return factory


def _fake_llm_factory(settings: Settings, env: Mapping[str, str]) -> Callable[[], LLMProvider]:
    fixtures = _fixtures(env)

    def factory() -> LLMProvider:
        if fixtures:
            recorded = settings.model_copy(update={"llm_provider": "recorded"})
            return make_provider(recorded, env=env)
        scripted = settings.model_copy(update={"llm_provider": "scripted"})
        return make_provider(scripted, env=env)

    return factory


async def _warm_up_asr(asr: StreamingASR) -> None:
    """Transcribe half a second of silence, which loads the model.

    Otherwise the first caller waits for the loading, which took 4.5 s once.
    """
    stream = asr.open("warm-up")
    for index in range(25):
        await stream.push(AudioFrame(np.zeros(320, dtype=np.int16), 16_000, index * 20_000_000))
    await stream.finalize()
    await stream.aclose()


async def _warm_up_llm(settings: Settings, file: AgentFileConfig) -> None:
    """One short local generation, so the first turn is not a cold prefill.

    It has the instructions and the tools of a real call. The model reads them once
    here, and every call goes on from there: the model's host keeps the start that
    calls have in common.
    """
    provider = MLXLocalProvider(model=file.llm.model, max_tokens=DEFAULT_WARM_UP_TOKENS)
    cancel = CancelToken()
    today = resolve_today_iso(settings.clinic_today)
    messages = [
        Message("system", system_prompt(today)),
        # Every call has the greeting here. Without it the start ends in another
        # role than theirs, and no call could use it.
        Message("assistant", fixed_texts("en").disclosure),
        Message("user", "Hello"),
    ]
    stream = provider.stream(messages, list(TOOL_SPECS), cancel)
    async for _event in stream:
        pass


def _real_names(settings: Settings, file: AgentFileConfig) -> dict[str, str]:
    llm = f"mlx:{file.llm.model}" if settings.llm_provider == "mlx" else settings.llm_provider
    return {
        "vad": "silero",
        "eot": "smart-turn-v3.2",
        "asr": settings.asr,
        "llm": llm,
        "tts": "kokoro",
    }


def _clinic_client(settings: Settings, clinic_url: str | None = None) -> ClinicClient:
    today: date | None = None
    if settings.clinic_today:
        today = date.fromisoformat(settings.clinic_today)
    base_url = clinic_url.rstrip("/") if clinic_url else f"http://127.0.0.1:{settings.ports.clinic}"
    return ClinicClient(base_url, today=today)


def _fixtures(env: Mapping[str, str]) -> bool:
    return bool((env.get("DUPLEX_LLM_FIXTURES") or "").strip())


def _sync_closer(close: Callable[[], None]) -> Callable[[], Awaitable[None]]:
    async def closer() -> None:
        close()

    return closer
