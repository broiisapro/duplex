"""One shared engine set per process and one pipeline per session (K26, §2).

``load_engines(settings, profile)`` resolves the process-level choice once:
which ASR engine, which LLM provider and whether the real MLX models or the
fake engines are used. The heavy models are loaded here and shared by every
session (``ParakeetASR``/``WhisperASR`` own a ``ModelHost``; ``KokoroTTS`` and
the MLX provider share theirs per model path), while ``build_session`` creates
the per-session objects: a fresh VAD (its recurrent state is per call), the
endpointer over the shared detector, the LLM provider instance (the prompt
cache is per session), the :class:`~duplex.tools.policy.ToolPolicy`, and the
:class:`~duplex.agent.session.AgentSession` itself.

Profiles (interfaces §2):

* ``real``: Silero VAD + Smart Turn + Parakeet (or Whisper via
  ``DUPLEX_ASR``) + Kokoro (warmed up) + the provider from
  :mod:`duplex.llm.factory` + ``ClinicClient``.
* ``fake``: real Silero + Smart Turn (ONNX, CPU — no MLX) + ``FakeASR`` +
  ``FakeTTS`` + the recorded provider when ``DUPLEX_LLM_FIXTURES`` is set,
  else a scripted fallback + ``ClinicClient``.

Component tuning (VAD thresholds, endpointing, budgets, sampling, voice) comes
from ``config/agent.toml`` through :mod:`duplex.agent.settings_file`.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Final, Literal

from duplex.agent.config import SessionConfig
from duplex.agent.ports import Tracer
from duplex.agent.session import AgentSession
from duplex.agent.settings_file import AgentFileConfig, load_agent_config
from duplex.asr.parakeet import ParakeetASR
from duplex.asr.whisper import WhisperASR
from duplex.audio.vad import SileroVAD, _build_session, default_silero_model_path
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
from duplex.core.types import Message
from duplex.llm.factory import make_provider
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.testing.fakes import FakeASR, FakeTTS
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy
from duplex.tts.kokoro_mlx import KokoroTTS
from duplex.turn.endpointer import Endpointer, EndpointerConfig
from duplex.turn.smart_turn import SmartTurn

__all__ = [
    "DEFAULT_WARM_UP_TOKENS",
    "EngineProfile",
    "EngineSet",
    "build_session",
    "load_engines",
]

type EngineProfile = Literal["real", "fake"]

#: The LLM warm-up stops well before the configured completion budget.
DEFAULT_WARM_UP_TOKENS: Final = 8
#: The local model the agent speaks through by default.
DEFAULT_LLM_MODEL: Final = "qwen3-4b"


@dataclass
class EngineSet:
    """The process-wide engines shared by every session (interfaces §2)."""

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


async def load_engines(
    settings: Settings,
    profile: EngineProfile,
    *,
    config: AgentFileConfig | None = None,
    env: Mapping[str, str] | None = None,
) -> EngineSet:
    """Load the process-level engines for ``profile``.

    ``config`` defaults to the validated ``config/agent.toml``;
    ``env`` defaults to ``os.environ`` and is used for the provider selection
    (``DUPLEX_LLM_FIXTURES``, ``DUPLEX_LLM_PROVIDER`` through ``settings``).
    """
    values = os.environ if env is None else env
    file = config if config is not None else load_agent_config(env=values)
    closers: list[Callable[[], Awaitable[None]]] = []

    detector = SmartTurn()
    closers.append(_sync_closer(detector.close))
    onnx_session = _build_session(default_silero_model_path())

    def vad_factory() -> VADEngine:
        return SileroVAD(config=file.vad, session=onnx_session)

    tools = _clinic_client(settings)
    closers.append(tools.aclose)

    asr: StreamingASR
    tts: TTSEngine
    if profile == "real":
        asr = _real_asr(settings, file)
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
    """Build one session over the shared engines (interfaces §2)."""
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


async def _warm_up_llm(settings: Settings, file: AgentFileConfig) -> None:
    """One short local generation, so the first turn is not a cold prefill."""
    provider = MLXLocalProvider(model=file.llm.model, max_tokens=DEFAULT_WARM_UP_TOKENS)
    cancel = CancelToken()
    stream = provider.stream([Message(role="user", content="Hello")], [], cancel)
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


def _clinic_client(settings: Settings) -> ClinicClient:
    today: date | None = None
    if settings.clinic_today:
        today = date.fromisoformat(settings.clinic_today)
    base_url = f"http://127.0.0.1:{settings.ports.clinic}"
    return ClinicClient(base_url, today=today)


def _fixtures(env: Mapping[str, str]) -> bool:
    return bool((env.get("DUPLEX_LLM_FIXTURES") or "").strip())


def _sync_closer(close: Callable[[], None]) -> Callable[[], Awaitable[None]]:
    async def closer() -> None:
        close()

    return closer
