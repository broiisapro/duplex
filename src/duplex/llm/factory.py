"""The provider factory: one place that turns settings into an ``LLMProvider``.

Selection by ``DUPLEX_LLM_PROVIDER`` (``mlx`` default, ``openai_compat`` only
when all three remote values are set — otherwise a clear error, ``recorded``
over ``DUPLEX_LLM_FIXTURES``, ``scripted`` for tests). With
``DUPLEX_LLM_RECORD=1`` the chosen provider is wrapped in a
:class:`~duplex.llm.recorded.RecordingProvider` that appends every completed
interaction to ``DUPLEX_LLM_RECORD_PATH`` — or, when only a fixture directory
is configured, to ``<fixtures>/recorded.jsonl``.

Every provider but ``scripted`` looks clinic facts up first
(:class:`~duplex.llm.lookup.LookUpFirst`).

The wrapped and replayed sides share one sampling configuration
(:data:`DEFAULT_SAMPLING`; ``mlx`` is greedy), because the request hash covers
sampling values: record and replay must be constructed identically.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from duplex.core.config import Settings
from duplex.core.protocols import LLMProvider
from duplex.llm.lookup import LookUpFirst
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.llm.openai_compat import OpenAICompatProvider
from duplex.llm.recorded import RecordedProvider, RecordingProvider
from duplex.llm.scripted import ScriptedProvider

__all__ = ["DEFAULT_SAMPLING", "ConfigError", "make_provider"]

#: Sampling values shared by the recorder and the replayer.
DEFAULT_SAMPLING: Final[dict[str, Any]] = {
    "temperature": 0.0,
    "top_p": 0.0,
    "max_tokens": 256,
}


class ConfigError(ValueError):
    """The selected provider's configuration is incomplete or inconsistent."""


def make_provider(
    settings: Settings,
    *,
    env: Mapping[str, str] | None = None,
) -> LLMProvider:
    """Build the provider selected by ``settings`` (never imports MLX eagerly)."""
    values = os.environ if env is None else env
    provider = _build(settings, values)
    if _truthy(values.get("DUPLEX_LLM_RECORD")):
        provider = RecordingProvider(provider, _record_path(values), **DEFAULT_SAMPLING)
    # Outside the recorder, so a replayed call looks the same facts up. A script
    # already says what happens in every turn.
    return provider if settings.llm_provider == "scripted" else LookUpFirst(provider)


def _build(settings: Settings, env: Mapping[str, str]) -> LLMProvider:
    name = settings.llm_provider
    if name == "mlx":
        return MLXLocalProvider(**DEFAULT_SAMPLING)
    if name == "openai_compat":
        return _openai_compat(settings)
    if name == "recorded":
        return RecordedProvider(_fixtures_path(env), **DEFAULT_SAMPLING)
    if name == "scripted":
        return ScriptedProvider([])
    raise ConfigError(f"unsupported DUPLEX_LLM_PROVIDER {settings.llm_provider!r}")


def _openai_compat(settings: Settings) -> LLMProvider:
    missing = []
    if not settings.llm_base_url:
        missing.append("LLM_BASE_URL")
    if settings.llm_api_key is None:
        missing.append("LLM_API_KEY")
    if not settings.llm_model:
        missing.append("LLM_MODEL")
    if missing:
        msg = (
            "DUPLEX_LLM_PROVIDER=openai_compat requires "
            f"{', '.join(missing)} to be set (see .env.example)"
        )
        raise ConfigError(msg)
    return OpenAICompatProvider(
        base_url=settings.llm_base_url or "",
        api_key=settings.llm_api_key or "",
        model=settings.llm_model or "",
        session_header=settings.llm_session_header,
        max_tokens=DEFAULT_SAMPLING["max_tokens"],
        temperature=DEFAULT_SAMPLING["temperature"],
        top_p=DEFAULT_SAMPLING["top_p"],
    )


def _fixtures_path(env: Mapping[str, str]) -> Path:
    raw = (env.get("DUPLEX_LLM_FIXTURES") or "").strip()
    if not raw:
        msg = "DUPLEX_LLM_PROVIDER=recorded requires DUPLEX_LLM_FIXTURES (file or directory)"
        raise ConfigError(msg)
    path = Path(raw)
    if not path.exists():
        msg = f"DUPLEX_LLM_FIXTURES {path} does not exist"
        raise ConfigError(msg)
    return path


def _record_path(env: Mapping[str, str]) -> Path:
    raw = (env.get("DUPLEX_LLM_RECORD_PATH") or "").strip()
    if raw:
        return Path(raw)
    fixtures = (env.get("DUPLEX_LLM_FIXTURES") or "").strip()
    if fixtures:
        path = Path(fixtures)
        return path / "recorded.jsonl" if path.is_dir() else path
    msg = "DUPLEX_LLM_RECORD=1 requires DUPLEX_LLM_RECORD_PATH or DUPLEX_LLM_FIXTURES"
    raise ConfigError(msg)


def _truthy(raw: str | None) -> bool:
    return (raw or "").strip().lower() in {"1", "true", "yes", "on"}
