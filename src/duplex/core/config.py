"""Typed process settings loaded from the environment (and an optional ``.env``).

Uses pydantic only — no ``pydantic-settings`` dependency. Precedence is: real
environment variables, then values from a ``.env`` file (repository root,
``.env`` by default), then the defaults below. ``LLM_API_KEY`` is held in a
:class:`pydantic.SecretStr`, so it never appears in logs, ``repr`` or
``model_dump`` output.

``Settings.from_env()`` is the entry point for processes; tests pass an
explicit mapping so they never see the developer's real environment.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from duplex.config_ports import MAX_PORT_BASE, Ports, port_base_from_env, resolve_ports

__all__ = [
    "DEFAULT_MODELS_DIR",
    "ASREngineName",
    "LLMProviderName",
    "Settings",
    "load_settings",
]

# ``mlx`` is the local default; the others are the optional alternatives.
type LLMProviderName = Literal["mlx", "openai_compat", "recorded", "scripted"]

#: Accepted ``DUPLEX_LLM_PROVIDER`` values that are no longer canonical.
_DEPRECATED_LLM_PROVIDERS: Mapping[str, LLMProviderName] = {"remote": "openai_compat"}

type ASREngineName = Literal["parakeet", "whisper", "fake"]

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", ""})


def _default_models_dir() -> Path:
    return Path.home() / ".cache" / "duplex" / "models"


DEFAULT_MODELS_DIR: Path = _default_models_dir()


class Settings(BaseModel):
    """Every environment-driven setting in one immutable object.

    Fields mirror ``.env.example`` exactly; derived values (``ports``,
    ``otlp_endpoint``) are properties so the port scheme stays single-sourced
    in :mod:`duplex.config_ports`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    port_base: int | None = None
    """``DUPLEX_PORT_BASE``; ``None`` means the documented default ports."""

    llm_provider: LLMProviderName = "mlx"
    """``DUPLEX_LLM_PROVIDER``: ``mlx``, ``openai_compat``, ``recorded`` or ``scripted``."""

    llm_base_url: str | None = None
    """``LLM_BASE_URL`` for the remote OpenAI-compatible provider."""

    llm_api_key: SecretStr | None = None
    """``LLM_API_KEY``; never logged, and empty means "unset"."""

    llm_model: str | None = None
    """``LLM_MODEL`` for the remote provider."""

    llm_session_header: str | None = None
    """``LLM_SESSION_HEADER``: session-routing header name; ``None`` uses the provider default."""

    asr: ASREngineName = "parakeet"
    """``DUPLEX_ASR``: ``parakeet``, ``whisper`` or ``fake``."""

    clinic_today: str | None = None
    """``CLINIC_TODAY``: ISO date (``YYYY-MM-DD``) pinning the clinic calendar; ``None`` is today."""

    hf_home: Path | None = None
    """``HF_HOME``; ``None`` keeps the default Hugging Face cache location."""

    otel_exporter_otlp_endpoint: str | None = None
    """``OTEL_EXPORTER_OTLP_ENDPOINT``; empty derives the Jaeger endpoint from ports."""

    clinic_admin: bool = False
    """``CLINIC_ADMIN``: enables the clinic's admin/debug endpoints."""

    models_dir: Path = Field(default_factory=_default_models_dir)
    """``DUPLEX_MODELS_DIR``; where ``duplex models pull`` stores and verifies files."""

    @field_validator("port_base")
    @classmethod
    def _validate_port_base(cls, value: int | None) -> int | None:
        if value is not None and (value < 0 or value > MAX_PORT_BASE):
            msg = (
                f"DUPLEX_PORT_BASE must be between 0 and {MAX_PORT_BASE} "
                f"so every derived port stays below 65536 (got {value})"
            )
            raise ValueError(msg)
        return value

    @field_validator("clinic_today")
    @classmethod
    def _validate_clinic_today(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError as exc:
            msg = f"CLINIC_TODAY must be an ISO date (YYYY-MM-DD), got {value!r}"
            raise ValueError(msg) from exc

    @property
    def ports(self) -> Ports:
        """Every local port, resolved for ``port_base`` via ``duplex.config_ports``."""
        return resolve_ports(self.port_base)

    @property
    def otlp_endpoint(self) -> str:
        """The OTLP gRPC endpoint: the override if set, else Jaeger's port from the scheme."""
        if self.otel_exporter_otlp_endpoint:
            return self.otel_exporter_otlp_endpoint
        return f"http://127.0.0.1:{self.ports.otlp_grpc}"

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        dotenv_path: Path | None = None,
    ) -> Settings:
        """Build settings from ``env`` (default: ``os.environ`` plus ``.env``).

        When ``env`` is ``None``, values from ``dotenv_path`` (default
        ``<cwd>/.env``, missing file is fine) are loaded first and real
        environment variables win. When ``env`` is given, only those values
        are used unless ``dotenv_path`` is passed explicitly, in which case
        ``env`` still wins over the file.
        """
        if env is None:
            values: dict[str, str] = dict(_read_dotenv(dotenv_path or Path.cwd() / ".env"))
            values.update(os.environ)
        elif dotenv_path is not None:
            values = {**_read_dotenv(dotenv_path), **env}
        else:
            values = dict(env)

        def clean(name: str) -> str | None:
            raw = values.get(name)
            if raw is None:
                return None
            stripped = raw.strip()
            return stripped or None

        models_dir_raw = clean("DUPLEX_MODELS_DIR")
        return cls.model_validate(
            {
                "port_base": port_base_from_env(values),
                "llm_provider": _resolve_llm_provider(clean("DUPLEX_LLM_PROVIDER")),
                "llm_base_url": clean("LLM_BASE_URL"),
                "llm_api_key": clean("LLM_API_KEY"),
                "llm_model": clean("LLM_MODEL"),
                "llm_session_header": clean("LLM_SESSION_HEADER"),
                "asr": clean("DUPLEX_ASR") or "parakeet",
                "clinic_today": clean("CLINIC_TODAY"),
                "hf_home": clean("HF_HOME"),
                "otel_exporter_otlp_endpoint": clean("OTEL_EXPORTER_OTLP_ENDPOINT"),
                "clinic_admin": _parse_bool(
                    "CLINIC_ADMIN", values.get("CLINIC_ADMIN"), default=False
                ),
                "models_dir": Path(models_dir_raw) if models_dir_raw else _default_models_dir(),
            }
        )


def load_settings(
    env: Mapping[str, str] | None = None, *, dotenv_path: Path | None = None
) -> Settings:
    """Convenience wrapper for :meth:`Settings.from_env`."""
    return Settings.from_env(env, dotenv_path=dotenv_path)


def _resolve_llm_provider(raw: str | None) -> str:
    """Map ``DUPLEX_LLM_PROVIDER`` to its canonical name, warning on aliases.

    The caller validates the result against :data:`LLMProviderName`, so an
    unknown value still fails with a ``ValidationError``.
    """
    value = raw or "mlx"
    canonical = _DEPRECATED_LLM_PROVIDERS.get(value, value)
    if canonical != value:
        warnings.warn(
            f"DUPLEX_LLM_PROVIDER={value!r} is deprecated; use {canonical!r} instead",
            DeprecationWarning,
            stacklevel=3,
        )
    return canonical


def _parse_bool(name: str, raw: str | None, *, default: bool) -> bool:
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    msg = f"{name} must be one of 1/0, true/false, yes/no, on/off (got {raw!r})"
    raise ValueError(msg)


def _read_dotenv(path: Path) -> dict[str, str]:
    """Minimal ``KEY=VALUE`` parser: comments, blank lines, optional quotes.

    No variable interpolation and no ``export`` semantics beyond stripping the
    prefix — enough for `.env.example`, with no new dependency.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    values: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, separator, value = stripped.partition("=")
        key = key.strip()
        if not separator or not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values
