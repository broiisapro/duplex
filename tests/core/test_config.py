"""Settings: defaults, env parsing, secret handling, dotenv precedence."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from duplex.core.config import DEFAULT_MODELS_DIR, Settings


def test_empty_environment_yields_documented_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.port_base is None
    assert settings.llm_provider == "mlx"
    assert settings.llm_base_url is None
    assert settings.llm_api_key is None
    assert settings.llm_model is None
    assert settings.hf_home is None
    assert settings.otel_exporter_otlp_endpoint is None
    assert settings.clinic_admin is False
    assert settings.models_dir == DEFAULT_MODELS_DIR
    assert settings.models_dir == Path.home() / ".cache" / "duplex" / "models"
    assert settings.ports.agent == 8080
    assert settings.ports.clinic == 8100
    assert settings.ports.web == 5173
    assert settings.otlp_endpoint == "http://127.0.0.1:4317"


def test_reads_every_documented_variable() -> None:
    settings = Settings.from_env(
        {
            "DUPLEX_PORT_BASE": "10000",
            "DUPLEX_LLM_PROVIDER": "remote",
            "LLM_BASE_URL": "https://example.invalid/v1",
            "LLM_API_KEY": "sk-test",
            "LLM_MODEL": "some-model",
            "HF_HOME": "/tmp/hf",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9999",
            "CLINIC_ADMIN": "1",
            "DUPLEX_MODELS_DIR": "/tmp/duplex-models",
        }
    )
    assert settings.port_base == 10000
    assert settings.llm_provider == "remote"
    assert settings.llm_base_url == "https://example.invalid/v1"
    assert settings.llm_model == "some-model"
    assert settings.hf_home == Path("/tmp/hf")
    assert settings.clinic_admin is True
    assert settings.models_dir == Path("/tmp/duplex-models")
    assert settings.ports.agent == 10080
    assert settings.ports.otlp_grpc == 10317
    assert settings.otlp_endpoint == "http://127.0.0.1:9999"
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "sk-test"


def test_empty_strings_mean_unset() -> None:
    settings = Settings.from_env(
        {
            "DUPLEX_PORT_BASE": " ",
            "DUPLEX_LLM_PROVIDER": "",
            "LLM_BASE_URL": "  ",
            "LLM_API_KEY": "",
            "LLM_MODEL": "",
            "HF_HOME": "",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "",
            "DUPLEX_MODELS_DIR": "",
        }
    )
    assert settings.port_base is None
    assert settings.llm_provider == "mlx"
    assert settings.llm_base_url is None
    assert settings.llm_api_key is None
    assert settings.hf_home is None
    assert settings.models_dir == DEFAULT_MODELS_DIR


def test_api_key_never_leaks_through_repr_or_dump() -> None:
    settings = Settings.from_env({"LLM_API_KEY": "sk-super-secret"})
    assert "sk-super-secret" not in repr(settings)
    assert "sk-super-secret" not in str(settings)
    assert "sk-super-secret" not in str(settings.model_dump())
    assert "sk-super-secret" not in settings.model_dump_json()


def test_invalid_port_base_raises_value_error() -> None:
    with pytest.raises(ValueError, match="DUPLEX_PORT_BASE"):
        Settings.from_env({"DUPLEX_PORT_BASE": "999999"})
    with pytest.raises(ValueError, match="DUPLEX_PORT_BASE"):
        Settings.from_env({"DUPLEX_PORT_BASE": "12x"})


def test_invalid_provider_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings.from_env({"DUPLEX_LLM_PROVIDER": "openai"})


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on"])
def test_truthy_clinic_admin_values(raw: str) -> None:
    assert Settings.from_env({"CLINIC_ADMIN": raw}).clinic_admin is True


@pytest.mark.parametrize("raw", ["0", "false", "no", "off", " "])
def test_falsy_clinic_admin_values(raw: str) -> None:
    assert Settings.from_env({"CLINIC_ADMIN": raw}).clinic_admin is False


def test_bad_clinic_admin_raises_value_error() -> None:
    with pytest.raises(ValueError, match="CLINIC_ADMIN"):
        Settings.from_env({"CLINIC_ADMIN": "maybe"})


def test_settings_are_frozen() -> None:
    settings = Settings.from_env({})
    with pytest.raises(ValidationError):
        settings.llm_provider = "remote"


def test_dotenv_is_loaded_when_no_env_is_given(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# comment\n"
        "\n"
        "DUPLEX_LLM_PROVIDER=remote\n"
        "LLM_BASE_URL=https://example.invalid/v1\n"
        "LLM_API_KEY='quoted-secret'\n"
        "export CLINIC_ADMIN=on\n"
        "DUPLEX_MODELS_DIR=/tmp/from-dotenv\n",
        encoding="utf-8",
    )
    settings = Settings.from_env({}, dotenv_path=dotenv)
    assert settings.llm_provider == "remote"
    assert settings.llm_base_url == "https://example.invalid/v1"
    assert settings.clinic_admin is True
    assert settings.models_dir == Path("/tmp/from-dotenv")
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "quoted-secret"


def test_explicit_env_wins_over_dotenv(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("LLM_MODEL=from-file\n", encoding="utf-8")
    settings = Settings.from_env({"LLM_MODEL": "from-env"}, dotenv_path=dotenv)
    assert settings.llm_model == "from-env"


def test_dotenv_is_ignored_when_env_is_explicit_and_no_path_given(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("LLM_MODEL=from-file\n", encoding="utf-8")
    assert Settings.from_env({}).llm_model is None


def test_missing_dotenv_is_fine(tmp_path: Path) -> None:
    assert Settings.from_env({}, dotenv_path=tmp_path / "absent.env").llm_provider == "mlx"


def test_dotenv_tolerates_junk_lines(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("not a pair\n=novalue\nOK=1\n", encoding="utf-8")
    settings = Settings.from_env({}, dotenv_path=dotenv)
    assert settings.llm_provider == "mlx"  # no crash, no spurious values
