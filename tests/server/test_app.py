"""The HTTP API: session creation, voice validation, capacity, health and CORS."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from duplex.core.config import Settings
from duplex.models.registry import Registry
from duplex.server.app import create_app, default_model_status
from duplex.server.engines import EngineProfile
from duplex.server.session_manager import SessionManager
from duplex.server.tokens import LiveKitCredentials


@pytest.fixture
async def api(
    make_manager: Callable[..., SessionManager], settings: Settings
) -> AsyncIterator[tuple[httpx.AsyncClient, SessionManager]]:
    manager = make_manager()
    app = create_app(manager, settings, model_status=lambda engines, cfg: {"kokoro": "loaded"})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        yield client, manager
    await manager.aclose()


async def test_create_session_returns_exactly_the_web_contract(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, manager = api
    response = await client.post("/api/session", json={})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"session_id", "room", "token", "livekit_url"}
    assert body["room"] == f"duplex-{body['session_id']}"
    assert body["livekit_url"].startswith("ws://")
    assert body["token"]
    assert manager.stats().active == 1


async def test_create_session_accepts_no_body(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, _manager = api
    response = await client.post("/api/session")
    assert response.status_code == 200


async def test_unknown_voice_is_a_400_and_creates_nothing(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, manager = api
    response = await client.post("/api/session", json={"voice": "not-a-voice"})
    assert response.status_code == 400
    assert response.json()["error"] == "unknown_voice"
    assert "af_heart" in response.json()["allowed"]
    assert manager.stats().active == 0


async def test_an_allowlisted_voice_reaches_the_session(
    api: tuple[httpx.AsyncClient, SessionManager], recorder: Any
) -> None:
    client, _manager = api
    response = await client.post("/api/session", json={"voice": "af_heart"})
    assert response.status_code == 200
    assert recorder.session_calls[-1]["config"].voice == "af_heart"


async def test_capacity_is_a_429_with_the_frozen_error_code(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, manager = api
    for _ in range(8):
        assert (await client.post("/api/session", json={})).status_code == 200
    response = await client.post("/api/session", json={})
    assert response.status_code == 429
    assert response.json() == {"error": "capacity"}
    assert manager.stats().active == 8


async def test_health_reports_models_and_sessions(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, _manager = api
    await client.post("/api/session", json={})
    response = await client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["models"] == {"kokoro": "loaded"}
    assert body["sessions"] == {
        "active": 1,
        "total_created": 1,
        "total_completed": 0,
        "total_failed": 0,
    }


async def test_health_is_not_ok_when_a_model_is_missing(
    make_manager: Callable[..., SessionManager], settings: Settings
) -> None:
    manager = make_manager()
    app = create_app(manager, settings, model_status=lambda engines, cfg: {"kokoro": "missing"})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        body = (await client.get("/api/health")).json()
        assert body["ok"] is False
        assert body["models"] == {"kokoro": "missing"}
    await manager.aclose()


@pytest.mark.parametrize("profile", ["fake", "real"])
async def test_health_names_the_engine_profile_and_adds_nothing_else(
    make_manager: Callable[..., SessionManager],
    settings: Settings,
    engines: Any,
    profile: EngineProfile,
) -> None:
    engines.profile = profile
    manager = make_manager()
    app = create_app(manager, settings, model_status=lambda e, c: {"kokoro": "loaded"})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        body = (await client.get("/api/health")).json()
    await manager.aclose()
    assert body["profile"] == profile
    assert set(body) == {"ok", "profile", "engines", "models", "sessions", "runtime", "config"}


@pytest.mark.parametrize("names", [None, {"s2s": "moshi"}])
async def test_health_says_which_engines_answer(
    make_manager: Callable[..., SessionManager],
    settings: Settings,
    engines: Any,
    names: dict[str, str] | None,
) -> None:
    if names is not None:
        engines.names = names
    manager = make_manager()
    app = create_app(manager, settings, model_status=lambda e, c: {"kokoro": "loaded"})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        body = (await client.get("/api/health")).json()
    await manager.aclose()
    assert body["engines"] == (names or dict(engines.names))
    assert body["engines"]


async def test_cors_allows_the_web_dev_origin(
    api: tuple[httpx.AsyncClient, SessionManager], settings: Settings
) -> None:
    client, _manager = api
    origin = f"http://127.0.0.1:{settings.ports.web}"
    response = await client.options(
        "/api/session",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_lifespan_shuts_the_manager_down_and_closes_the_engines(
    settings: Settings, engines: Any, clock: Any, recorder: Any, credentials: LiveKitCredentials
) -> None:
    manager = SessionManager(
        engines,
        settings,
        clock=clock,
        transport_factory=recorder.make_transport(clock),
        session_factory=recorder.make_session(),
        credentials=credentials,
    )
    app = create_app(manager, settings, model_status=lambda e, c: {"kokoro": "loaded"})
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
    assert engines.closed == 1
    assert manager.stats().active == 0


def test_default_model_status_reads_presence_and_size(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models" / "kokoro" / "rev1"
    model_dir.mkdir(parents=True)
    payload = model_dir / "config.json"
    payload.write_bytes(b"{}")
    lock = tmp_path / "models.lock.toml"
    lock.write_text(
        "\n".join(
            [
                "version = 1",
                "[profiles]",
                'ci = ["kokoro"]',
                "[[models]]",
                'name = "kokoro"',
                'source = "huggingface"',
                'repo = "example/kokoro"',
                'revision = "rev1"',
                "files = [",
                f'  {{ path = "config.json", size = {len(b"{}")}, sha256 = "x" }},',
                "]",
            ]
        ),
        encoding="utf-8",
    )
    registry = Registry(lock_path=lock, models_dir=tmp_path / "models")
    monkeypatch.setattr(
        "duplex.models.registry.registry_from_env",
        lambda: registry,
    )
    engines = _Engines({"tts": "kokoro"})
    assert default_model_status(engines, settings) == {"kokoro": "loaded"}

    payload.write_bytes(b"longer than four bytes")
    assert default_model_status(engines, settings) == {"kokoro": "missing"}

    payload.unlink()
    assert default_model_status(engines, settings) == {"kokoro": "missing"}


def test_default_model_status_treats_unknown_engines_as_loaded(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "models.lock.toml"
    lock.write_text("version = 1\n[profiles]\n", encoding="utf-8")
    registry = Registry(lock_path=lock, models_dir=tmp_path / "models")
    monkeypatch.setattr("duplex.models.registry.registry_from_env", lambda: registry)
    engines = _Engines({"asr": "fake", "llm": "scripted"})
    assert default_model_status(engines, settings) == {"fake": "loaded", "scripted": "loaded"}


class _Engines:
    """Minimal EngineSetLike for the model-status unit tests."""

    profile: EngineProfile = "fake"

    def __init__(self, names: dict[str, str]) -> None:
        self.names = names

    async def aclose(self) -> None:
        return None
