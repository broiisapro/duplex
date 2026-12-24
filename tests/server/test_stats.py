"""Per-session runtime stats: the endpoint, its retention and its sources."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, ClassVar

import httpx
import numpy as np
import pytest

from duplex.core.clock import FakeClock, MonotonicClock
from duplex.core.config import Settings
from duplex.core.types import AudioFrame
from duplex.server.app import create_app
from duplex.server.engines import EngineProfile
from duplex.server.recorder import RecordingTransport, SessionRecorder
from duplex.server.session_manager import SessionManager
from duplex.server.stats import (
    ENDED_STATS_TTL_NS,
    ENDED_STATS_TTL_S,
    RuntimeStats,
    SessionRuntimeStats,
    model_hosts_from_engines,
)
from duplex.telemetry.loop_lag import LoopLagStats
from duplex.testing.fakes import FakeTransport
from duplex.transport.counters import TransportFrameCounters, TurnFrames
from duplex.transport.loopback import loopback_pair

#: The exact JSON keys of a session's stats, in any order.
STATS_KEYS = {
    "session_id",
    "ended",
    "outbound_frames",
    "late_frames",
    "late_frame_rate",
    "dropped_frames",
    "cleared_frames",
    "host_queue_wait_p95_ms",
    "loop_lag_p99_ms",
    "rss_mb",
    "open_files",
    "tasks",
    "turns",
}


@pytest.fixture
async def api(
    make_manager: Callable[..., SessionManager], settings: Settings
) -> AsyncIterator[tuple[httpx.AsyncClient, SessionManager]]:
    manager = make_manager()
    app = create_app(manager, settings, model_status=lambda engines, cfg: {"kokoro": "loaded"})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agent"
    ) as client:
        yield client, manager
    await manager.aclose()


def outbound_frame(turn_id: int) -> AudioFrame:
    """One audible 20 ms frame of agent audio."""
    return AudioFrame(
        pcm=np.full(480, 8000, dtype=np.int16), sample_rate=24000, t_mono_ns=0, turn_id=turn_id
    )


class FakeHost:
    """A ``ModelHost.stats()``-shaped double."""

    def __init__(self, wait_ms: float) -> None:
        self._wait_ms = wait_ms
        self.calls = 0

    def stats(self) -> Any:
        self.calls += 1
        return _HostStats(queue_depth=0, wait_ms_p95=self._wait_ms, busy_ratio=0.0)


class _HostStats:
    def __init__(self, *, queue_depth: int, wait_ms_p95: float, busy_ratio: float) -> None:
        self.queue_depth = queue_depth
        self.wait_ms_p95 = wait_ms_p95
        self.busy_ratio = busy_ratio


# -- the endpoint ------------------------------------------------------------


async def test_a_live_session_reports_the_exact_interface_shape(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, _manager = api
    created = await client.post("/api/session", json={})
    session_id = created.json()["session_id"]
    response = await client.get(f"/api/sessions/{session_id}/stats")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == STATS_KEYS
    assert body["session_id"] == session_id
    assert body["ended"] is False
    assert body["outbound_frames"] == 0
    assert body["late_frames"] == 0
    assert body["late_frame_rate"] == 0.0
    assert body["dropped_frames"] == 0
    assert body["cleared_frames"] == 0
    assert set(body["host_queue_wait_p95_ms"]) == {"asr", "llm", "tts"}
    assert body["host_queue_wait_p95_ms"] == {"asr": 0.0, "llm": 0.0, "tts": 0.0}
    assert body["loop_lag_p99_ms"] == 0.0
    assert body["rss_mb"] > 0.0
    assert body["open_files"] > 0
    assert body["tasks"] > 0
    assert body["turns"] == []


async def test_the_audio_played_per_turn_outlives_the_session(
    make_manager: Callable[..., SessionManager],
    settings: Settings,
    clock: FakeClock,
    recorder: Any,
) -> None:
    transport, _caller = loopback_pair(clock)
    manager = make_manager(transport_factory=lambda _assignment: transport)
    app = create_app(manager, settings, model_status=lambda e, c: {"kokoro": "loaded"})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agent"
    ) as client:
        session_id = (await client.post("/api/session", json={})).json()["session_id"]
        for turn_id, frames in ((1, 3), (2, 10)):
            for _ in range(frames):
                await transport.play(outbound_frame(turn_id))
            clock.advance(60)
        transport.clear_playback()  # turn 2 is interrupted 60 ms in
        expected = [
            {"turn_id": 1, "frames_out": 3, "played_ms": 60.0, "heard_ms": 60.0, "loud_ms": 60.0},
            {"turn_id": 2, "frames_out": 4, "played_ms": 80.0, "heard_ms": 80.0, "loud_ms": 80.0},
        ]
        live = (await client.get(f"/api/sessions/{session_id}/stats")).json()
        assert live["turns"] == expected

        assert await manager.close_session(session_id, "caller_hangup")
        await asyncio.wait_for(recorder.sessions[-1].closed.wait(), timeout=1.0)
        ended = (await client.get(f"/api/sessions/{session_id}/stats")).json()
    await manager.aclose()
    assert ended["ended"] is True
    assert ended["turns"] == expected


async def test_an_unknown_session_is_a_404(api: tuple[httpx.AsyncClient, SessionManager]) -> None:
    client, _manager = api
    response = await client.get("/api/sessions/never-existed/stats")
    assert response.status_code == 404
    assert response.json() == {"error": "unknown_session"}


async def test_stats_are_kept_for_ten_minutes_after_the_session_ends(
    api: tuple[httpx.AsyncClient, SessionManager],
    clock: FakeClock,
    recorder: Any,
) -> None:
    client, manager = api
    created = await client.post("/api/session", json={})
    session_id = created.json()["session_id"]
    assert await manager.close_session(session_id, "caller_hangup")
    await asyncio.wait_for(recorder.sessions[-1].closed.wait(), timeout=1.0)

    response = await client.get(f"/api/sessions/{session_id}/stats")
    assert response.status_code == 200
    assert response.json()["ended"] is True

    clock.advance(ENDED_STATS_TTL_S * 1000 - 1_000)
    assert (await client.get(f"/api/sessions/{session_id}/stats")).status_code == 200
    clock.advance(2_000)
    response = await client.get(f"/api/sessions/{session_id}/stats")
    assert response.status_code == 404


def test_the_retention_window_is_the_interface_ten_minutes() -> None:
    assert ENDED_STATS_TTL_S == 600.0
    assert ENDED_STATS_TTL_NS == 600_000_000_000


async def test_health_reports_the_runtime_block(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, _manager = api
    await client.post("/api/session", json={})
    body = (await client.get("/api/health")).json()
    assert set(body) >= {"ok", "models", "sessions", "runtime"}
    assert set(body["runtime"]) == {
        "rss_mb",
        "open_files",
        "tasks",
        "loop_lag_p99_ms",
        "sessions_active",
    }
    assert body["runtime"]["sessions_active"] == 1
    assert body["runtime"]["rss_mb"] > 0.0
    assert body["runtime"]["open_files"] > 0
    assert body["runtime"]["tasks"] > 0
    assert body["runtime"]["loop_lag_p99_ms"] == 0.0


async def test_health_reports_the_loop_lag_monitor(
    make_manager: Callable[..., SessionManager], settings: Settings
) -> None:
    runtime = RuntimeStats(loop_lag=LoopLagStats(n=100, p50_ms=1.0, p99_ms=23.5, max_ms=40.0))
    manager = make_manager(runtime=runtime)
    app = create_app(manager, settings, model_status=lambda e, c: {"kokoro": "loaded"})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agent"
    ) as client:
        body = (await client.get("/api/health")).json()
    await manager.aclose()
    assert body["runtime"]["loop_lag_p99_ms"] == 23.5


# -- the numbers' sources ----------------------------------------------------


def sample(
    *,
    runtime: RuntimeStats | None = None,
    playback: object | None = None,
    transport: object | None = None,
) -> SessionRuntimeStats:
    return (runtime or RuntimeStats()).sample(
        "session", playback=playback, transport=transport, ended=False
    )


class _Playback:
    def __init__(self, forwarded: int, late: int) -> None:
        self.frames_forwarded = forwarded
        self.late_frames = late


class _CountersTransport(FakeTransport):
    def __init__(self, counters: TransportFrameCounters) -> None:
        super().__init__(MonotonicClock())
        self._counters = counters

    def frame_counters(self) -> TransportFrameCounters:
        return self._counters


def test_the_pacer_and_transport_counts_are_combined() -> None:
    stats = sample(
        playback=_Playback(forwarded=100, late=4),
        transport=_CountersTransport(TransportFrameCounters(accepted_frames=97, dropped_frames=2)),
    )
    assert stats.outbound_frames == 100
    assert stats.late_frames == 4
    assert stats.dropped_frames == 2
    assert stats.cleared_frames == 0
    assert stats.late_frame_rate == pytest.approx(0.04)


def test_without_a_pacer_the_transport_count_is_the_denominator() -> None:
    stats = sample(transport=_CountersTransport(TransportFrameCounters(accepted_frames=8)))
    assert stats.outbound_frames == 8
    assert stats.late_frame_rate == 0.0


def test_a_transport_without_counters_reports_zeros() -> None:
    stats = sample(
        playback=_Playback(forwarded=3, late=1), transport=FakeTransport(MonotonicClock())
    )
    assert stats.outbound_frames == 3
    assert stats.late_frames == 1
    assert (stats.dropped_frames, stats.cleared_frames) == (0, 0)


def test_host_queue_waits_are_reported_per_role() -> None:
    runtime = RuntimeStats(
        model_hosts={"asr": FakeHost(12.5), "llm": FakeHost(0.0), "tts": FakeHost(30.0)}
    )
    stats = sample(runtime=runtime)
    assert stats.host_queue_wait_p95_ms == {"asr": 12.5, "llm": 0.0, "tts": 30.0}


def test_a_missing_role_reports_zero_instead_of_vanishing() -> None:
    runtime = RuntimeStats(model_hosts={"asr": FakeHost(5.0)})
    assert sample(runtime=runtime).host_queue_wait_p95_ms == {"asr": 5.0, "llm": 0.0, "tts": 0.0}


def test_the_llm_host_is_resolved_only_for_the_local_provider() -> None:
    class Engines:
        profile: EngineProfile = "real"
        names: ClassVar[dict[str, str]] = {"llm": "openai_compat"}

        async def aclose(self) -> None:
            return None

    assert model_hosts_from_engines(Engines()) == {}


def test_engine_hosts_are_picked_up_by_role() -> None:
    asr_host = FakeHost(1.0)
    tts_host = FakeHost(2.0)

    class Engines:
        profile: EngineProfile = "real"
        names: ClassVar[dict[str, str]] = {
            "llm": "openai_compat",
            "asr": "parakeet",
            "tts": "kokoro",
        }
        asr = type("Asr", (), {"_host": asr_host})()
        tts = type("Tts", (), {"_host": tts_host})()

        async def aclose(self) -> None:
            return None

    hosts = model_hosts_from_engines(Engines())
    assert hosts == {"asr": asr_host, "tts": tts_host}


def test_the_recording_wrapper_forwards_frame_counters(tmp_path: Path) -> None:
    inner = _CountersTransport(TransportFrameCounters(accepted_frames=4, cleared_frames=1))
    recorder = SessionRecorder("session", MonotonicClock(), root=tmp_path)
    wrapper = RecordingTransport(inner, recorder)
    assert wrapper.frame_counters() == TransportFrameCounters(accepted_frames=4, cleared_frames=1)


def test_the_recording_wrapper_forwards_the_frames_per_turn(tmp_path: Path) -> None:
    recorder = SessionRecorder("session", MonotonicClock(), root=tmp_path)

    class Turns(FakeTransport):
        def turn_frames(self) -> tuple[TurnFrames, ...]:
            return (TurnFrames(1, 5),)

    assert RecordingTransport(Turns(), recorder).turn_frames() == (TurnFrames(1, 5),)
    assert RecordingTransport(FakeTransport(), recorder).turn_frames() == ()


def test_the_loopback_transport_exposes_counters() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    assert transport.frame_counters() == TransportFrameCounters()
