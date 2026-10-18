"""Shared helpers for the LiveKit media spike (wave 02, issue #19).

Throwaway code. Runs against the repo's Docker stack for DUPLEX_PORT_BASE
(default 12000 for this worktree). Every script prints diagnostics and ends
with a line starting ``RESULT:`` so a run can be checked mechanically.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import livekit.rtc as rtc
import numpy as np
from livekit import api

PORT_BASE = int(os.environ.get("DUPLEX_PORT_BASE") or "12000")
WS_URL = f"ws://127.0.0.1:{PORT_BASE + 880}"

TONE_HZ = 997.0
TONE_AMPLITUDE = 0.5

TMP_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "duplex-spike-19"


def mint_token(identity: str, room: str) -> str:
    """A dev-key token with room-join grants (keys from infra/livekit.yaml)."""
    grants = api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True)
    return (
        api.AccessToken("devkey", "secret")
        .with_identity(identity)
        .with_name(identity)
        .with_grants(grants)
        .to_jwt()
    )


def tone_pcm(
    seconds: float, *, sample_rate: int, freq: float = TONE_HZ, amplitude: float = TONE_AMPLITUDE
) -> np.ndarray:
    """A mono int16 sine, contiguous."""
    n = round(seconds * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    wave = amplitude * np.sin(2 * math.pi * freq * t)
    return np.ascontiguousarray((wave * 32767.0).astype(np.int16))


def rms_dbfs(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return -math.inf
    rms = float(np.sqrt(np.mean(np.square(pcm.astype(np.float64)))))
    return 20.0 * math.log10(max(rms, 1e-9) / 32768.0)


def dominant_frequency(pcm: np.ndarray, sample_rate: int) -> float:
    if pcm.size < 1024:
        return float("nan")
    windowed = pcm.astype(np.float64) * np.hanning(pcm.size)
    spectrum = np.abs(np.fft.rfft(windowed))
    return float(np.argmax(spectrum) * sample_rate / pcm.size)


def pcm_from_frame(frame: rtc.AudioFrame) -> np.ndarray:
    return np.frombuffer(frame.data, dtype=np.int16, count=frame.samples_per_channel).copy()


def make_frame(pcm: np.ndarray, sample_rate: int) -> rtc.AudioFrame:
    frame = rtc.AudioFrame.create(sample_rate, 1, len(pcm))
    np.frombuffer(frame.data, dtype=np.int16)[:] = pcm
    return frame


LOUD_PEAK_THRESHOLD = 500


@dataclass
class ReceivedAudio:
    """Everything a receiving participant saw for one track."""

    frames: int = 0
    samples: int = 0
    sample_rate: int = 0
    frame_sizes_ms: list[float] = field(default_factory=list)
    pcm: list[np.ndarray] = field(default_factory=list)
    first_frame_mono: float | None = None
    last_frame_mono: float | None = None
    silence_after_mono: float | None = None
    loud_samples: int = 0
    loud_sum_sq: float = 0.0

    def add(self, frame: rtc.AudioFrame) -> None:
        now = time.monotonic()
        self.frames += 1
        self.samples += frame.samples_per_channel
        self.sample_rate = frame.sample_rate
        self.frame_sizes_ms.append(1000.0 * frame.samples_per_channel / frame.sample_rate)
        chunk = pcm_from_frame(frame)
        self.pcm.append(chunk)
        if self.first_frame_mono is None:
            self.first_frame_mono = now
        self.last_frame_mono = now
        if chunk.size and float(np.max(np.abs(chunk))) > LOUD_PEAK_THRESHOLD:
            self.loud_samples += chunk.size
            self.loud_sum_sq += float(np.sum(np.square(chunk.astype(np.float64))))
        if self.silence_after_mono is None and chunk.size and float(np.max(np.abs(chunk))) == 0:
            self.silence_after_mono = now

    def report(self, label: str) -> dict[str, Any]:
        all_pcm = np.concatenate(self.pcm) if self.pcm else np.zeros(0, dtype=np.int16)
        loud_rms = (
            float(np.sqrt(self.loud_sum_sq / self.loud_samples)) / 32768.0
            if self.loud_samples
            else 0.0
        )
        result = {
            "label": label,
            "frames": self.frames,
            "samples": self.samples,
            "duration_s": round(self.samples / self.sample_rate, 3) if self.sample_rate else 0.0,
            "rms_dbfs": round(rms_dbfs(all_pcm), 2),
            "rms_dbfs_loud_frames": round(20.0 * math.log10(loud_rms), 2) if loud_rms else None,
            "loud_duration_s": round(self.loud_samples / self.sample_rate, 3)
            if self.sample_rate
            else 0.0,
            "dominant_hz": round(dominant_frequency(all_pcm, self.sample_rate), 1)
            if self.sample_rate
            else None,
            "frame_sizes_ms_set": sorted({round(ms, 3) for ms in self.frame_sizes_ms})[:6],
        }
        return result


async def receive_until(
    room: rtc.Room,
    *,
    timeout_s: float,
    sample_rate: int = 16000,
    frame_size_ms: int | None = None,
    capacity: int = 200,
) -> ReceivedAudio:
    """Consume every subscribed audio track for ``timeout_s`` seconds."""
    received = ReceivedAudio()
    streams: list[rtc.AudioStream] = []
    tasks: list[asyncio.Task[None]] = []

    def on_subscribed(
        track: rtc.Track, _pub: rtc.RemoteTrackPublication, _p: rtc.RemoteParticipant
    ) -> None:
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        stream = rtc.AudioStream.from_track(
            track=track,
            sample_rate=sample_rate,
            num_channels=1,
            frame_size_ms=frame_size_ms,
            capacity=capacity,
        )
        streams.append(stream)

        async def pump() -> None:
            async for event in stream:
                received.add(event.frame)

        tasks.append(asyncio.create_task(pump()))

    room.on("track_subscribed", on_subscribed)
    await asyncio.sleep(timeout_s)
    for stream in streams:
        await stream.aclose()
    for task in tasks:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    return received


@dataclass
class IceReport:
    protocol: str
    local: str
    remote: str
    packets_sent: int
    packets_received: int
    current_rtt_ms: float


async def selected_ice(room: rtc.Room) -> list[IceReport]:
    """The nominated/succeeded ICE candidate pairs of both peer connections."""
    stats = await room.get_rtc_stats()
    reports: list[IceReport] = []
    for side in (stats.publisher_stats, stats.subscriber_stats):
        data: dict[str, Any] = {}
        pairs = []
        for item in side:
            # livekit 1.1.21: the compiled FFI nests ``rtc`` inside each
            # per-kind wrapper (the shipped stats_pb2.pyi is out of sync).
            kind = item.WhichOneof("stats")
            if kind is None:
                continue
            wrapper = getattr(item, kind)
            data[wrapper.rtc.id] = (kind, wrapper)
            if kind == "candidate_pair":
                pairs.append(wrapper.candidate_pair)
        for pair in pairs:
            # 4 = PAIR_SUCCEEDED in stats_pb2.IceCandidatePairState.
            if not pair.nominated and pair.state != 4:
                continue
            local = data.get(pair.local_candidate_id)
            remote = data.get(pair.remote_candidate_id)
            if local is None or remote is None:
                continue
            # Runtime field is ``candidate`` (the .pyi says local_/remote_candidate).
            local_c = local[1].candidate
            remote_c = remote[1].candidate
            reports.append(
                IceReport(
                    protocol=local_c.protocol or remote_c.protocol,
                    local=f"{local_c.address}:{local_c.port}/{local_c.protocol}",
                    remote=f"{remote_c.address}:{remote_c.port}/{remote_c.protocol}",
                    packets_sent=pair.packets_sent,
                    packets_received=pair.packets_received,
                    current_rtt_ms=round(1000.0 * pair.current_round_trip_time, 2),
                )
            )
    return reports


async def connect(url: str, token: str, *, ice_tcp_only: bool = False) -> rtc.Room:
    room = rtc.Room()
    options = rtc.RoomOptions()
    if ice_tcp_only:
        options.rtc_config = rtc.RtcConfiguration(
            ice_transport_type=rtc.IceTransportType.TRANSPORT_RELAY
        )
    await room.connect(url, token, options)
    return room


def stack_state() -> str:
    result = subprocess.run(
        ["docker", "ps", "--filter", f"name={PORT_BASE}", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "(no containers for this base)"


def dump(path: str, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return out


def loadavg() -> list[float]:
    """1/5/15-minute load average at the moment of measurement."""
    return [round(value, 2) for value in os.getloadavg()]


def result_line(payload: dict[str, Any]) -> None:
    payload = {**payload, "loadavg_1_5_15": loadavg()}
    print("RESULT: " + json.dumps(payload, sort_keys=True))
