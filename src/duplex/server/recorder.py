"""Consented session recording (FR-1.27: off by default, never without consent).

The caller's consent toggle reaches the session as ``consent.update``; the
session calls ``on_recording_changed(bool)``, which is :meth:`SessionRecorder.set_enabled`.
Only while enabled does the recorder write:

* ``recordings/<session_id>/caller.wav`` — the caller's inbound 16 kHz mono audio;
* ``recordings/<session_id>/agent.wav`` — the agent's outbound 24 kHz mono audio;
* ``recordings/<session_id>/mix.wav`` — both, resampled to 24 kHz and summed.

Both streams share one timeline anchored at the first recorded frame's
``t_mono_ns`` on the server clock; every later chunk is written at its offset,
and a gap (including time spent with consent withdrawn) is filled with silence.
That is what makes the three files aligned sample-for-sample when the mix is
built. ``mix.wav`` is 24 kHz mono PCM-16, the agent's own rate.

The transport wrapper :class:`RecordingTransport` feeds the recorder from the
same frames the session produces and consumes, so nothing but real call audio
is ever written. The recorder creates no directory and no file until the first
consented frame; a session without consent leaves nothing behind.

``purge_recordings`` is the bounded cleanup behind ``duplex recordings purge``:
it only removes directories inside the recordings root, refuses symlinks and
never follows one out of the root.
"""

from __future__ import annotations

import contextlib
import re
import shutil
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf

from duplex.audio.resample import resample
from duplex.core.clock import Clock
from duplex.core.events import ClientEvent, ServerEvent
from duplex.core.protocols import Transport
from duplex.core.types import AudioFrame, PlaybackStats
from duplex.transport.counters import TransportFrameCounters, TurnFrames

__all__ = [
    "DEFAULT_RECORDINGS_DIR",
    "MIX_SAMPLE_RATE",
    "PurgeReport",
    "RecordingResult",
    "RecordingTransport",
    "SessionRecorder",
    "parse_age",
    "purge_recordings",
]

#: Where ``duplex serve`` writes consented recordings (gitignored).
DEFAULT_RECORDINGS_DIR = Path("recordings")
#: The mixed file's rate: the agent's own 24 kHz mono.
MIX_SAMPLE_RATE = 24000
#: Caller audio is 16 kHz in the pipeline.
CALLER_SAMPLE_RATE = 16000
#: Accepted ``--older-than`` units.
_AGE_PATTERN = re.compile(r"^\s*(?P<value>\d+)\s*(?P<unit>[smhd])\s*$")
_AGE_UNITS = {
    "s": timedelta(seconds=1),
    "m": timedelta(minutes=1),
    "h": timedelta(hours=1),
    "d": timedelta(days=1),
}


@dataclass(frozen=True, slots=True)
class RecordingResult:
    """The files one consented session produced."""

    session_id: str
    directory: Path
    caller_path: Path
    agent_path: Path
    mix_path: Path
    caller_samples: int
    agent_samples: int
    mix_samples: int


@dataclass(frozen=True, slots=True)
class PurgeReport:
    """What ``purge_recordings`` removed (or would remove, with ``dry_run``)."""

    root: Path
    removed: tuple[str, ...]
    kept: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    dry_run: bool


def _safe_component(value: str) -> str:
    """A session id that cannot escape the recordings root."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", value).strip(".")
    return cleaned or "session"


class SessionRecorder:
    """Streams consented caller/agent audio to aligned WAV files and mixes them.

    ``set_enabled`` is the session's ``on_recording_changed`` hook. Writes while
    disabled are ignored (and the timeline is padded on re-enable). ``close``
    is idempotent and returns ``None`` when nothing was ever recorded.
    """

    def __init__(
        self,
        session_id: str,
        clock: Clock,
        *,
        root: Path = DEFAULT_RECORDINGS_DIR,
        mix_rate: int = MIX_SAMPLE_RATE,
    ) -> None:
        self._session_id = session_id
        self._clock = clock
        self._root = Path(root)
        self._mix_rate = mix_rate
        self._enabled = False
        self._closed = False
        self._directory = self._root / _safe_component(session_id)
        self._started = False
        self._anchor_ns: int | None = None
        self._written_ns: dict[str, int] = {}
        self._files: dict[str, sf.SoundFile] = {}
        self._samples: dict[str, int] = {"caller": 0, "agent": 0}
        self._paths: dict[str, Path] = {
            "caller": self._directory / "caller.wav",
            "agent": self._directory / "agent.wav",
        }
        self._mix_path = self._directory / "mix.wav"

    # -- consent -------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        """Whether consent is currently granted."""
        return self._enabled

    @property
    def started(self) -> bool:
        """Whether at least one frame has been written."""
        return self._started

    def set_enabled(self, enabled: bool) -> None:
        """Turn recording on/off (the session's consent hook); idempotent."""
        if self._closed:
            return
        self._enabled = bool(enabled)

    # -- audio ---------------------------------------------------------------

    def now_ns(self) -> int:
        """The server clock reading used to place an outbound frame at play time."""
        return self._clock.now_ns()

    def write_inbound(self, frame: AudioFrame) -> None:
        """Record one caller frame (16 kHz) at its server-clock position."""
        if frame.sample_rate != CALLER_SAMPLE_RATE:
            return
        self._write("caller", frame, CALLER_SAMPLE_RATE)

    def write_outbound(self, frame: AudioFrame, *, t_mono_ns: int | None = None) -> None:
        """Record one agent frame (24 kHz); ``t_mono_ns`` defaults to the frame's time."""
        if frame.sample_rate != self._mix_rate:
            return
        self._write("agent", frame, self._mix_rate, t_mono_ns=t_mono_ns)

    def _write(
        self,
        stream: str,
        frame: AudioFrame,
        sample_rate: int,
        *,
        t_mono_ns: int | None = None,
    ) -> None:
        if not self._enabled or self._closed or len(frame.pcm) == 0:
            return
        timestamp_ns = frame.t_mono_ns if t_mono_ns is None else t_mono_ns
        if not self._started:
            self._start(timestamp_ns)
        assert self._anchor_ns is not None
        handle = self._open(stream, sample_rate)
        written_ns = self._written_ns.get(stream, self._anchor_ns)
        gap_ns = max(0, timestamp_ns - written_ns)
        if gap_ns:
            gap_samples = round(gap_ns * sample_rate / 1_000_000_000)
            if gap_samples > 0:
                handle.write(np.zeros(gap_samples, dtype=np.int16))
                self._samples[stream] += gap_samples
        handle.write(np.asarray(frame.pcm, dtype=np.int16))
        self._samples[stream] += len(frame.pcm)
        self._written_ns[stream] = timestamp_ns + round(
            len(frame.pcm) * 1_000_000_000 / sample_rate
        )

    def _start(self, anchor_ns: int) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        self._started = True
        self._anchor_ns = anchor_ns

    def _open(self, stream: str, sample_rate: int) -> sf.SoundFile:
        handle = self._files.get(stream)
        if handle is None:
            handle = sf.SoundFile(
                self._paths[stream],
                mode="w",
                samplerate=sample_rate,
                channels=1,
                subtype="PCM_16",
            )
            self._files[stream] = handle
        return handle

    # -- teardown ------------------------------------------------------------

    async def close(self) -> RecordingResult | None:
        """Flush the WAVs, build the mix and return what was written; idempotent."""
        if self._closed:
            return None
        self._closed = True
        self._enabled = False
        for handle in self._files.values():
            with contextlib.suppress(Exception):
                handle.close()
        self._files.clear()
        if not self._started:
            return None
        for stream, rate in (("caller", CALLER_SAMPLE_RATE), ("agent", self._mix_rate)):
            if stream not in self._written_ns:
                with sf.SoundFile(
                    self._paths[stream],
                    mode="w",
                    samplerate=rate,
                    channels=1,
                    subtype="PCM_16",
                ):
                    pass
        mix_samples = self._build_mix()
        return RecordingResult(
            session_id=self._session_id,
            directory=self._directory,
            caller_path=self._paths["caller"],
            agent_path=self._paths["agent"],
            mix_path=self._mix_path,
            caller_samples=self._samples["caller"],
            agent_samples=self._samples["agent"],
            mix_samples=mix_samples,
        )

    def _build_mix(self) -> int:
        caller = self._read(self._paths["caller"], CALLER_SAMPLE_RATE)
        agent = self._read(self._paths["agent"], self._mix_rate)
        if caller.size and self._mix_rate != CALLER_SAMPLE_RATE:
            caller = resample(caller, CALLER_SAMPLE_RATE, self._mix_rate)
        length = max(caller.size, agent.size)
        mix = np.zeros(length, dtype=np.int32)
        mix[: caller.size] += caller.astype(np.int32)
        mix[: agent.size] += agent.astype(np.int32)
        clipped = np.clip(mix, -32768, 32767).astype(np.int16)
        with sf.SoundFile(
            self._mix_path,
            mode="w",
            samplerate=self._mix_rate,
            channels=1,
            subtype="PCM_16",
        ) as handle:
            handle.write(clipped)
        return length

    @staticmethod
    def _read(path: Path, sample_rate: int) -> np.ndarray:
        if not path.exists() or path.stat().st_size == 0:
            return np.zeros(0, dtype=np.int16)
        data, rate = sf.read(path, dtype="int16", always_2d=False)
        if rate != sample_rate:  # pragma: no cover - we wrote it ourselves
            return np.asarray(resample(data, rate, sample_rate), dtype=np.int16)
        return np.asarray(data, dtype=np.int16)


class RecordingTransport:
    """A :class:`Transport` wrapper that feeds a :class:`SessionRecorder`.

    Every method delegates to the real transport; ``incoming_audio`` and
    ``play`` pass their frames to the recorder first. The recorder ignores them
    unless consent is on, so the wrapper costs nothing on an ordinary call.
    """

    def __init__(self, inner: Transport, recorder: SessionRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    @property
    def inner(self) -> Transport:
        """The wrapped transport (for tests and diagnostics)."""
        return self._inner

    async def start(self) -> None:
        await self._inner.start()

    def incoming_audio(self) -> AsyncIterator[AudioFrame]:
        return self._incoming_audio()

    async def _incoming_audio(self) -> AsyncIterator[AudioFrame]:
        async for frame in self._inner.incoming_audio():
            self._recorder.write_inbound(frame)
            yield frame

    async def play(self, frame: AudioFrame) -> None:
        # The frame's own t_mono_ns is its synthesis time; the caller hears it
        # at the play time, which is now for the pacer-driven session.
        self._recorder.write_outbound(frame, t_mono_ns=self._recorder.now_ns())
        await self._inner.play(frame)

    def clear_playback(self) -> None:
        self._inner.clear_playback()

    def playback_stats(self) -> PlaybackStats:
        return self._inner.playback_stats()

    def frame_counters(self) -> TransportFrameCounters:
        """The wrapped transport's accepted/dropped/cleared frame counts (K44)."""
        getter = getattr(self._inner, "frame_counters", None)
        if getter is None:
            return TransportFrameCounters()
        counters: TransportFrameCounters = getter()
        return counters

    def turn_frames(self) -> tuple[TurnFrames, ...]:
        """The wrapped transport's frames per turn."""
        getter = getattr(self._inner, "turn_frames", None)
        if getter is None:
            return ()
        turns: tuple[TurnFrames, ...] = getter()
        return turns

    async def send_event(self, event: ServerEvent) -> None:
        await self._inner.send_event(event)

    def client_events(self) -> AsyncIterator[ClientEvent]:
        return self._inner.client_events()

    async def close(self) -> None:
        await self._inner.close()


# -- purge --------------------------------------------------------------------


def parse_age(raw: str) -> timedelta:
    """Parse ``7d``/``24h``/``30m``/``45s`` into a positive ``timedelta``."""
    match = _AGE_PATTERN.match(raw)
    if match is None:
        msg = f"--older-than must look like 7d, 24h, 30m or 45s (got {raw!r})"
        raise ValueError(msg)
    value = int(match.group("value"))
    if value <= 0:
        msg = f"--older-than must be positive (got {raw!r})"
        raise ValueError(msg)
    return value * _AGE_UNITS[match.group("unit")]


def purge_recordings(
    root: Path = DEFAULT_RECORDINGS_DIR,
    older_than: timedelta = timedelta(days=7),
    *,
    dry_run: bool = False,
    now: datetime | None = None,
) -> PurgeReport:
    """Remove session folders older than ``older_than`` inside ``root`` only.

    Refuses a symlinked root and skips symlinks, non-directories and anything
    that resolves outside ``root``. The folder's mtime is its age.
    """
    root = Path(root)
    if root.is_symlink():
        msg = f"refusing to purge a symlinked recordings root: {root}"
        raise ValueError(msg)
    root = root.resolve()
    if not root.is_dir():
        return PurgeReport(root=root, removed=(), kept=(), skipped=(), dry_run=dry_run)
    cutoff = (now or datetime.now(UTC)) - older_than
    removed: list[str] = []
    kept: list[str] = []
    skipped: list[tuple[str, str]] = []
    for entry in sorted(root.iterdir()):
        name = entry.name
        if entry.is_symlink():
            skipped.append((name, "symlink"))
            continue
        if not entry.is_dir():
            continue
        try:
            resolved = entry.resolve(strict=True)
        except OSError:
            skipped.append((name, "unreadable"))
            continue
        if resolved != entry or not resolved.is_relative_to(root):
            skipped.append((name, "outside recordings/"))
            continue
        modified = datetime.fromtimestamp(entry.stat().st_mtime, tz=UTC)
        if modified >= cutoff:
            kept.append(name)
            continue
        if not dry_run:
            shutil.rmtree(entry)
        removed.append(name)
    return PurgeReport(
        root=root,
        removed=tuple(removed),
        kept=tuple(kept),
        skipped=tuple(skipped),
        dry_run=dry_run,
    )
