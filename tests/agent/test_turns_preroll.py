"""The recogniser hears each turn from its first sound.

Voice detection needs a moment of speech before it reports a start. The
session keeps the audio from just before that and sends it first.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from duplex.agent.config import SessionConfig
from duplex.agent.factory import _real_asr
from duplex.agent.settings_file import ConfigFileError, load_agent_config
from duplex.asr.parakeet import ParakeetASR
from duplex.core.config import Settings
from duplex.core.types import AudioFrame, Done, SpeechEnd, SpeechStart, TextDelta, VADEvent
from duplex.testing.fakes import FakeASR, FakeASRStream, FakeVAD
from duplex.testing.fixtures import silence_frames, tone_frames

FRAME_NS = 20_000_000
#: Loud frames the detector below needs before it reports a start (120 ms).
ONSET_FRAMES = 6


class LateVAD(FakeVAD):
    """Reports a start 120 ms into the speech, dated back to its first frame."""

    def __init__(self) -> None:
        super().__init__(energy_threshold=100)
        self._held: SpeechStart | None = None
        self._loud_frames = 0

    def process(self, frame: AudioFrame) -> list[VADEvent]:
        reported: list[VADEvent] = []
        for event in super().process(frame):
            if isinstance(event, SpeechStart):
                self._held, self._loud_frames = event, 0
            elif isinstance(event, SpeechEnd) and self._held is None:
                reported.append(event)
            else:
                self._held = None  # too short to count as speech
        if self._held is not None:
            self._loud_frames += 1
            if self._loud_frames >= ONSET_FRAMES:
                reported.append(self._held)
                self._held = None
        return reported


class RecordingASR(FakeASR):
    """Remembers the capture time of every frame, one list per turn."""

    def __init__(self, transcripts: list[str], clock: Any) -> None:
        super().__init__(transcripts, clock=clock)
        self.turns: list[list[int]] = [[]]

    def open(self, session_id: str) -> FakeASRStream:
        return RecordingStream(self, session_id)


class RecordingStream(FakeASRStream):
    def __init__(self, asr: RecordingASR, session_id: str) -> None:
        super().__init__(asr, session_id)
        self._recording = asr

    async def push(self, frame: AudioFrame) -> None:
        self._recording.turns[-1].append(frame.t_mono_ns)
        await super().push(frame)

    async def finalize(self) -> Any:
        final = await super().finalize()
        self._recording.turns.append([])
        return final


class Call:
    """A harness that remembers when each stretch of speech began."""

    def __init__(self, make_harness: Callable[..., Any], preroll_ms: int, words: list[str]) -> None:
        self.harness = make_harness(
            scripts=[
                [TextDelta(" ".join(["word"] * 80)), Done({}, "stop")],
                [TextDelta("Of course."), Done({}, "stop")],
            ],
            config=SessionConfig(
                today_iso="2026-10-20", session_id="test-session", preroll_ms=preroll_ms
            ),
            vad=LateVAD(),
            tts_frame_delay_ms=5.0,
        )
        self.asr = RecordingASR(words, self.harness.clock)
        self.harness.session._asr = self.asr
        self.sent: list[int] = []

    async def feed(self, loud: bool, frames: int) -> int:
        """Send caller audio with its own timestamps; return the first one."""
        first: int = self.harness.clock.now_ns()
        for _ in range(frames):
            now = self.harness.clock.now_ns()
            make = tone_frames if loud else silence_frames
            for frame in make(1, start_ns=now):
                self.sent.append(frame.t_mono_ns)
                self.harness.transport.inject_audio(frame)
            await self.harness.pump()
        return first

    async def until(self, done: Callable[[], bool]) -> None:
        for _ in range(800):
            if done():
                return
            await self.feed(False, 1)
        raise AssertionError("condition never became true")

    async def start(self) -> None:
        await self.harness.start(join=False)
        await self.feed(False, 1)
        await self.until(lambda: self.harness.session.state == "listening")

    def expected(self, speech_start: int, preroll_ms: int) -> list[int]:
        """The frames a turn should open with: the kept audio, then the live."""
        detected = self.sent.index(speech_start) + ONSET_FRAMES - 1
        return self.sent[detected - preroll_ms // 20 : detected + 1]


@pytest.mark.parametrize("preroll_ms", [0, 120, 300])
async def test_a_turn_opens_with_the_audio_before_it(
    make_harness: Callable[..., Any], preroll_ms: int
) -> None:
    call = Call(make_harness, preroll_ms, ["hello"])
    await call.start()
    await call.feed(False, 20)
    speech = await call.feed(True, 15)
    await call.until(lambda: call.harness.session.turns_committed == 1)

    heard = call.asr.turns[0]
    opening = call.expected(speech, preroll_ms)
    assert heard[: len(opening)] == opening
    assert (speech in heard) == (preroll_ms >= 100)
    # Once each, in order, with nothing missing in between.
    first = call.sent.index(heard[0])
    assert heard == call.sent[first : first + len(heard)]
    await call.harness.close()


async def test_an_interruption_opens_with_the_audio_before_it(
    make_harness: Callable[..., Any],
) -> None:
    call = Call(make_harness, 300, ["hello", "stop please", "thank you"])
    await call.start()
    await call.feed(True, 15)
    await call.until(lambda: call.harness.session.state == "speaking")
    await call.feed(False, 20)
    speech = await call.feed(True, 30)
    await call.until(lambda: call.harness.session.turns_committed == 2)
    assert call.harness.session.bargeins_confirmed == 1

    opening = call.expected(speech, 300)
    assert call.asr.turns[1][: len(opening)] == opening
    await call.harness.close()


async def test_no_frame_is_sent_twice_when_turns_follow_closely(
    make_harness: Callable[..., Any],
) -> None:
    """The second turn starts while the kept audio still reaches into the first."""
    call = Call(make_harness, 300, ["hello", "and also"])
    await call.start()
    await call.feed(True, 15)
    await call.until(lambda: call.harness.session.turns_committed == 1)
    await call.feed(True, 15)
    await call.until(lambda: call.harness.session.turns_committed == 2)

    first, second = call.asr.turns[0], call.asr.turns[1]
    assert second
    heard = first + second
    assert len(heard) == len(set(heard))
    assert heard == sorted(heard)
    await call.harness.close()


# -- settings ----------------------------------------------------------------


def config_with(tmp_path: Path, line: str) -> Any:
    overlay = tmp_path / "overlay.toml"
    overlay.write_text(f"[asr]\n{line}\n", encoding="utf-8")
    return load_agent_config(env={}, overlay=overlay)


def test_the_committed_file_keeps_300_ms_on_both_sides() -> None:
    config = load_agent_config(env={})
    assert (config.asr.preroll_ms, config.asr.tail_pad_ms) == (300, 300)
    assert config.session.preroll_ms == 300


@pytest.mark.parametrize("key", ["preroll_ms", "tail_pad_ms"])
def test_both_settings_are_checked_and_fingerprinted(tmp_path: Path, key: str) -> None:
    default = load_agent_config(env={}).fingerprint()
    for value in (0, 1000):
        config = config_with(tmp_path, f"{key} = {value}")
        assert getattr(config.asr, key) == value
        assert config.fingerprint() != default
    for refused in ("-1", "1001", "0.5"):
        with pytest.raises(ConfigFileError, match=key):
            config_with(tmp_path, f"{key} = {refused}")


def test_the_session_and_the_recogniser_get_their_values(tmp_path: Path) -> None:
    config = config_with(tmp_path, "preroll_ms = 120\ntail_pad_ms = 0")
    assert config.session.preroll_ms == 120
    asr = _real_asr(Settings(asr="parakeet"), config)
    assert isinstance(asr, ParakeetASR)
    assert asr._tail_pad.size == 0
    assert asr._lead_pad.size == 4800
