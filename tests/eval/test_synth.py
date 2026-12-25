"""Caller synthesis: exact speech bounds, cache keys, exports and the fake."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from duplex.core.cancel import CancelToken
from duplex.core.types import AudioFrame
from duplex.models.gpu_lock import GpuLock, GpuLockTimeout
from duplex.testing.fakes import FakeTTS
from duplex.testing.fixtures import silence_pcm, tone_pcm
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.cli.synth_cache import (
    DEFAULT_EXPORT,
    default_export_dir,
    export_suite,
    load_suite_scenarios,
    suite_utterances,
)
from duplex_eval.synth import (
    AGENT_VOICE,
    FAKE_CALLER_MS_PER_WORD,
    PAD_MS,
    SAMPLE_RATE,
    CallerClip,
    CallerSynth,
    CallerSynthError,
    FakeCallerSynth,
    cache_key,
    kokoro_revision,
    trim_to_speech,
)

PAD_SAMPLES = SAMPLE_RATE * PAD_MS // 1000


class CountingTTS:
    """A :class:`FakeTTS` wrapper that counts synthesis calls."""

    sample_rate = 24000

    def __init__(self) -> None:
        self.inner = FakeTTS()
        self.calls = 0

    def voices(self) -> list[str]:
        return self.inner.voices()

    def synthesize(self, text: str, voice: str, cancel: CancelToken) -> AsyncIterator[AudioFrame]:
        self.calls += 1
        return self.inner.synthesize(text, voice, cancel)


def test_trim_is_exact_padded_and_frame_aligned() -> None:
    speech = tone_pcm(SAMPLE_RATE // 2, sample_rate=SAMPLE_RATE)
    pcm = np.concatenate((silence_pcm(SAMPLE_RATE // 5), speech, silence_pcm(SAMPLE_RATE // 3)))
    padded, start, end = trim_to_speech(pcm)

    assert start == PAD_SAMPLES
    assert end == PAD_SAMPLES + SAMPLE_RATE // 2
    assert padded.size % 320 == 0
    assert np.all(padded[:start] == 0)
    assert np.all(padded[end:] == 0)
    assert np.array_equal(padded[start:end], speech)


def test_trim_rejects_an_all_silent_buffer() -> None:
    with pytest.raises(ValueError, match="no speech"):
        trim_to_speech(silence_pcm(SAMPLE_RATE))


def test_cache_key_covers_every_input() -> None:
    base = cache_key("hi", "am_adam", model_revision="rev-a")
    assert base == cache_key("hi", "am_adam", model_revision="rev-a")
    assert base != cache_key("hello", "am_adam", model_revision="rev-a")
    assert base != cache_key("hi", "am_michael", model_revision="rev-a")
    assert base != cache_key("hi", "am_adam", model_revision="rev-b")
    assert base != cache_key("hi", "am_adam", model_revision="rev-a", sample_rate=24000)
    assert base != cache_key("hi", "am_adam", model_revision="rev-a", seed=7)


async def test_synth_renders_at_16k_and_reuses_the_cache(tmp_path: Path) -> None:
    tts = CountingTTS()
    synth = CallerSynth(tts, tmp_path, model_revision="test-rev", export_dir=None)

    clip = await synth.synthesize("book me in", "am_adam")
    assert clip.sample_rate == SAMPLE_RATE
    assert clip.pcm.dtype == np.int16
    assert clip.speech_start_sample == PAD_SAMPLES
    assert clip.speech_end_sample > clip.speech_start_sample
    assert clip.pcm.size % 320 == 0
    assert np.all(clip.pcm[: clip.speech_start_sample] == 0)
    assert tts.calls == 1
    assert synth.synthesized == 1

    again = await synth.synthesize("book me in", "am_adam")
    assert tts.calls == 1, "a cache hit must not call the TTS"
    assert synth.cache_hits == 1
    assert np.array_equal(again.pcm, clip.pcm)
    assert again.speech_start_sample == clip.speech_start_sample
    assert again.speech_end_sample == clip.speech_end_sample


async def test_cache_is_shared_between_instances(tmp_path: Path) -> None:
    first = CallerSynth(CountingTTS(), tmp_path, model_revision="rev", export_dir=None)
    clip = await first.synthesize("hello", "am_michael")

    offline = CallerSynth(None, tmp_path, model_revision="rev", export_dir=None)
    cached = await offline.synthesize("hello", "am_michael")
    assert cached.source == "cache"
    assert np.array_equal(cached.pcm, clip.pcm)
    assert cached.speech_end_sample == clip.speech_end_sample


async def test_offline_without_cache_or_export_errors_clearly(tmp_path: Path) -> None:
    synth = CallerSynth(None, tmp_path, model_revision="rev", export_dir=None)
    with pytest.raises(CallerSynthError, match="synth-cache"):
        await synth.synthesize("anything", "am_adam")


@pytest.mark.parametrize("factory", [CallerSynth, FakeCallerSynth])
async def test_agent_voice_is_refused(tmp_path: Path, factory: type) -> None:
    synth = (
        CallerSynth(FakeTTS(), tmp_path, model_revision="rev", export_dir=None)
        if factory is CallerSynth
        else FakeCallerSynth()
    )
    with pytest.raises(ValueError, match="agent voice"):
        await synth.synthesize("hello", AGENT_VOICE)


async def test_unknown_voice_is_refused_by_the_tts_allowlist(tmp_path: Path) -> None:
    synth = CallerSynth(FakeTTS(), tmp_path, model_revision="rev", export_dir=None)
    with pytest.raises(ValueError, match="unknown caller voice"):
        await synth.synthesize("hello", "zz_nobody")


async def test_fake_synth_is_deterministic_and_60ms_per_word() -> None:
    fake = FakeCallerSynth()
    clip = await fake.synthesize("one two three four", "am_adam")
    expected_speech = round(4 * FAKE_CALLER_MS_PER_WORD * SAMPLE_RATE / 1000)
    assert clip.speech_end_sample - clip.speech_start_sample == pytest.approx(
        expected_speech, abs=160
    )
    again = await fake.synthesize("one two three four", "am_adam")
    assert np.array_equal(clip.pcm, again.pcm)
    # Different words -> different audio.
    other = await fake.synthesize("one two three", "am_adam")
    assert other.pcm.size != clip.pcm.size


def _suite_yaml() -> str:
    return """
scenarios:
  - id: booking_basic
    family: booking
    caller_voice: am_adam
    turns:
      - say: "I'd like to book an appointment."
      - say: "Tuesday afternoon would be great."
  - id: faq_hours
    family: faq
    caller_voice: bf_emma
    turns:
      - say: "What are your hours on Saturday?"
"""


async def test_export_suite_writes_flac_and_manifest_then_synth_reads_it(
    tmp_path: Path,
) -> None:
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(_suite_yaml(), encoding="utf-8")
    out_dir = tmp_path / "export"
    exporter = FakeCallerSynth()

    result = await export_suite(suite_path, out_dir, exporter, max_bytes=5 * 1024 * 1024)

    assert result.n_clips == 3
    assert result.manifest_path.exists()
    flacs = sorted(out_dir.glob("*.flac"))
    assert len(flacs) == 3
    assert result.total_bytes <= 5 * 1024 * 1024

    scenarios = load_suite_scenarios(suite_path)
    assert [scenario.id for scenario in scenarios] == ["booking_basic", "faq_hours"]
    assert len(suite_utterances(scenarios)) == 3

    offline = CallerSynth(
        None,
        tmp_path / "cache",
        model_revision=exporter.model_revision,
        export_dir=out_dir,
    )
    clip = await offline.synthesize("What are your hours on Saturday?", "bf_emma")
    assert clip.source == "export"
    assert clip.sample_rate == SAMPLE_RATE
    assert clip.text == "What are your hours on Saturday?"
    assert clip.voice == "bf_emma"
    assert clip.speech_start_sample == PAD_SAMPLES
    expected = await exporter.synthesize("What are your hours on Saturday?", "bf_emma")
    assert clip.speech_end_sample == expected.speech_end_sample
    # The export is cached, so a fresh instance does not need the manifest.
    cached = await offline.synthesize("What are your hours on Saturday?", "bf_emma")
    assert cached.source == "cache"


async def test_export_within_a_size_budget(tmp_path: Path) -> None:
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(_suite_yaml(), encoding="utf-8")
    result = await export_suite(
        suite_path, tmp_path / "small", FakeCallerSynth(), max_bytes=1024 * 1024
    )
    assert result.total_bytes < 1024 * 1024


def test_synth_cache_command_is_registered_and_lists_options() -> None:
    result = CliRunner().invoke(duplex_eval_app, ["synth-cache", "--help"])
    assert result.exit_code == 0, result.output
    # Rich forces colour when CI=true is set, so strip its escape sequences.
    help_text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--suite" in help_text
    assert "--export" in help_text


def test_synth_cache_command_writes_a_working_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import duplex.tts.kokoro_mlx as kokoro
    import duplex_eval.cli.synth_cache as command

    # A lock of its own: the machine's one belongs to the real-model runs.
    lock = tmp_path / "gpu.lock"
    taken: list[bool] = []

    class LockCheckingTTS(FakeTTS):
        def __init__(self) -> None:
            super().__init__()
            with pytest.raises(GpuLockTimeout):
                GpuLock(lock).acquire(timeout=0.0)
            taken.append(True)

    monkeypatch.setattr(command, "GPU_LOCK_PATH", lock)
    monkeypatch.setattr(kokoro, "KokoroTTS", LockCheckingTTS)
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(_suite_yaml(), encoding="utf-8")
    out_dir = tmp_path / "export"
    result = CliRunner().invoke(
        duplex_eval_app,
        [
            "synth-cache",
            "--suite",
            str(suite_path),
            "--export",
            str(out_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert taken == [True]
    assert (out_dir / "manifest.json").is_file()
    assert len(list(out_dir.glob("*.flac"))) == 3
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 0
    assert all("speech_start_sample" in entry for entry in manifest["clips"].values())


async def test_committed_ci_export_loads_offline(tmp_path: Path) -> None:
    from duplex_eval.cli.synth_cache import DEFAULT_EXPORT

    manifest_path = DEFAULT_EXPORT / "manifest.json"
    assert manifest_path.is_file(), "run `duplex-eval synth-cache --suite ci`"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["clips"]
    total = sum(
        (DEFAULT_EXPORT / entry["file"]).stat().st_size for entry in manifest["clips"].values()
    )
    total += manifest_path.stat().st_size
    assert total <= 5 * 1024 * 1024
    first = next(iter(manifest["clips"].values()))
    synth = CallerSynth(
        None,
        tmp_path / "cache",
        model_revision=manifest["revision"],
        export_dir=DEFAULT_EXPORT,
    )
    clip = await synth.synthesize(first["text"], first["voice"])
    assert clip.source == "export"
    assert clip.speech_start_sample == first["speech_start_sample"]
    assert clip.speech_end_sample == first["speech_end_sample"]


async def test_a_second_export_holds_only_what_the_first_does_not(tmp_path: Path) -> None:
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(_suite_yaml(), encoding="utf-8")
    items = suite_utterances(load_suite_scenarios(suite_path))
    exporter = CallerSynth(FakeTTS(), tmp_path / "exporter", export_dir=None)
    first, second = tmp_path / "first", tmp_path / "second"
    shared = exporter.key_for(items[0][2], items[0][3])
    others = {exporter.key_for(text, voice) for _, _, text, voice in items[1:]}
    await export_suite(suite_path, first, exporter, leave_out=others)
    result = await export_suite(suite_path, second, exporter, leave_out={shared})
    assert result.n_clips == len(items) - 1

    both = CallerSynth(None, tmp_path / "cache", export_dir=(first, second))
    for _, _, text, voice in items:
        assert (await both.synthesize(text, voice)).source == "export"
    alone = CallerSynth(None, tmp_path / "other-cache", export_dir=second)
    with pytest.raises(CallerSynthError, match="no cached or exported"):
        await alone.synthesize(items[0][2], items[0][3])


@pytest.mark.parametrize("suite", ["full", "fr"])
async def test_every_scripted_caller_can_speak_without_the_voice_model(
    suite: str, tmp_path: Path
) -> None:
    synth = CallerSynth(None, tmp_path / "cache")
    for _scenario, _turn, text, voice in suite_utterances(load_suite_scenarios(suite)):
        clip = await synth.synthesize(text, voice)
        assert (clip.source, clip.text, clip.voice) == ("export", text, voice)


def test_kokoro_revision_reads_the_lock() -> None:
    revision = kokoro_revision()
    assert revision != "unknown"
    assert len(revision) == 40


def test_clip_reports_last_speech_sample() -> None:
    clip = CallerClip(
        text="x",
        voice="am_adam",
        pcm=np.zeros(1000, dtype=np.int16),
        speech_start_sample=10,
        speech_end_sample=20,
    )
    assert clip.n_samples == 1000
    assert clip.speech_duration_s == pytest.approx(10 / SAMPLE_RATE)
    assert clip.duration_s == pytest.approx(1000 / SAMPLE_RATE)
    assert clip.frame_offsets()[:2] == [0, 320]


def test_full_suite_export_skips_personas() -> None:
    scenarios = load_suite_scenarios("full")
    assert len(scenarios) == 48
    persona_ids = {scenario.id for scenario in scenarios if scenario.persona is not None}
    assert persona_ids

    items = suite_utterances(scenarios)
    assert items
    assert not persona_ids & {scenario_id for scenario_id, _index, _text, _voice in items}
    assert len({scenario_id for scenario_id, _index, _text, _voice in items}) == 42


def test_default_export_dir_keeps_ci_and_gives_each_suite_its_own() -> None:
    assert default_export_dir("ci") == DEFAULT_EXPORT
    full = default_export_dir("full")
    assert full != DEFAULT_EXPORT
    assert full.name == "full"
    assert full.parent.name == "audio"
