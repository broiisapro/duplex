"""``duplex-eval synth-cache``: export a suite's caller utterances as FLAC.

Linux CI has no Kokoro model, so the eval suite's caller audio is synthesized
once on a Mac and committed under ``evals/fixtures/audio/ci/`` with a manifest;
``full/`` next to it holds the clips of the other scenarios. :class:`duplex_eval.synth.CallerSynth` consumes that export
transparently (cache -> export -> TTS). The manifest maps the same cache key
the synth uses -- text, voice, pinned Kokoro revision, sample rate, seed -- to
a FLAC file and its exact speech bounds.

Suite input is a YAML file (a single scenario, a list of scenarios, or a list
of ids) or a suite name resolved under ``evals/suites/<name>.yaml``. Once the
scenario loader lands, the same command accepts the loader's suite names.
"""

from __future__ import annotations

import json
from collections.abc import Container
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

if TYPE_CHECKING:
    from duplex.schemas.scenario import Scenario
    from duplex_eval.synth import CallerSynthesizer

#: Repository root (``src/duplex_eval/cli/synth_cache.py`` -> four parents).
REPO_ROOT = Path(__file__).resolve().parents[3]
SCENARIOS_DIR = REPO_ROOT / "evals" / "scenarios"
SUITES_DIR = REPO_ROOT / "evals" / "suites"
DEFAULT_EXPORT = REPO_ROOT / "evals" / "fixtures" / "audio" / "ci"
#: Total export budget from the issue: 5 MiB.
DEFAULT_MAX_MIB = 5.0
MIB = 1024 * 1024
#: The lock to hold; ``None`` is the machine's one. A test uses its own file.
GPU_LOCK_PATH: Path | None = None


class SuiteError(ValueError):
    """The suite file or scenario reference could not be loaded."""


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Outcome of one export run."""

    n_clips: int
    total_bytes: int
    directory: Path
    manifest_path: Path

    @property
    def total_mib(self) -> float:
        return self.total_bytes / MIB


def _yaml_load(path: Path) -> Any:
    import yaml

    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        msg = f"cannot read suite file {path}: {exc}"
        raise SuiteError(msg) from exc


def _scenario_from_dict(data: dict[str, Any], base_dir: Path) -> Scenario:
    from duplex.schemas.scenario import Scenario

    if "turns" in data:
        try:
            return Scenario.model_validate(data)
        except ValueError as exc:
            msg = f"invalid scenario {data.get('id', '<inline>')!r}: {exc}"
            raise SuiteError(msg) from exc
    identifier = data.get("id")
    if isinstance(identifier, str):
        return _scenario_by_id(identifier, base_dir)
    msg = f"scenario entry {data!r} has neither 'turns' nor 'id'"
    raise SuiteError(msg)


def _scenario_by_id(identifier: str, base_dir: Path) -> Scenario:
    from duplex.schemas.scenario import load_scenario_file

    candidate = Path(identifier)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    if candidate.suffix not in {".yaml", ".yml"}:
        candidate = candidate.with_name(f"{candidate.name}.yaml")
    if not candidate.exists():
        candidate = SCENARIOS_DIR / f"{identifier}.yaml"
    if not candidate.exists():
        msg = f"scenario {identifier!r} not found (looked under {SCENARIOS_DIR})"
        raise SuiteError(msg)
    try:
        return load_scenario_file(str(candidate))
    except ValueError as exc:
        msg = f"invalid scenario {identifier!r}: {exc}"
        raise SuiteError(msg) from exc


def _resolve_suite_path(suite: str) -> Path:
    candidate = Path(suite)
    if candidate.exists():
        return candidate
    if (SUITES_DIR / f"{suite}.yaml").exists():
        return SUITES_DIR / f"{suite}.yaml"
    msg = (
        f"suite {suite!r} not found: pass a YAML path or a name under {SUITES_DIR} "
        "(the suite catalogue lands with the eval scenarios)"
    )
    raise SuiteError(msg)


def load_suite_scenarios(suite: str | Path) -> list[Scenario]:
    """Load the scenarios a suite names, in deterministic order.

    Accepted YAML shapes: one scenario (has ``turns``), a list of scenarios,
    ``{"scenarios": [...]}`` where each entry is a full scenario or an id, or
    a single id string. Ids resolve against ``evals/scenarios/<id>.yaml``.
    """
    from duplex.schemas.scenario import Scenario

    path = _resolve_suite_path(str(suite))
    data = _yaml_load(path)
    if isinstance(data, dict) and "turns" in data:
        try:
            return [Scenario.model_validate(data)]
        except ValueError as exc:
            msg = f"invalid scenario in {path}: {exc}"
            raise SuiteError(msg) from exc
    entries: Any
    if isinstance(data, dict):
        entries = data.get("scenarios")
        if entries is None:
            msg = f"suite {path} has no 'scenarios' list and is not a scenario"
            raise SuiteError(msg)
    elif isinstance(data, list):
        entries = data
    elif isinstance(data, str):
        entries = [data]
    else:
        msg = f"suite {path} must be a mapping or a list"
        raise SuiteError(msg)
    scenarios: list[Scenario] = []
    for entry in entries:
        if isinstance(entry, str):
            scenarios.append(_scenario_by_id(entry, SCENARIOS_DIR))
        elif isinstance(entry, dict):
            scenarios.append(_scenario_from_dict(entry, SCENARIOS_DIR))
        else:
            msg = f"suite entry {entry!r} must be an id string or a mapping"
            raise SuiteError(msg)
    return scenarios


def default_export_dir(suite: str | Path) -> Path:
    """Where a suite's caller audio is exported when ``--export`` is omitted.

    ``ci`` keeps the committed location; every other suite gets its own
    directory so a local full-suite export cannot overwrite the ci fixtures.
    """
    name = Path(str(suite)).stem
    return DEFAULT_EXPORT if name == "ci" else REPO_ROOT / "evals" / "fixtures" / "audio" / name


def _committed_keys(export_dir: Path) -> set[str]:
    """The keys of the ci clips, which no other export has to hold again."""
    from duplex_eval.synth import load_manifest

    if export_dir.resolve() == DEFAULT_EXPORT:
        return set()
    return set(load_manifest(DEFAULT_EXPORT)["clips"])


def suite_utterances(scenarios: list[Scenario]) -> list[tuple[str, int, str, str]]:
    """Unique ``(scenario_id, turn_index, text, voice)`` caller utterances.

    Persona scenarios are skipped: their caller utterances come from the
    persona LLM at call time, so there is nothing to pre-synthesize and the
    persona caller synthesizes on the fly.
    """
    seen: set[tuple[str, str]] = set()
    items: list[tuple[str, int, str, str]] = []
    for scenario in sorted(scenarios, key=lambda item: item.id):
        if scenario.persona is not None:
            continue
        for index, turn in enumerate(scenario.turns):
            text = turn.say.strip()
            if not text:
                continue
            pair = (text, scenario.caller_voice)
            if pair in seen:
                continue
            seen.add(pair)
            items.append((scenario.id, index, text, scenario.caller_voice))
    return items


async def export_suite(
    suite: str | Path,
    out_dir: Path,
    synth: CallerSynthesizer,
    *,
    max_bytes: int = int(DEFAULT_MAX_MIB * MIB),
    leave_out: Container[str] = (),
) -> ExportResult:
    """Synthesize every utterance of ``suite`` and write FLAC + manifest.

    ``leave_out`` holds the cache keys of clips that another export has already.
    """
    scenarios = load_suite_scenarios(suite)
    items = suite_utterances(scenarios)
    rendered: list[tuple[str, int, str, Any]] = []
    for scenario_id, turn_index, text, voice in items:
        clip = await synth.synthesize(text, voice)
        if clip.cache_key not in leave_out:
            rendered.append((scenario_id, turn_index, text, clip))
    return _write_export(
        rendered,
        out_dir,
        suite_name=Path(str(suite)).stem,
        revision=synth.model_revision,
        seed=synth.seed,
        max_bytes=max_bytes,
    )


def _write_export(
    rendered: list[tuple[str, int, str, Any]],
    out_dir: Path,
    *,
    suite_name: str,
    revision: str,
    seed: int,
    max_bytes: int,
) -> ExportResult:
    """Write rendered clips as FLAC plus the deterministic manifest."""
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    clips: dict[str, Any] = {}
    total = 0
    for scenario_id, turn_index, text, clip in rendered:
        key = clip.cache_key
        if key in clips:
            continue
        filename = f"{len(clips):03d}_{scenario_id}_{turn_index:02d}.flac"
        target = out_dir / filename
        sf.write(str(target), clip.pcm, clip.sample_rate, format="FLAC", subtype="PCM_16")
        total += target.stat().st_size
        clips[key] = {
            "file": filename,
            "text": text,
            "voice": clip.voice,
            "sample_rate": clip.sample_rate,
            "speech_start_sample": clip.speech_start_sample,
            "speech_end_sample": clip.speech_end_sample,
            "n_samples": clip.n_samples,
        }
    manifest = {
        "version": 1,
        "producer": "duplex-eval synth-cache",
        "suite": suite_name,
        "sample_rate": 16_000,
        "revision": revision,
        "seed": seed,
        "clips": clips,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    total += manifest_path.stat().st_size
    return ExportResult(
        n_clips=len(clips),
        total_bytes=total,
        directory=out_dir,
        manifest_path=manifest_path,
    )


def synth_cache_command(
    suite: Annotated[
        str,
        typer.Option(
            "--suite",
            help="Suite name under evals/suites/ or a YAML path (single scenario or list).",
        ),
    ] = "ci",
    export: Annotated[
        Path | None,
        typer.Option(
            "--export",
            help=(
                "Directory for the FLAC files and manifest.json "
                "(default: evals/fixtures/audio/<suite>, so a full export never "
                "overwrites the committed ci export)."
            ),
        ),
    ] = None,
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Where rendered caller clips are cached."),
    ] = Path(".cache/duplex-eval/synth"),
    max_mib: Annotated[
        float,
        typer.Option("--max-mib", help="Fail when the export exceeds this size."),
    ] = DEFAULT_MAX_MIB,
    model_revision: Annotated[
        str | None,
        typer.Option("--model-revision", help="Override the pinned Kokoro revision in the key."),
    ] = None,
) -> None:
    """Synthesize a suite's caller utterances to FLAC for CI playback."""

    try:
        scenarios = load_suite_scenarios(suite)
    except SuiteError as exc:
        typer.echo(f"synth-cache: {exc}", err=True)
        raise typer.Exit(1) from exc
    if not suite_utterances(scenarios):
        typer.echo(f"synth-cache: suite {suite!r} has no caller utterances", err=True)
        raise typer.Exit(1)
    export_dir = export or default_export_dir(suite)

    import asyncio

    from duplex.models.gpu_lock import GpuLock
    from duplex.tts.kokoro_mlx import KokoroTTS
    from duplex_eval.synth import CallerSynth

    # Kokoro is a real model: serialize with every other real-model process.
    with GpuLock(GPU_LOCK_PATH):
        tts = KokoroTTS()
        synth = CallerSynth(
            tts,
            cache_dir,
            model_revision=model_revision,
            export_dir=export_dir,
            use_export=False,
        )
        result = asyncio.run(
            export_suite(
                suite,
                export_dir,
                synth,
                max_bytes=int(max_mib * MIB),
                leave_out=_committed_keys(export_dir),
            )
        )
    typer.echo(
        f"SYNTH-CACHE: {result.n_clips} clips, {result.total_mib:.2f} MiB -> {result.directory}"
    )
    if result.total_bytes > int(max_mib * MIB):
        typer.echo(
            f"synth-cache: export is {result.total_mib:.2f} MiB, over the {max_mib:.1f} MiB "
            "budget; shorten the suite or lower the sample count",
            err=True,
        )
        raise typer.Exit(1)
