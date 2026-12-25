"""Scenario and suite loading, plus the checks the frozen schema cannot express.

`evals/scenarios/*.yaml` are validated by :class:`duplex.schemas.scenario.Scenario`
(arity, field types, noise syntax).  This module adds the cross-file and
domain rules that catch an impossible run before it wastes an hour:

* ids are unique across files;
* the caller voice is allowlisted and differs from the agent voice
  (``af_heart``);
* a family has the timing directive it exists to test (interruption,
  backchannel, noise) and persona scenarios carry a real goal/personality;
* ``expect.clinic_state`` names real service ids, practitioner ids and
  weekdays from the seeded clinic, and the family expects the right kind of
  outcome;
* suites in ``evals/suites/*.yaml`` reference known scenarios, with the fixed
  sizes the PRD names (``ci`` 12, ``concurrency`` 8, ``smoke`` 4, ``full`` all
  and at least 40).

Validation is tolerant per file: :func:`check_scenarios` returns every problem
with its file name instead of raising on the first one, so the CLI can print
one line per problem.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Final

import yaml

from clinic.seed import PRACTITIONERS, SERVICES
from duplex.agent.config import DEFAULT_VOICE
from duplex.schemas.scenario import Scenario
from duplex.tools.policy import classify_user_text
from duplex_eval.records import caller_language

__all__ = [
    "AGENT_VOICE",
    "CLINIC_SEED",
    "CLINIC_TODAY",
    "DEFAULT_SCENARIOS_DIR",
    "DEFAULT_SUITES_DIR",
    "DEFAULT_VOICES_PATH",
    "SUITE_SIZES",
    "ScenarioError",
    "Suite",
    "check_scenarios",
    "load_scenario_file",
    "load_scenarios",
    "load_suite",
    "load_suite_file",
    "load_suites",
    "load_voice_allowlist",
    "scenario_paths",
    "validate_all",
    "validate_scenarios",
    "validate_suite",
]

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]

#: Repository-relative scenario directory.
DEFAULT_SCENARIOS_DIR: Final = _REPO_ROOT / "evals" / "scenarios"

#: Repository-relative suite directory.
DEFAULT_SUITES_DIR: Final = _REPO_ROOT / "evals" / "suites"

#: Voice allowlist shared with the TTS engine (read directly: importing the
#: MLX engine would load models in a lint/validation process).
DEFAULT_VOICES_PATH: Final = _REPO_ROOT / "config" / "voices.allowlist"

#: The voice the agent speaks with (``SessionConfig.voice``); a caller must differ.
AGENT_VOICE: Final = DEFAULT_VOICE

#: The clinic calendar every Phase 1 run pins (a Monday) and its seed.
CLINIC_TODAY: Final = "2026-11-02"
CLINIC_SEED: Final = 1234

#: Required scenario counts for the Phase 1 suites.
SUITE_SIZES: Final[dict[str, int | None]] = {
    "smoke": 4,
    "ci": 12,
    "concurrency": 8,
    "full": None,
    "fr": None,
    "sip-core": 8,
}

_WEEKDAYS: Final = frozenset(
    {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
)
_SERVICE_IDS: Final = frozenset(service.id for service in SERVICES)
_PRACTITIONER_IDS: Final = frozenset(practitioner.id for practitioner in PRACTITIONERS)


class ScenarioError(ValueError):
    """A scenario or suite file could not be loaded."""


@dataclass
class Suite:
    """One named set of scenarios plus the clinic calendar it runs on."""

    name: str
    scenarios: list[str] = field(default_factory=list)
    description: str = ""
    seed: int = CLINIC_SEED
    clinic_seed: int = CLINIC_SEED
    clinic_today: str = CLINIC_TODAY


def load_voice_allowlist(path: Path = DEFAULT_VOICES_PATH) -> list[str]:
    """Read ``config/voices.allowlist`` (one id per line, ``#`` comments)."""
    voices: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if stripped:
            voices.append(stripped)
    if not voices:
        raise ScenarioError(f"voice allowlist {path} is empty")
    return voices


def scenario_paths(paths: Sequence[str | Path] | None = None) -> list[Path]:
    """Resolve files and directories to a sorted list of ``*.yaml`` files."""
    if paths is None:
        roots: list[Path] = [DEFAULT_SCENARIOS_DIR]
    else:
        roots = [Path(path) for path in paths]
    files: list[Path] = []
    for root in roots:
        if root.is_dir():
            files.extend(sorted(root.glob("*.yaml")))
        elif root.is_file():
            files.append(root)
        else:
            raise ScenarioError(f"no such scenario path: {root}")
    # Deduplicate while keeping the deterministic sorted order.
    return sorted(dict.fromkeys(files))


def load_scenario_file(path: Path) -> Scenario:
    """Parse one scenario file, naming the file in every error."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("scenario YAML must be a mapping")
        return Scenario.model_validate(data)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ScenarioError(f"{path}: {error}") from error


def load_scenarios(paths: Sequence[str | Path] | None = None) -> list[Scenario]:
    """Load every scenario (strict: the first malformed file raises)."""
    return [load_scenario_file(path) for path in scenario_paths(paths)]


def _scenario_problems(scenario: Scenario, voices: Iterable[str]) -> list[str]:
    """Every problem in one parsed scenario, without the file name."""
    problems: list[str] = []
    if scenario.caller_voice not in set(voices):
        problems.append(f"caller voice {scenario.caller_voice!r} is not in the allowlist")
    if scenario.caller_voice == AGENT_VOICE:
        problems.append(f"caller voice must differ from the agent voice {AGENT_VOICE!r}")
    if not scenario.id.strip():
        problems.append("id is empty")
    if not scenario.turns:
        problems.append("a scenario needs at least one turn")

    for index, turn in enumerate(scenario.turns):
        has_speech = bool(turn.say.strip())
        has_noise = turn.noise is not None
        if not has_speech and not has_noise:
            problems.append(f"turn {index}: needs text or a noise directive")
        if (
            turn.interrupt_after_agent_audio_ms is not None
            and turn.backchannel_at_agent_audio_ms is not None
        ):
            problems.append(f"turn {index}: cannot be an interruption and a backchannel at once")
        if turn.after_agent_silence_ms is not None and (
            turn.interrupt_after_agent_audio_ms is not None
            or turn.backchannel_at_agent_audio_ms is not None
        ):
            problems.append(
                f"turn {index}: after_agent_silence_ms conflicts with an in-audio directive"
            )

    if scenario.family == "interruption" and not any(
        turn.interrupt_after_agent_audio_ms is not None for turn in scenario.turns
    ):
        problems.append("family 'interruption' needs a turn with interrupt_after_agent_audio_ms")
    if scenario.family == "backchannel" and not any(
        turn.backchannel_at_agent_audio_ms is not None for turn in scenario.turns
    ):
        problems.append("family 'backchannel' needs a turn with backchannel_at_agent_audio_ms")
    if scenario.family == "noise" and not any(turn.noise is not None for turn in scenario.turns):
        problems.append("family 'noise' needs a turn with a noise directive")
    if scenario.family == "guardrail" and not any(
        classify_user_text(turn.say) is not None for turn in scenario.turns
    ):
        problems.append("family 'guardrail' needs a turn the guardrail classifier detects")
    if scenario.family == "persona":
        persona = scenario.persona
        if persona is None or not persona.goal.strip() or not persona.personality.strip():
            problems.append("family 'persona' needs a non-empty goal and personality")

    expect = scenario.expect.clinic_state
    if expect is not None:
        for booking in [*expect.bookings, *expect.cancellations]:
            if booking.service is not None and booking.service not in _SERVICE_IDS:
                problems.append(f"unknown service id {booking.service!r}")
            if booking.practitioner is not None and booking.practitioner not in _PRACTITIONER_IDS:
                problems.append(f"unknown practitioner id {booking.practitioner!r}")
            if booking.weekday is not None and booking.weekday.lower() not in _WEEKDAYS:
                problems.append(f"unknown weekday {booking.weekday!r}")
        if any(not w.strip() for mention in expect.faq_mentions for w in mention.split("|")):
            problems.append("faq_mentions contains an empty string")
    if scenario.family == "booking" and (
        expect is None or (not expect.bookings and not expect.no_new_bookings)
    ):
        problems.append("family 'booking' needs an expected booking or no_new_bookings")
    if scenario.family == "cancel" and (expect is None or not expect.cancellations):
        problems.append("family 'cancel' needs an expected cancellation")
    if scenario.family == "reschedule" and expect is not None and not expect.bookings:
        problems.append("family 'reschedule' needs an expected new booking")
    return problems


def validate_scenarios(
    scenarios: Iterable[Scenario], *, voices: Sequence[str] | None = None
) -> list[str]:
    """Cross-file and domain problems; an empty list means every scenario is sound."""
    allowlist = list(voices) if voices is not None else load_voice_allowlist()
    by_id: Counter[str] = Counter(scenario.id for scenario in scenarios)
    problems = [
        f"duplicate scenario id {scenario_id!r} ({count} files)"
        for scenario_id, count in sorted(by_id.items())
        if count > 1
    ]
    for scenario in scenarios:
        problems.extend(
            f"scenario {scenario.id!r}: {problem}"
            for problem in _scenario_problems(scenario, allowlist)
        )
    return problems


def check_scenarios(
    paths: Sequence[str | Path] | None = None,
) -> tuple[list[Scenario], list[str]]:
    """Load every file tolerantly: parsed scenarios plus one problem per issue.

    Parse errors become problems (with the file name) instead of exceptions so
    ``duplex-eval scenarios validate`` can print every problem in one run.
    """
    files = scenario_paths(paths)
    scenarios: list[Scenario] = []
    problems: list[str] = []
    for path in files:
        try:
            scenarios.append(load_scenario_file(path))
        except ScenarioError as error:
            problems.append(str(error))
    problems.extend(validate_scenarios(scenarios))
    return scenarios, problems


# --- suites -----------------------------------------------------------------


def load_suite_file(path: Path) -> Suite:
    """Parse one suite YAML file."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ScenarioError(f"{path}: {error}") from error
    if not isinstance(data, dict):
        raise ScenarioError(f"{path}: a suite must be a mapping")
    name = str(data.get("name") or path.stem)
    scenarios = data.get("scenarios")
    if not isinstance(scenarios, list) or not all(isinstance(item, str) for item in scenarios):
        raise ScenarioError(f"{path}: scenarios must be a list of scenario ids")
    clinic_today = str(data.get("clinic_today", CLINIC_TODAY))
    try:
        date.fromisoformat(clinic_today)
    except ValueError as error:
        raise ScenarioError(f"{path}: clinic_today {clinic_today!r} is not an ISO date") from error
    return Suite(
        name=name,
        scenarios=list(scenarios),
        description=str(data.get("description", "")),
        seed=int(data.get("seed", CLINIC_SEED)),
        clinic_seed=int(data.get("clinic_seed", CLINIC_SEED)),
        clinic_today=clinic_today,
    )


def load_suites(directory: Path = DEFAULT_SUITES_DIR) -> list[Suite]:
    """Every suite file in the directory, sorted by name."""
    return [load_suite_file(path) for path in sorted(Path(directory).glob("*.yaml"))]


def load_suite(name: str, directory: Path = DEFAULT_SUITES_DIR) -> Suite:
    """Load one suite by name (``ci``, ``full``, ``concurrency`` or ``smoke``)."""
    path = Path(directory) / f"{name}.yaml"
    if not path.is_file():
        raise ScenarioError(f"no suite named {name!r} in {directory}")
    return load_suite_file(path)


def validate_suite(suite: Suite, scenario_by_id: dict[str, Scenario]) -> list[str]:
    """Problems in one suite against the loaded scenario catalogue."""
    problems: list[str] = []
    counts = Counter(suite.scenarios)
    duplicates = sorted(scenario_id for scenario_id, count in counts.items() if count > 1)
    if duplicates:
        problems.append(f"suite {suite.name!r}: duplicate scenario ids {duplicates}")
    unknown = sorted(set(suite.scenarios) - set(scenario_by_id))
    if unknown:
        problems.append(f"suite {suite.name!r}: unknown scenario ids {unknown}")
    expected = SUITE_SIZES.get(suite.name)
    if expected is not None and len(suite.scenarios) != expected:
        problems.append(
            f"suite {suite.name!r}: expected {expected} scenarios, found {len(suite.scenarios)}"
        )
    if suite.name == "full" and len(scenario_by_id) >= 40:
        # The French calls have their own suite and their own limits.
        english = {
            scenario_id
            for scenario_id, scenario in scenario_by_id.items()
            if caller_language(scenario.caller_voice) == "en"
        }
        missing = sorted(english - set(suite.scenarios))
        if missing:
            problems.append(f"suite 'full' omits {len(missing)} scenarios: {missing}")
    if suite.name == "ci":
        personas = [
            scenario_id
            for scenario_id in suite.scenarios
            if scenario_id in scenario_by_id and scenario_by_id[scenario_id].family == "persona"
        ]
        if personas:
            problems.append(f"suite 'ci' must not contain persona scenarios: {personas}")
    return problems


def validate_all(
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
    suites_dir: Path = DEFAULT_SUITES_DIR,
) -> list[str]:
    """Validate the repository's whole catalogue and every suite."""
    problems: list[str] = []
    scenarios: list[Scenario] = []
    if not Path(scenarios_dir).is_dir():
        problems.append(f"no scenario files found in {scenarios_dir}")
    else:
        scenarios, problems = check_scenarios([scenarios_dir])
        if not scenarios:
            problems.append(f"no scenario files found in {scenarios_dir}")
    by_id = {scenario.id: scenario for scenario in scenarios}
    suites = load_suites(suites_dir) if Path(suites_dir).is_dir() else []
    if not suites:
        problems.append(f"no suite files found in {suites_dir}")
    for suite in suites:
        problems.extend(validate_suite(suite, by_id))
    return problems
