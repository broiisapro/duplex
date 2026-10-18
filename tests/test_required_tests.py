"""The named classic-bug tests from PRD section 12 must exist and must not be skipped.

CI uses this file to guarantee that the tests which pin the project's classic
bug classes stay present as the code grows:

* until Epic 04 the registry **reports** missing node ids and still passes
  (they do not exist yet);
* with ``DUPLEX_REQUIRE_ALL_TESTS=1`` (set in later epics and at ship) a
  missing id **fails** the run;
* an id that is present but marked ``skip``, ``skipif`` or ``xfail`` always
  fails: a required test that never runs provides no guarantee.

The suite is collected in-process through ``pytest.main`` with a small plugin,
which is the only supported way to see each item's markers at collection time.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import pytest

# PRD section 12, "Named classic-bug tests". Keep in PRD order.
REQUIRED_TESTS: tuple[str, ...] = (
    "tests/agent/test_bargein.py::test_bargein_no_stale_audio_after_cancel",
    "tests/agent/test_single_response_per_turn.py::test_vad_flapping_never_double_responds",
    "tests/audio/test_resample.py::test_duration_preserved_16k_24k_48k",
    "tests/tts/test_tts_contract.py::test_frame_duration_matches_sample_rate",
    "tests/eval/test_metrics.py::test_v2v_uses_caller_clock_and_injected_end",
    "tests/agent/test_history.py::test_interrupted_turn_history_truncated_to_played_text",
    "tests/agent/test_tool_policy.py::test_confirm_requires_readback_and_affirmative",
    "tests/agent/test_playback.py::test_playback_lookahead_bounded_200ms",
    "tests/agent/test_session_teardown.py::test_no_tasks_leak_after_close",
    "tests/clinic/test_bookings.py::test_double_confirm_idempotent",
    "tests/tts/test_chunker.py::test_no_split_inside_time_price_abbrev",
)

#: Markers that make a required test not actually execute.
DISALLOWED_MARKERS: frozenset[str] = frozenset({"skip", "skipif", "xfail"})

#: A test that exists in every wave; proves collection returned real data.
SENTINEL_TEST = "tests/test_smoke.py::test_duplex_exposes_a_version"

#: Set to "1" once every required test exists (Epic 04 onward): missing fails.
REQUIRE_ALL_ENV = "DUPLEX_REQUIRE_ALL_TESTS"


@contextlib.contextmanager
def _without_tests_path_entries(tests_dir: str) -> Iterator[None]:
    """Hide ``tests/**`` entries from ``sys.path`` while collecting.

    An outer run in "prepend" import mode puts every test directory on
    ``sys.path``; ``tests/clinic/`` then shadows the editable ``clinic``
    package as a namespace package and imports explode.  The nested
    collection uses ``--import-mode=importlib``, which does not need those
    entries at all, so removing them is safe and the list is restored
    afterwards.
    """
    root = Path(tests_dir).resolve()
    saved = list(sys.path)

    def under_root(entry: str) -> bool:
        if not entry:
            return False
        try:
            resolved = Path(entry).resolve()
        except OSError:
            return False
        return resolved == root or root in resolved.parents

    sys.path[:] = [entry for entry in sys.path if not under_root(entry)]
    try:
        yield
    finally:
        sys.path[:] = saved


class _MarkerCollector:
    """Pytest plugin: records ``nodeid -> marker names`` at collection time."""

    def __init__(self) -> None:
        self.markers: dict[str, tuple[str, ...]] = {}

    @pytest.hookimpl
    def pytest_collection_modifyitems(
        self,
        session: pytest.Session,
        config: pytest.Config,
        items: list[pytest.Item],
    ) -> None:
        for item in items:
            self.markers[item.nodeid] = tuple(marker.name for marker in item.iter_markers())


def collect_test_markers(tests_dir: str = "tests") -> dict[str, tuple[str, ...]]:
    """Collect the suite and return ``nodeid -> marker names`` for every item.

    Runs ``pytest --collect-only`` in-process (test bodies never execute) with
    :class:`_MarkerCollector` attached, and captures its terminal output so
    the registry test stays readable.

    ``--import-mode=importlib`` is required: the default "prepend" mode adds
    every test directory to ``sys.path``, and ``tests/clinic/`` (a directory
    of test modules, not a package) then shadows the editable ``clinic``
    package as a namespace package.  Importlib mode never mutates
    ``sys.path``.
    """
    collector = _MarkerCollector()
    buffer = io.StringIO()
    with (
        _without_tests_path_entries(tests_dir),
        contextlib.redirect_stdout(buffer),
        contextlib.redirect_stderr(buffer),
    ):
        exit_code = pytest.main(
            [
                tests_dir,
                "--collect-only",
                "-q",
                "--no-header",
                "--import-mode=importlib",
                "-p",
                "no:cacheprovider",
            ],
            plugins=[collector],
        )
    if exit_code != 0:
        tail = "\n".join(buffer.getvalue().splitlines()[-20:])
        raise AssertionError(f"test collection failed (pytest exit {exit_code}):\n{tail}")
    return collector.markers


def evaluate_required(
    collected: Mapping[str, Sequence[str]],
    required: Sequence[str] = REQUIRED_TESTS,
) -> tuple[list[str], list[str], dict[str, tuple[str, ...]]]:
    """Split required ids into present, missing, and present-but-marked.

    ``flagged`` maps an id to its disallowed markers; those tests exist but
    would never execute.
    """
    present: list[str] = []
    missing: list[str] = []
    flagged: dict[str, tuple[str, ...]] = {}
    for node_id in required:
        if node_id not in collected:
            missing.append(node_id)
            continue
        present.append(node_id)
        disallowed = tuple(marker for marker in collected[node_id] if marker in DISALLOWED_MARKERS)
        if disallowed:
            flagged[node_id] = disallowed
    return present, missing, flagged


def test_required_tests_registry() -> None:
    """Report the named tests' presence; fail on marked ones (and on missing when required)."""
    collected = collect_test_markers()
    assert SENTINEL_TEST in collected, "collection returned no items - registry cannot be trusted"

    present, missing, flagged = evaluate_required(collected)

    for node_id in present:
        print(f"present: {node_id}")
    for node_id in missing:
        print(f"missing: {node_id}")

    assert not flagged, "required tests are present but marked skip/skipif/xfail: " + ", ".join(
        sorted(flagged)
    )

    require_all = os.environ.get(REQUIRE_ALL_ENV, "").strip() == "1"
    if require_all:
        assert not missing, (
            f"{len(missing)} required tests missing and {REQUIRE_ALL_ENV}=1:\n" + "\n".join(missing)
        )
    else:
        print(
            f"required-tests: {len(present)}/{len(REQUIRED_TESTS)} present; "
            f"{len(missing)} not written yet (set {REQUIRE_ALL_ENV}=1 to require all)"
        )


def test_registry_covers_the_prd_list() -> None:
    """The registry is exactly the PRD section 12 list: 11 named tests, no duplicates."""
    assert len(REQUIRED_TESTS) == 11
    assert len(set(REQUIRED_TESTS)) == 11
    assert all(node_id.startswith("tests/") and "::" in node_id for node_id in REQUIRED_TESTS)


def test_evaluate_required_splits_present_missing_and_flagged() -> None:
    collected = {
        "tests/a.py::test_one": ("asyncio",),
        "tests/b.py::test_two": ("skip",),
        "tests/c.py::test_three": ("parametrize", "xfail"),
        "tests/d.py::test_four": ("skipif",),
    }
    required = [
        "tests/a.py::test_one",
        "tests/b.py::test_two",
        "tests/c.py::test_three",
        "tests/d.py::test_four",
        "tests/e.py::test_five",
    ]
    present, missing, flagged = evaluate_required(collected, required)
    assert present == [
        "tests/a.py::test_one",
        "tests/b.py::test_two",
        "tests/c.py::test_three",
        "tests/d.py::test_four",
    ]
    assert missing == ["tests/e.py::test_five"]
    assert flagged == {
        "tests/b.py::test_two": ("skip",),
        "tests/c.py::test_three": ("xfail",),
        "tests/d.py::test_four": ("skipif",),
    }


def test_evaluate_required_flags_nothing_when_all_present_and_unmarked() -> None:
    collected: dict[str, tuple[str, ...]] = dict.fromkeys(REQUIRED_TESTS, ())
    present, missing, flagged = evaluate_required(collected)
    assert present == list(REQUIRED_TESTS)
    assert missing == []
    assert flagged == {}


def test_evaluate_required_reports_everything_missing_on_empty_collection() -> None:
    present, missing, flagged = evaluate_required({})
    assert present == []
    assert missing == list(REQUIRED_TESTS)
    assert flagged == {}


def test_collection_finds_named_tests_that_already_exist() -> None:
    """The two required tests that exist today are collected (sanity for the collector)."""
    collected = collect_test_markers()
    for node_id in (
        "tests/clinic/test_bookings.py::test_double_confirm_idempotent",
        "tests/tts/test_chunker.py::test_no_split_inside_time_price_abbrev",
    ):
        assert node_id in collected
