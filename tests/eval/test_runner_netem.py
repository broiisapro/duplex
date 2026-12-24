"""Calls from a container with a bad network: the profiles, the proof, the results.

The containers themselves only run in the on-demand workflow. Here is
everything around them: reading what ``ping`` and ``tc`` print, refusing a
network that isn't what it claims to be, and the files ``duplex-eval check``
reads.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from duplex.schemas.eval_summary import EvalSummary
from duplex_eval.check import check_summary, load_thresholds
from duplex_eval.records import CallRecord, RunMeta, load_calls
from duplex_eval.report import compute_summary, load_summary, write_run
from duplex_eval.runner import load_suite_plan
from duplex_eval.testing import SyntheticProfile, synthetic_call_record

ROOT = Path(__file__).resolve().parents[2]
NETEM = ROOT / "infra" / "netem"
SCENARIOS = load_suite_plan("smoke").by_id()
SHA = "a" * 40
LIMITS = load_thresholds(ROOT / "evals" / "thresholds" / "phase3-netem.toml")


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("infra_netem", NETEM / "netem.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


netem = _load()


def _ping_output(received: int, times: str = "0.041/0.060/0.900/0.020") -> str:
    lost = f"{100 * (10_000 - received) / 10_000:g}"
    return (
        "PING 172.18.0.3 (172.18.0.3) 56(84) bytes of data.\n\n"
        "--- 172.18.0.3 ping statistics ---\n"
        f"10000 packets transmitted, {received} received, {lost}% packet loss, time 10876ms\n"
        f"rtt min/avg/max/mdev = {times} ms, pipe 9\n"
    )


# --- the profiles -----------------------------------------------------------


def test_every_profile_has_its_limits() -> None:
    assert list(LIMITS["network"]) == list(netem.PROFILES)


def test_the_four_profiles_and_what_tc_is_told() -> None:
    options = {name: netem.netem_options(profile) for name, profile in netem.PROFILES.items()}
    assert options == {
        "none": ["limit", "10000"],
        "loss_2": ["limit", "10000", "loss", "random", "2%"],
        "loss_5": ["limit", "10000", "loss", "random", "5%"],
        "delay_80": ["limit", "10000", "delay", "80ms", "20ms"],
    }


def test_a_ping_passes_the_network_twice() -> None:
    assert netem.PROFILES["loss_2"].ping_loss_pct == pytest.approx(3.96)
    assert netem.PROFILES["loss_5"].ping_loss_pct == pytest.approx(9.75)
    # Two delays spread evenly over ± 20 ms.
    assert netem.PROFILES["delay_80"].rtt_sd_ms == pytest.approx(16.33, abs=0.01)


# --- reading the tools ------------------------------------------------------


def test_reads_the_totals_of_ping() -> None:
    ping = netem.parse_ping(_ping_output(9611, "120.5/160.2/199.8/16.4"))
    assert (ping.sent, ping.received, ping.loss_pct) == (10_000, 9611, pytest.approx(3.89))
    assert (ping.rtt_min_ms, ping.rtt_avg_ms) == (120.5, 160.2)
    assert (ping.rtt_max_ms, ping.rtt_sd_ms) == (199.8, 16.4)


def test_reads_a_ping_that_never_came_back() -> None:
    ping = netem.parse_ping("5 packets transmitted, 0 received, 100% packet loss, time 40ms\n")
    assert ping.loss_pct == 100
    assert ping.rtt_avg_ms is None


def test_output_without_totals_is_an_error_and_not_a_perfect_network() -> None:
    with pytest.raises(ValueError, match="no totals"):
        netem.parse_ping("ping: sendmsg: Operation not permitted")
    with pytest.raises(ValueError, match="no netem queue"):
        netem.parse_counters(json.dumps([{"kind": "noqueue", "packets": 5, "drops": 0}]))


def test_reads_the_netem_counters_next_to_other_queues() -> None:
    text = json.dumps(
        [
            {"kind": "ingress", "packets": 7, "drops": 0},
            {"kind": "netem", "handle": "8001:", "packets": 9800, "drops": 200},
        ]
    )
    counters = netem.parse_counters(text)
    assert counters.loss_pct == pytest.approx(2.0)
    later = netem.Counters(packets=10_750, dropped=250)
    assert later.since(counters) == netem.Counters(packets=950, dropped=50)


# --- is the network what it claims to be? -----------------------------------

CLEAN = netem.Counters(10_004, 0)
LOST_2 = netem.Counters(9805, 200)
LOST_5 = netem.Counters(9510, 490)
FAST = "0.041/0.060/0.900/0.020"
SLOW = "120.5/160.2/199.8/16.4"


@pytest.mark.parametrize(
    ("name", "received", "times", "up", "down"),
    [
        ("none", 10_000, FAST, CLEAN, CLEAN),
        ("loss_2", 9610, FAST, LOST_2, LOST_2),
        ("loss_5", 9030, FAST, LOST_5, LOST_5),
        ("delay_80", 10_000, SLOW, CLEAN, CLEAN),
    ],
)
def test_a_network_like_its_profile_has_no_problems(
    name: str, received: int, times: str, up: Any, down: Any
) -> None:
    ping = netem.parse_ping(_ping_output(received, times))
    assert netem.network_problems(netem.PROFILES[name], ping, up, down) == []


@pytest.mark.parametrize(
    ("name", "received", "times", "up", "down", "problem"),
    [
        ("none", 9950, FAST, CLEAN, CLEAN, "pings were lost"),
        ("none", 10_000, "9.0/9.5/11.0/0.3", CLEAN, CLEAN, "without delay"),
        ("loss_2", 10_000, FAST, CLEAN, CLEAN, "0.00 % of the packets to LiveKit"),
        # Lost in one direction only.
        ("loss_2", 9800, FAST, LOST_2, CLEAN, "0.00 % of the packets from LiveKit"),
        ("loss_2", 9030, FAST, LOST_5, LOST_5, "not 2 %"),
        ("loss_5", 9610, FAST, LOST_2, LOST_2, "not 5 %"),
        ("delay_80", 10_000, FAST, CLEAN, CLEAN, "not 160 ms"),
        # One ping took a second, which a mean of 0.5 ms hides.
        ("loss_2", 9610, "0.006/0.523/1011.0/22.6", LOST_2, LOST_2, "varied by 22.6 ms"),
        # Delayed in one direction only.
        ("delay_80", 10_000, "60.1/80.1/100.0/11.5", CLEAN, CLEAN, "not 160 ms"),
        ("delay_80", 10_000, "159.9/160.1/161.0/0.1", CLEAN, CLEAN, "varied by 0.1 ms"),
        # The queue is there, but the packets went around it.
        ("none", 10_000, FAST, CLEAN, netem.Counters(3, 0), "did not pass through"),
    ],
)
def test_a_network_unlike_its_profile_is_refused(
    name: str, received: int, times: str, up: Any, down: Any, problem: str
) -> None:
    ping = netem.parse_ping(_ping_output(received, times))
    assert problem in " / ".join(netem.network_problems(netem.PROFILES[name], ping, up, down))


def test_a_dead_network_is_refused() -> None:
    ping = netem.Ping(sent=10_000, received=0)
    problems = netem.network_problems(netem.PROFILES["none"], ping, CLEAN, CLEAN)
    assert "no ping came back" in problems


def test_calls_whose_sound_went_another_way_do_not_count() -> None:
    assert netem.call_problems(5000, 4000, 0) == []
    # Failed calls (exit code 1) are a result of their own, not a broken setup.
    assert netem.call_problems(5000, 4000, 1) == []
    assert "did not go through this network" in netem.call_problems(5000, 3, 0)[0]
    assert "exit code 137" in netem.call_problems(5000, 4000, 137)[0]


# --- the results ------------------------------------------------------------


def _network(problems: list[str], exit_code: int | None = 0) -> dict[str, Any]:
    network: dict[str, Any] = {
        "each_way": {"loss_pct": {"nominal": 2, "to_livekit": 2.01, "from_livekit": 1.98}},
        "ping": {"rtt_avg_ms": 0.06, "rtt_sd_ms": 0.02},
        "problems": problems,
    }
    if exit_code is not None:
        network["exit_code"] = exit_code
    return network


def _write_profile(out: Path, name: str, *, broken: str = "", v2v_ms: float = 700.0) -> None:
    """One profile's folder, as the caller's container leaves it."""
    records = [
        CallRecord(
            scenario_id=identifier,
            session_id=f"{name}-{identifier}",
            caller_voice="x",
            level=1,
            ended_reason="error",
            errors=["could not join the room"],
        )
        if identifier == broken
        else synthetic_call_record(scenario, profile=SyntheticProfile(v2v_ms=v2v_ms))
        for identifier, scenario in SCENARIOS.items()
    ]
    for record in records:
        record.level = 1
    meta = RunMeta(
        run_id="smoke-s1234-l1",
        git_sha=SHA,
        engines={"asr": "fake", "llm": "scripted", "tts": "fake"},
        suite="smoke",
        agent_config_sha256="c" * 64,
    )
    summary = compute_summary(records, meta, SCENARIOS)
    for row in summary.per_scenario:
        row.sessions.late_frame_rate = 0.004
    write_run(out / name, summary, records)
    (out / name / "network.json").write_text(json.dumps(_network([], int(bool(broken)))))


def _combine(out: Path) -> tuple[int, EvalSummary, dict[str, Any]]:
    code = netem.main(["combine", "--out", str(out), "--suite", "smoke", "--git-sha", SHA])
    networks = json.loads((out / "networks.json").read_text())
    return code, load_summary(out / "summary.json"), networks


def _missed_limits(summary: EvalSummary) -> list[str]:
    return [check.name for check in check_summary(summary, LIMITS).failures]


def test_four_good_profiles_make_one_summary_that_check_can_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in netem.PROFILES:
        _write_profile(tmp_path, name, v2v_ms=900.0 if name == "delay_80" else 700.0)
    code, summary, networks = _combine(tmp_path)

    assert code == 0
    assert "16/16 calls succeeded, 4/4 networks PASS" in capsys.readouterr().out
    assert [(row.network, row.scenario_id, row.repeat) for row in summary.per_scenario] == [
        (name, identifier, 0) for name in netem.PROFILES for identifier in SCENARIOS
    ]
    records = load_calls(tmp_path / "calls")
    assert Counter(record.network for record in records) == dict.fromkeys(netem.PROFILES, 4)
    report = (tmp_path / "report.md").read_text()
    assert "| delay_80 | 4 | 4 | 100.0% | 900.0 ms |" in report
    assert "2.01 % (2 %)" in report
    assert all(profile["passed"] for profile in networks["profiles"].values())
    # What the server counted per call stays in the rows.
    assert {row.sessions.late_frame_rate for row in summary.per_scenario} == {0.004}
    assert summary.agent_config_sha256 == "c" * 64

    assert check_summary(summary, LIMITS).passed


def test_a_failed_call_fails_its_profile_and_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in netem.PROFILES:
        _write_profile(tmp_path, name, broken="faq_hours" if name == "loss_5" else "")
    code, summary, networks = _combine(tmp_path)

    assert code == 1
    output = capsys.readouterr().out
    assert "15/16 calls succeeded, 3/4 networks FAIL" in output
    assert "FAIL loss_5/faq_hours: the call broke: could not join the room" in output
    failed = [(row.network, row.scenario_id) for row in summary.per_scenario if not row.success]
    assert failed == [("loss_5", "faq_hours")]
    assert [name for name, one in networks["profiles"].items() if not one["passed"]] == ["loss_5"]
    assert _missed_limits(summary) == ["network.loss_5.sessions_completed_rate"]


def test_a_profile_that_never_ran_is_four_failed_calls(tmp_path: Path) -> None:
    for name in ("none", "loss_2", "delay_80"):
        _write_profile(tmp_path, name)
    code, summary, networks = _combine(tmp_path)

    assert code == 1
    missing = [row for row in summary.per_scenario if row.network == "loss_5"]
    assert len(missing) == 4
    assert not any(row.success for row in missing)
    assert missing[0].failure_reason == "does not count: the network was never measured"
    assert networks["profiles"]["loss_5"]["problems"] == ["the network was never measured"]
    assert _missed_limits(summary) == ["network.loss_5.sessions_completed_rate"]


def test_a_network_that_was_not_as_claimed_fails_the_run(tmp_path: Path) -> None:
    for name in netem.PROFILES:
        if name != "loss_2":
            _write_profile(tmp_path, name)
    (tmp_path / "loss_2").mkdir()
    problem = "0.00 % of the packets to LiveKit were lost, not 2 %"
    (tmp_path / "loss_2" / "network.json").write_text(json.dumps(_network([problem], None)))
    code, summary, networks = _combine(tmp_path)

    assert code == 1
    assert networks["profiles"]["loss_2"]["problems"] == [problem]
    assert "network.loss_2.sessions_completed_rate" in _missed_limits(summary)


def test_calls_that_all_passed_do_not_hide_a_problem_with_the_network(tmp_path: Path) -> None:
    for name in netem.PROFILES:
        _write_profile(tmp_path, name)
    (tmp_path / "loss_2" / "network.json").write_text(json.dumps(_network(["it went around"])))
    (tmp_path / "loss_5" / "network.json").write_text(json.dumps(_network([], None)))
    code, summary, networks = _combine(tmp_path)

    assert code == 1
    failed = {name for name, one in networks["profiles"].items() if not one["passed"]}
    assert failed == {"loss_2", "loss_5"}
    # check reads summary.json alone, so the calls have to have failed there too.
    assert {row.network for row in summary.per_scenario if not row.success} == failed


# --- the containers ---------------------------------------------------------


def test_the_containers_publish_nothing_and_only_the_caller_may_change_its_network() -> None:
    compose = yaml.safe_load((NETEM / "compose.yml").read_text())
    services = compose["services"]
    assert set(services) == {"relay", "caller"}
    for service in services.values():
        assert "ports" not in service
        assert "privileged" not in service
    assert services["caller"]["cap_add"] == ["NET_ADMIN"]
    # Its own network: netem in here can't touch anybody else's packets.
    assert "network_mode" not in services["caller"]
    assert services["relay"]["cap_drop"] == ["ALL"]
    assert "cap_add" not in services["relay"]


def test_the_image_is_pinned_and_gets_no_secrets() -> None:
    images = re.findall(r"^FROM (.+)$", (NETEM / "Dockerfile").read_text(), re.MULTILINE)
    assert images
    assert all(re.search(r"@sha256:[0-9a-f]{64}$", image) for image in images)
    ignored = [
        line
        for line in (NETEM / "Dockerfile.dockerignore").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    # Everything is kept out first, and .env files again after the exceptions.
    assert ignored[0] == "*"
    last_exception = max(i for i, line in enumerate(ignored) if line.startswith("!"))
    assert ignored.index("**/.env*") > last_exception


def test_make_passes_the_suite_on_without_reading_it_as_a_command() -> None:
    plan = subprocess.run(
        ["make", "-n", "eval-netem", "SUITE=smoke; echo oops"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert plan.strip() == "sh infra/netem/run.sh"


def test_an_unknown_suite_stops_the_run_before_anything_starts(tmp_path: Path) -> None:
    out = tmp_path / "out"
    done = subprocess.run(
        ["sh", str(NETEM / "run.sh")],
        env={"PATH": "/usr/bin:/bin", "SUITE": "no such suite", "OUT": str(out)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 2
    assert "no suite 'no such suite'" in done.stderr
    assert not out.exists()


def test_old_results_are_removed_before_the_first_container_starts() -> None:
    """Results left by an earlier run must never pass for this one's."""
    script = (NETEM / "run.sh").read_text()
    clear = script.index('rm -rf "${out:?}/$profile"')
    assert clear < script.index("netem build caller") < script.index("netem run --rm")
    assert script.index('rm -f "$out/summary.json"') < script.index("netem build caller")


def test_the_script_calls_the_commands_that_exist() -> None:
    """What follows the service's name replaces the container's whole command."""
    script = (NETEM / "run.sh").read_text()
    assert 'run --rm -T caller caller "$profile" "$suite"' in script
    services = yaml.safe_load((NETEM / "compose.yml").read_text())["services"]
    assert services["relay"]["command"] == ["relay"]
