"""A caller on a bad network: the profiles, the proof and the results.

``infra/netem/run.sh`` starts this file in three places:

* ``relay``: in a small container next to the host's own programs. It hands the
  agent server and the clinic to the caller through two unix sockets, so
  neither has to listen on anything but 127.0.0.1;
* ``caller <profile> <suite>``: in the caller's container. It makes that
  container's network as bad as the profile says, measures it, and only then
  runs the suite's calls;
* ``combine``: on the host, after all profiles. It puts the runs together in
  one ``summary.json`` and says which profiles failed.

The container has no package but the ones of the evaluation, so everything
except ``combine`` uses the standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from duplex.schemas.eval_summary import EvalSummary

SOCKETS: Final = Path("/run/netem")
RESULTS: Final = Path("/results")
#: The interface that everything arriving at the caller is sent through first.
INCOMING: Final = "netem-in"

PINGS: Final = 10_000
PING_INTERVAL_S: Final = 0.001

#: How far the measured network may be from the profile. With 10,000 pings,
#: chance alone moves 5 % loss by about 0.2 points, so 1 point is generous and
#: still tells 2 % from 5 %.
LOSS_TOLERANCE_PCT: Final = 1.0
#: What a direction without loss may lose, and a network without delay may take.
CLEAN_LOSS_PCT: Final = 0.1
CLEAN_RTT_MS: Final = 5.0
DELAY_TOLERANCE_MS: Final = 5.0
JITTER_TOLERANCE_MS: Final = 3.0

#: Fewer packets than this in either direction can't have been a suite's calls:
#: the four short ones of the smoke suite make about 1,400.
MIN_CALL_DATAGRAMS: Final = 200


@dataclass(frozen=True)
class Profile:
    """What happens to a packet, on its way out and again on its way in."""

    name: str
    loss_pct: float = 0.0
    delay_ms: float = 0.0
    jitter_ms: float = 0.0

    @property
    def ping_loss_pct(self) -> float:
        """The share of pings that get lost: each one passes the network twice."""
        return 100 * (1 - (1 - self.loss_pct / 100) ** 2)

    @property
    def rtt_sd_ms(self) -> float:
        """netem spreads the delay evenly over ± the jitter, in each direction."""
        return self.jitter_ms * math.sqrt(2 / 3)


PROFILES: Final = {
    profile.name: profile
    for profile in (
        Profile("none"),
        Profile("loss_2", loss_pct=2),
        Profile("loss_5", loss_pct=5),
        Profile("delay_80", delay_ms=80, jitter_ms=20),
    )
}


@dataclass(frozen=True)
class Ping:
    """The totals ``ping -q`` prints at the end."""

    sent: int
    received: int
    rtt_avg_ms: float | None = None
    rtt_min_ms: float | None = None
    rtt_max_ms: float | None = None
    rtt_sd_ms: float | None = None

    @property
    def loss_pct(self) -> float:
        return 100 * (self.sent - self.received) / self.sent if self.sent else 100.0


@dataclass(frozen=True)
class Counters:
    """What one direction has let through and thrown away so far."""

    packets: int
    dropped: int

    @property
    def loss_pct(self) -> float:
        offered = self.packets + self.dropped
        return 100 * self.dropped / offered if offered else 0.0

    def since(self, before: Counters) -> Counters:
        return Counters(self.packets - before.packets, self.dropped - before.dropped)


# --- reading what the tools print -------------------------------------------


def netem_options(profile: Profile) -> list[str]:
    """The options for ``tc qdisc add ... netem``.

    ``none`` passes through the same queue with nothing switched on, so its
    calls differ from the others in the network alone. The queue is long enough
    that it never throws a packet away by being full.
    """
    options = ["limit", "10000"]
    if profile.delay_ms:
        options += ["delay", f"{profile.delay_ms:g}ms", f"{profile.jitter_ms:g}ms"]
    if profile.loss_pct:
        options += ["loss", "random", f"{profile.loss_pct:g}%"]
    return options


def parse_ping(text: str) -> Ping:
    """Read the last lines of ``ping -q``."""
    counts = re.search(r"(\d+) packets transmitted, (\d+) received", text)
    if counts is None:
        raise ValueError(f"ping printed no totals: {text.strip()[-300:]!r}")
    sent, received = (int(value) for value in counts.groups())
    times = re.search(r"min/avg/max/mdev = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", text)
    if times is None:
        return Ping(sent, received)
    low, mean, high, deviation = (float(value) for value in times.groups())
    return Ping(sent, received, mean, low, high, deviation)


def parse_counters(text: str) -> Counters:
    """Read the netem entry of ``tc -j -s qdisc show``."""
    for entry in json.loads(text):
        if entry.get("kind") == "netem":
            return Counters(int(entry["packets"]), int(entry["drops"]))
    raise ValueError("the interface has no netem queue")


def network_problems(profile: Profile, ping: Ping, up: Counters, down: Counters) -> list[str]:
    """Why the measured network isn't the one the profile claims."""
    problems: list[str] = []
    for direction, counted in (("to LiveKit", up), ("from LiveKit", down)):
        allowed = LOSS_TOLERANCE_PCT if profile.loss_pct else CLEAN_LOSS_PCT
        if counted.packets + counted.dropped < ping.received:
            problems.append(f"the pings {direction} did not pass through netem")
        elif abs(counted.loss_pct - profile.loss_pct) > allowed:
            problems.append(
                f"{counted.loss_pct:.2f} % of the packets {direction} were lost, "
                f"not {profile.loss_pct:g} %"
            )
    allowed = LOSS_TOLERANCE_PCT if profile.loss_pct else CLEAN_LOSS_PCT
    if abs(ping.loss_pct - profile.ping_loss_pct) > allowed:
        problems.append(
            f"{ping.loss_pct:.2f} % of the pings were lost, not {profile.ping_loss_pct:.2f} %"
        )
    if ping.rtt_avg_ms is None or ping.rtt_sd_ms is None:
        return [*problems, "no ping came back"]
    if not profile.delay_ms:
        if ping.rtt_avg_ms > CLEAN_RTT_MS:
            problems.append(f"a ping took {ping.rtt_avg_ms:.1f} ms on a network without delay")
    elif abs(ping.rtt_avg_ms - 2 * profile.delay_ms) > 2 * DELAY_TOLERANCE_MS:
        problems.append(
            f"a ping took {ping.rtt_avg_ms:.1f} ms there and back, not {2 * profile.delay_ms:g} ms"
        )
    if abs(ping.rtt_sd_ms - profile.rtt_sd_ms) > JITTER_TOLERANCE_MS:
        problems.append(
            f"the pings varied by {ping.rtt_sd_ms:.1f} ms (standard deviation), "
            f"not {profile.rtt_sd_ms:.1f} ms"
        )
    return problems


def call_problems(sent: int, received: int, exit_code: int) -> list[str]:
    """Why the calls don't count as calls over the measured network."""
    problems = []
    if exit_code not in (0, 1):
        problems.append(f"duplex-eval run stopped with exit code {exit_code}")
    if min(sent, received) < MIN_CALL_DATAGRAMS:
        problems.append(
            f"only {sent} UDP packets left and {received} arrived during the calls, "
            "so the sound did not go through this network"
        )
    return problems


# --- in the containers ------------------------------------------------------


def _run(*command: str) -> str:
    """Run a tool; its own words are the error message when it fails."""
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"netem: {' '.join(command)}: {done.stderr.strip() or done.returncode}")
    return done.stdout


def relay() -> None:
    """Offer the host's agent server and clinic as unix sockets until stopped."""
    target = os.environ["NETEM_HOST"]
    relays = [
        subprocess.Popen(
            [
                "socat",
                f"UNIX-LISTEN:{SOCKETS / name}.sock,fork,unlink-early",
                f"TCP:{target}:{os.environ[port]}",
            ]
        )
        for name, port in (("agent", "AGENT_PORT"), ("clinic", "CLINIC_PORT"))
    ]
    for process in relays:
        process.wait()


def _wait_for(url: str, name: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError) as exc:
            if time.monotonic() > deadline:
                raise SystemExit(f"netem: {name} can't be reached from here: {exc}") from exc
        time.sleep(0.2)


def _open_the_way(livekit: str) -> str:
    """Make every 127.0.0.1 address that the agent hands out work in here.

    The agent server and LiveKit tell a caller to use 127.0.0.1, which in this
    container is the container itself. LiveKit's two ports are rewritten to its
    address on the shared Docker network, and the agent and the clinic come out
    of the relay's sockets. LiveKit's TCP port for sound stays closed: over TCP
    a lost packet is sent again, which would hide the loss.
    """
    for protocol, port in (("tcp", "LIVEKIT_SIGNAL_PORT"), ("udp", "LIVEKIT_UDP_PORT")):
        number = os.environ[port]
        _run(
            *("iptables", "-t", "nat", "-A", "OUTPUT", "-d", "127.0.0.1", "-p", protocol),
            *("--dport", number, "-j", "DNAT", "--to-destination", f"{livekit}:{number}"),
        )
    _run(
        *("iptables", "-t", "nat", "-A", "POSTROUTING", "-s", "127.0.0.1", "-d", livekit),
        *("-j", "MASQUERADE"),
    )
    for name, port in (("agent", "AGENT_PORT"), ("clinic", "CLINIC_PORT")):
        subprocess.Popen(
            [
                "socat",
                f"TCP-LISTEN:{os.environ[port]},bind=127.0.0.1,fork,reuseaddr",
                f"UNIX-CONNECT:{SOCKETS / name}.sock",
            ]
        )
    _wait_for(f"http://127.0.0.1:{os.environ['AGENT_PORT']}/api/health", "the agent server")
    _wait_for(f"http://127.0.0.1:{os.environ['CLINIC_PORT']}/health", "the clinic")
    return str(json.loads(_run("ip", "-j", "route", "get", livekit))[0]["dev"])


def _shape(profile: Profile, device: str) -> None:
    """Put the profile on what leaves the caller and on what arrives.

    netem only works on packets that leave an interface. What arrives is
    therefore sent through a second interface first and leaves that one.
    """
    options = netem_options(profile)
    _run("ip", "link", "add", INCOMING, "type", "ifb")
    _run("ip", "link", "set", INCOMING, "up")
    _run("tc", "qdisc", "add", "dev", INCOMING, "root", "netem", *options)
    _run("tc", "qdisc", "add", "dev", device, "handle", "ffff:", "ingress")
    _run(
        *("tc", "filter", "add", "dev", device, "parent", "ffff:", "protocol", "all"),
        *("matchall", "action", "mirred", "egress", "redirect", "dev", INCOMING),
    )
    _run("tc", "qdisc", "add", "dev", device, "root", "netem", *options)


def _counters(device: str) -> Counters:
    return parse_counters(_run("tc", "-j", "-s", "qdisc", "show", "dev", device))


def _datagrams() -> tuple[int, int]:
    """The UDP packets this container has sent and received (sound uses UDP)."""
    names, values = (
        line.split()[1:]
        for line in Path("/proc/net/snmp").read_text().splitlines()
        if line.startswith("Udp:")
    )
    counts = dict(zip(names, values, strict=True))
    return int(counts["OutDatagrams"]), int(counts["InDatagrams"])


def _ping(address: str) -> Ping:
    done = subprocess.run(
        [
            *("ping", "-q", "-n", "-c", str(PINGS), "-i", str(PING_INTERVAL_S), "-W", "2"),
            address,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    # Exit code 1 means that no ping came back, which is a measurement too.
    if done.returncode not in (0, 1):
        raise SystemExit(f"netem: ping: {done.stderr.strip()}")
    return parse_ping(done.stdout)


def caller(profile: Profile, suite: str) -> int:
    """Set the network up, measure it, and run the suite's calls through it."""
    out = RESULTS / profile.name
    out.mkdir(parents=True, exist_ok=True)
    owner = (int(os.environ["NETEM_UID"]), int(os.environ["NETEM_GID"]))
    os.chown(out, *owner)
    network = out / "network.json"

    def write(report: Mapping[str, Any]) -> None:
        network.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.chown(network, *owner)

    livekit = socket.gethostbyname("livekit")
    device = _open_the_way(livekit)
    # Finds LiveKit's hardware address while nothing gets lost. Asking again for
    # a lost answer takes a second, which would show as a slow first ping.
    _run("ping", "-q", "-c", "1", "-W", "5", livekit)
    _shape(profile, device)

    ping = _ping(livekit)
    up, down = _counters(device), _counters(INCOMING)
    problems = network_problems(profile, ping, up, down)
    report: dict[str, Any] = {
        "profile": profile.name,
        "each_way": {
            "loss_pct": {
                "nominal": profile.loss_pct,
                "to_livekit": round(up.loss_pct, 3),
                "from_livekit": round(down.loss_pct, 3),
            },
            "delay_ms": {
                "nominal": profile.delay_ms,
                "half_a_round_trip": None if ping.rtt_avg_ms is None else ping.rtt_avg_ms / 2,
            },
            "jitter_ms": {"nominal": profile.jitter_ms},
        },
        "ping": {
            **asdict(ping),
            "loss_pct": round(ping.loss_pct, 3),
            "nominal_loss_pct": round(profile.ping_loss_pct, 3),
            "nominal_rtt_avg_ms": 2 * profile.delay_ms,
            "nominal_rtt_sd_ms": round(profile.rtt_sd_ms, 3),
        },
        "problems": problems,
    }
    write(report)
    print(
        f"NETWORK {profile.name}: lost {up.loss_pct:.2f} % out and {down.loss_pct:.2f} % in "
        f"(nominal {profile.loss_pct:g} % each way), ping {ping.rtt_avg_ms} ms "
        f"± {ping.rtt_sd_ms} (nominal {2 * profile.delay_ms:g} ± {profile.rtt_sd_ms:.1f})",
        flush=True,
    )
    if problems:
        for problem in problems:
            print(f"netem: {profile.name}: {problem}", file=sys.stderr)
        return 3

    sent_before, received_before = _datagrams()
    code = subprocess.run(
        [
            *("setpriv", f"--reuid={owner[0]}", f"--regid={owner[1]}", "--clear-groups"),
            *("duplex-eval", "run", "--suite", suite, "--engines", "fake"),
            *("--llm", "scripted", "--transport", "livekit", "--out", str(out)),
            *("--agent-url", f"http://127.0.0.1:{os.environ['AGENT_PORT']}"),
            *("--clinic-url", f"http://127.0.0.1:{os.environ['CLINIC_PORT']}"),
        ],
        check=False,
    ).returncode
    sent, received = _datagrams()
    sent, received = sent - sent_before, received - received_before
    call_up, call_down = _counters(device).since(up), _counters(INCOMING).since(down)
    problems = call_problems(sent, received, code)
    report["during_the_calls"] = {
        "udp_packets_out": sent,
        "udp_packets_in": received,
        "loss_pct_to_livekit": round(call_up.loss_pct, 3),
        "loss_pct_from_livekit": round(call_down.loss_pct, 3),
    }
    report["exit_code"] = code
    report["problems"] = problems
    write(report)
    for problem in problems:
        print(f"netem: {profile.name}: {problem}", file=sys.stderr)
    return code or (3 if problems else 0)


# --- on the host, after the calls -------------------------------------------


@dataclass
class ProfileResult:
    """One profile's calls, and whatever is wrong with them."""

    profile: Profile
    summary: EvalSummary
    records: list[Any]
    network: dict[str, Any] | None
    problems: list[str]
    #: False when failed calls stand in for the ones that don't count.
    ran: bool = True

    @property
    def passed_calls(self) -> int:
        return sum(1 for row in self.summary.per_scenario if row.success)

    @property
    def passed(self) -> bool:
        return not self.problems and self.passed_calls == len(self.summary.per_scenario)


def _load_profile(
    profile: Profile, out: Path, scenarios: Mapping[str, Any], suite: str, git_sha: str
) -> ProfileResult:
    """Read one profile's run; without a valid one, all its calls have failed."""
    from duplex_eval.records import CallRecord, RunMeta, load_calls
    from duplex_eval.report import compute_summary, load_summary

    folder = out / profile.name
    network_file, summary_file = folder / "network.json", folder / "summary.json"
    network = json.loads(network_file.read_text("utf-8")) if network_file.is_file() else None
    problems = list(network["problems"]) if network else ["the network was never measured"]
    if network and not problems and "exit_code" not in network:
        problems.append("the caller stopped before its calls were finished")
    if not problems and not summary_file.is_file():
        problems.append("there is no summary.json")
    if not problems:
        summary = load_summary(summary_file)
        records = load_calls(folder / "calls")
        if len(records) == len(summary.per_scenario):
            return ProfileResult(profile, summary, records, network, problems)
        problems.append("the calls folder doesn't hold the calls of the summary")

    # Calls on a network that isn't the profile's don't count, even good ones.
    records = [
        CallRecord(
            scenario_id=scenario.id,
            session_id="not-counted",
            caller_voice=scenario.caller_voice,
            level=1,
            ended_reason="error",
            errors=[f"does not count: {problems[0]}"],
        )
        for scenario in scenarios.values()
    ]
    meta = RunMeta(
        run_id=f"{suite}-{profile.name}",
        git_sha=git_sha,
        engines={"asr": "fake", "llm": "scripted", "tts": "fake"},
        suite=suite,
    )
    summary = compute_summary(records, meta, dict(scenarios))
    for row in summary.per_scenario:
        row.failure_reason = f"does not count: {problems[0]}"
    return ProfileResult(profile, summary, records, network, problems, ran=False)


def _network_table(results: Sequence[ProfileResult]) -> list[str]:
    lines = [
        "## The networks",
        "",
        "Loss is per direction, the ping is there and back; the nominal value is in brackets.",
        "",
        "| Profile | Lost on the way out | Lost on the way in | Ping | Spread of the ping "
        "| Calls completed | Calls succeeded | Problems |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        profile, network = result.profile, result.network
        cells = ["—"] * 4
        if network:
            loss, ping = network["each_way"]["loss_pct"], network["ping"]
            nominal = f"({profile.loss_pct:g} %)"
            cells = [
                f"{loss['to_livekit']:.2f} % {nominal}",
                f"{loss['from_livekit']:.2f} % {nominal}",
            ]
            cells += [
                "—" if value is None else f"{value:.1f} ms ({expected:.1f} ms)"
                for value, expected in (
                    (ping["rtt_avg_ms"], 2 * profile.delay_ms),
                    (ping["rtt_sd_ms"], profile.rtt_sd_ms),
                )
            ]
        total = len(result.summary.per_scenario)
        completed = sum(call.sessions.completed for call in result.summary.per_scenario)
        calls = [f"{completed} of {total}", f"{result.passed_calls} of {total}"]
        row = [profile.name, *cells, *calls, "; ".join(result.problems) or "—"]
        lines.append(f"| {' | '.join(row)} |")
    return lines


def combine(out: Path, suite: str, git_sha: str) -> int:
    """Write ``summary.json``, ``networks.json`` and ``report.md`` for all profiles."""
    from duplex_eval.records import RunMeta
    from duplex_eval.report import compute_summary, write_run
    from duplex_eval.runner import load_suite_plan

    scenarios = load_suite_plan(suite).by_id()
    results = [
        _load_profile(profile, out, scenarios, suite, git_sha) for profile in PROFILES.values()
    ]

    records = []
    rows = []
    for result in results:
        for record in result.records:
            record.network = result.profile.name
            # A call that broke early has the same id under every profile, and
            # its file would replace the others'.
            record.session_id = f"{result.profile.name}-{record.session_id}"
            records.append(record)
        rows += [
            row.model_copy(update={"network": result.profile.name})
            for row in result.summary.per_scenario
        ]
    ran = next((result.summary for result in results if result.ran), results[0].summary)
    engines = ran.engines
    meta = RunMeta(
        run_id=f"{suite}-netem",
        git_sha=git_sha,
        engines={
            key: value
            for key, value in engines.model_dump().items()
            if key != "transport" and isinstance(value, str)
        },
        seed=ran.seed,
        load_avg=list(ran.load_avg),
        suite=suite,
        agent_config_sha256=ran.agent_config_sha256,
    )
    summary = compute_summary(records, meta, scenarios)
    # The rows of the runs also hold what the server counted for each call.
    summary = type(summary).model_validate({**summary.model_dump(), "per_scenario": rows})

    networks = {
        "suite": suite,
        "git_sha": git_sha,
        "profiles": {
            result.profile.name: {
                "passed": result.passed,
                "calls": len(result.summary.per_scenario),
                "calls_succeeded": result.passed_calls,
                "problems": result.problems,
                "network": result.network,
            }
            for result in results
        },
    }
    paths = write_run(out, summary, records)
    (out / "networks.json").write_text(json.dumps(networks, indent=2) + "\n", "utf-8")
    table = _network_table(results)
    with paths.report.open("a", encoding="utf-8") as report:
        report.write("\n".join(["", *table]) + "\n")

    print("\n".join(table[4:]))
    for result in results:
        for row in result.summary.per_scenario:
            if not row.success:
                print(f"FAIL {result.profile.name}/{row.scenario_id}: {row.failure_reason}")
        for problem in result.problems:
            print(f"FAIL {result.profile.name}: {problem}")
    passed = sum(result.passed for result in results)
    calls = sum(result.passed_calls for result in results)
    state = "PASS" if passed == len(results) else "FAIL"
    print(
        f"SUITE {suite} on {len(results)} networks: {calls}/{len(rows)} calls succeeded, "
        f"{passed}/{len(results)} networks {state}"
    )
    return 0 if passed == len(results) else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="netem.py")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("profiles")
    commands.add_parser("relay")
    call = commands.add_parser("caller")
    call.add_argument("profile", choices=list(PROFILES))
    call.add_argument("suite")
    combined = commands.add_parser("combine")
    combined.add_argument("--out", type=Path, required=True)
    combined.add_argument("--suite", required=True)
    combined.add_argument("--git-sha", required=True)
    arguments = parser.parse_args(argv)
    if arguments.command == "profiles":
        print("\n".join(PROFILES))
    elif arguments.command == "relay":
        relay()
    elif arguments.command == "caller":
        return caller(PROFILES[arguments.profile], arguments.suite)
    else:
        return combine(arguments.out, arguments.suite, arguments.git_sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
