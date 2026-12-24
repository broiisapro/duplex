"""``duplex doctor``: check the local environment, one line per check.

The exit code is 0 when no check fails; warnings and skips never fail the run.
The last line is exactly ``doctor: OK`` or ``doctor: FAIL (<n> problems)``.
"""

from __future__ import annotations

import json
import platform
import shutil
import socket
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import typer

from duplex.config_ports import compose_project_name, port_base_from_env, resolve_ports

OK: Final = "ok"
WARN: Final = "warn"
FAIL: Final = "fail"
SKIP: Final = "skip"

MIN_FREE_DISK_BYTES: Final = 10 * 1024**3
CHECK_TIMEOUT_S: Final = 5.0
#: `docker info` gets a generous timeout because a shared machine can be under
#: heavy load; one retry absorbs a transient stall.
DOCKER_TIMEOUT_S: Final = 20.0
DOCKER_ATTEMPTS: Final = 2


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One doctor check: a stable name, a status and a human-readable detail."""

    name: str
    status: str
    detail: str


@dataclass(frozen=True, slots=True)
class CommandResult:
    """The outcome of one captured subprocess call."""

    ok: bool
    output: str
    timed_out: bool = False


def format_line(result: CheckResult) -> str:
    """Format one check result as a single line."""
    return f"[{result.status}] {result.name}: {result.detail}"


def summarize(results: Sequence[CheckResult]) -> tuple[list[str], int]:
    """Return the output lines and exit code for a sequence of check results."""
    lines = [format_line(result) for result in results]
    problems = sum(1 for result in results if result.status == FAIL)
    if problems:
        lines.append(f"doctor: FAIL ({problems} problems)")
        return lines, 1
    lines.append("doctor: OK")
    return lines, 0


def _capture(
    command: list[str], timeout_s: float = CHECK_TIMEOUT_S, cwd: Path | None = None
) -> CommandResult:
    """Run ``command`` (in ``cwd``) and capture its first output line, or why it failed."""
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            cwd=cwd,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(ok=False, output=f"timed out after {timeout_s:.0f} s", timed_out=True)
    except OSError as exc:
        return CommandResult(ok=False, output=str(exc))
    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout).strip().splitlines()
        return CommandResult(
            ok=False, output=message[0] if message else f"exit code {proc.returncode}"
        )
    return CommandResult(
        ok=True, output=proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    )


def check_python(version_info: tuple[int, ...] | None = None) -> CheckResult:
    """Python must be 3.12.x (``.python-version``)."""
    info = sys.version_info if version_info is None else version_info
    version = ".".join(str(part) for part in info[:3])
    if tuple(info[:2]) == (3, 12):
        return CheckResult("python", OK, version)
    return CheckResult("python", FAIL, f"{version} (need 3.12.x; see .python-version)")


def check_uv() -> CheckResult:
    """``uv`` must be on PATH (the only supported Python toolchain)."""
    if shutil.which("uv") is None:
        return CheckResult("uv", FAIL, "not found on PATH")
    result = _capture(["uv", "--version"])
    return CheckResult("uv", OK, result.output if result.ok else "found, but `uv --version` failed")


def check_node() -> CheckResult:
    """Node 22.x (``.node-version``) is required for the web app."""
    if shutil.which("node") is None:
        return CheckResult(
            "node", FAIL, "not found on PATH (install Node 22 via fnm; see .node-version)"
        )
    result = _capture(["node", "--version"])
    if not result.ok:
        return CheckResult("node", FAIL, f"could not run node ({result.output})")
    version = result.output.removeprefix("v")
    if version.startswith("22."):
        return CheckResult("node", OK, version)
    return CheckResult("node", FAIL, f"{version} (need 22.x; see .node-version)")


def _pinned_pnpm(web: Path) -> str | None:
    """The version in ``web/package.json``'s ``packageManager``, without its hash."""
    try:
        manifest = json.loads((web / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pinned = manifest.get("packageManager") if isinstance(manifest, dict) else None
    if not isinstance(pinned, str) or not pinned.startswith("pnpm@"):
        return None
    return pinned.removeprefix("pnpm@").split("+", 1)[0]


def check_pnpm(web: Path) -> CheckResult:
    """``pnpm`` (via corepack) must be the version ``web/`` pins.

    The version is asked for inside ``web/`` because that is where corepack
    reads the pin; anywhere else it answers with its own default.
    """
    if shutil.which("pnpm") is None:
        return CheckResult("pnpm", FAIL, "not found on PATH (run `corepack enable`)")
    result = _capture(["pnpm", "--version"], cwd=web if web.is_dir() else None)
    if not result.ok:
        return CheckResult("pnpm", FAIL, "found, but `pnpm --version` failed")
    pinned = _pinned_pnpm(web)
    if pinned is not None and result.output != pinned:
        return CheckResult("pnpm", FAIL, f"{result.output} (need {pinned}; run `corepack enable`)")
    return CheckResult("pnpm", OK, result.output)


def check_docker(timeout_s: float = DOCKER_TIMEOUT_S) -> CheckResult:
    """The Docker daemon must answer ``docker info`` (LiveKit, Jaeger and CI).

    A shared machine can be under heavy load, so the check allows a generous
    ``timeout_s`` (20 s) and retries once. Failures distinguish a daemon that
    is not running from one that is running but too slow to respond.
    """
    if shutil.which("docker") is None:
        return CheckResult("docker", FAIL, "docker CLI not found on PATH")
    command = ["docker", "info", "--format", "{{.ServerVersion}}"]
    result = CommandResult(ok=False, output="not attempted")
    for _ in range(DOCKER_ATTEMPTS):
        result = _capture(command, timeout_s=timeout_s)
        if result.ok:
            return CheckResult("docker", OK, result.output)
    if result.timed_out:
        return CheckResult(
            "docker", FAIL, f"Docker slow to respond (timed out after {timeout_s:.0f} s)"
        )
    return CheckResult("docker", FAIL, f"Docker not running ({result.output})")


def check_mlx() -> CheckResult:
    """On darwin/arm64, ``import mlx.core`` must work; elsewhere it is skipped."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return CheckResult("MLX", SKIP, "skipped (not darwin/arm64)")
    try:
        import mlx.core as mx
    except Exception as exc:
        return CheckResult("MLX", FAIL, f"mlx.core import failed: {exc}")
    version = getattr(mx, "__version__", "imported")
    return CheckResult("MLX", OK, f"mlx.core {version}")


def check_disk(path: Path, minimum_bytes: int = MIN_FREE_DISK_BYTES) -> CheckResult:
    """At least 10 GB free for models, images and traces."""
    try:
        usage = shutil.disk_usage(path)
    except OSError as exc:
        return CheckResult("disk", FAIL, f"cannot read {path}: {exc}")
    free_gb = usage.free / 1024**3
    if usage.free < minimum_bytes:
        needed_gb = minimum_bytes / 1024**3
        return CheckResult("disk", FAIL, f"{free_gb:.1f} GB free (need {needed_gb:.0f} GB)")
    return CheckResult("disk", OK, f"{free_gb:.1f} GB free")


def check_env(env_path: Path) -> CheckResult:
    """``.env`` is optional: every setting has a default."""
    if env_path.is_file():
        return CheckResult("env", OK, f"{env_path.name} present")
    return CheckResult(
        "env", SKIP, f"no {env_path.name}, none needed ({env_path.name}.example lists the settings)"
    )


def _udp_bind_available(port: int) -> bool:
    """True when nothing has the UDP port bound (UDP has no TIME_WAIT)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def port_is_in_use(port: int, *, udp: bool) -> bool:
    """True when something is bound to ``port`` on this host.

    TCP ports are probed by connecting: a refused connection means free, even
    while sockets from a just-stopped server still sit in TIME_WAIT (a bind
    probe would misread those as "in use"). UDP ports are probed by binding.
    """
    if udp:
        return not _udp_bind_available(port)
    for host in ("127.0.0.1", "::1"):
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return True
        except OSError:
            continue
    return False


def _compose_projects_publishing(port: int, *, udp: bool) -> set[str]:
    """The compose projects publishing ``port`` on the host, if docker works."""
    if shutil.which("docker") is None:
        return set()
    proto = "udp" if udp else "tcp"
    result = _capture(
        [
            "docker",
            "ps",
            "--filter",
            f"publish={port}/{proto}",
            "--format",
            '{{.Label "com.docker.compose.project"}}',
        ]
    )
    if not result.ok:
        return set()
    return {line.strip() for line in result.output.splitlines() if line.strip()}


def check_ports() -> CheckResult:
    """Every resolved port must be free, or owned by this project's stack."""
    try:
        base = port_base_from_env()
        ports = resolve_ports(base)
        project = compose_project_name(base)
    except ValueError as exc:
        return CheckResult("ports", FAIL, str(exc))
    label = "default ports" if base is None else f"base {base}"
    targets = [
        (ports.livekit_signal, False),
        (ports.livekit_tcp, False),
        (ports.livekit_udp, True),
        (ports.agent, False),
        (ports.clinic, False),
        (ports.web, False),
        (ports.otlp_grpc, False),
        (ports.jaeger_ui, False),
    ]
    foreign: list[int] = []
    ours: list[int] = []
    for port, udp in targets:
        if not port_is_in_use(port, udp=udp):
            continue
        if project in _compose_projects_publishing(port, udp=udp):
            ours.append(port)
        else:
            foreign.append(port)
    if foreign:
        listed = ", ".join(str(port) for port in foreign)
        return CheckResult("ports", FAIL, f"{len(foreign)} in use by something else: {listed}")
    if ours:
        return CheckResult("ports", OK, f"rest free, {len(ours)} in this project's stack ({label})")
    return CheckResult("ports", OK, f"all free ({label})")


def find_repo_root(start: Path | None = None) -> Path:
    """The nearest directory containing a pyproject.toml, from ``start`` upwards."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return current


def run_checks(root: Path | None = None) -> list[CheckResult]:
    """Every real check, in display order."""
    root = find_repo_root() if root is None else root
    return [
        check_python(),
        check_uv(),
        check_node(),
        check_pnpm(root / "web"),
        check_docker(),
        check_mlx(),
        check_disk(root),
        check_ports(),
        check_env(root / ".env"),
    ]


def doctor_command() -> None:
    """Check this machine: Python, tools, Docker, MLX, disk, ports and .env."""
    lines, exit_code = summarize(run_checks())
    for line in lines:
        typer.echo(line)
    raise typer.Exit(exit_code)
