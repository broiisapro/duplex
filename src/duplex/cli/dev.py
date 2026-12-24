"""``duplex dev``: the whole local stack with one command and one Ctrl-C.

Starts the seeded clinic (admin endpoints on), the agent API (real or fake
engines) and the Vite dev server, waits until each answers, prints the three
URLs, and supervises them until Ctrl-C. Every child runs in its own process
group and only the groups this command started are signalled, so a Ctrl-C
never leaves an orphaned vite/uvicorn/clinic process (``tests/cli/test_dev.py``
checks the process tree).
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import typer

from duplex.cli.gpu import gpu_user
from duplex.server.devrunner import ProcessSupervisor, console_command

if TYPE_CHECKING:
    from duplex.config_ports import Ports
    from duplex.core.config import Settings

__all__ = ["dev_command"]

#: Repository root (``src/duplex/cli/dev.py`` -> three parents up).
REPO_ROOT = Path(__file__).resolve().parents[3]
#: The clinic's deterministic seed (the fixture data the scenarios expect).
DEFAULT_SEED = 1234
#: How long each child may take to answer before the command gives up.
CLINIC_TIMEOUT_S = 30.0
#: Loading five models can be slow on a busy machine; the *ready* state (health
#: ``ok`` with every model loaded) is what the command waits for.
AGENT_TIMEOUT_S = 240.0
#: The DoD budget for the agent to become ready once its process starts. Over
#: budget is reported, not fatal: the rest of the stack still works.
AGENT_READY_BUDGET_S = 60.0
WEB_TIMEOUT_S = 90.0


def _profile(raw: str) -> Literal["real", "fake"]:
    value = raw.strip().lower()
    if value == "real":
        return "real"
    if value == "fake":
        return "fake"
    msg = f"--engines must be 'real' or 'fake' (got {raw!r})"
    raise typer.BadParameter(msg)


def _response(url: str, timeout_s: float) -> Any:
    """GET ``url``; ``None`` when it does not answer."""
    import httpx

    try:
        return httpx.get(url, timeout=timeout_s)
    except httpx.HTTPError:
        return None


def _probe(url: str, timeout_s: float) -> bool:
    """True when ``url`` answers anything but a 5xx (a live server)."""
    response = _response(url, timeout_s)
    return response is not None and response.status_code < 500


def infra_ready(ports: Ports, *, timeout_s: float = 2.0) -> bool:
    """Whether LiveKit and Jaeger answer on this worktree's ports."""
    livekit = f"http://127.0.0.1:{ports.livekit_signal}/"
    jaeger = f"http://127.0.0.1:{ports.jaeger_ui}/"
    return _probe(livekit, timeout_s) and _probe(jaeger, timeout_s)


def _health_ready(response: Any) -> bool:
    """True when ``/api/health`` reports ``ok`` with every model loaded."""
    try:
        body = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict) or body.get("ok") is not True:
        return False
    models = body.get("models")
    return isinstance(models, dict) and bool(models) and all(v == "loaded" for v in models.values())


def web_deps_ready(root: Path = REPO_ROOT) -> bool:
    """Whether ``pnpm install`` has run in ``web/``."""
    return (root / "web" / "node_modules").is_dir()


def _wait_for_url(
    supervisor: ProcessSupervisor,
    url: str,
    *,
    timeout_s: float,
    poll_s: float = 0.2,
    ready: Callable[[Any], bool] | None = None,
) -> bool:
    """Poll ``url`` until it answers (and ``ready``, if given); False on timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        response = _response(url, timeout_s=1.0)
        if (
            response is not None
            and response.status_code < 500
            and (ready is None or ready(response))
        ):
            return True
        if supervisor.failed():
            return False
        time.sleep(poll_s)
    return False


def _wait_for_health(
    supervisor: ProcessSupervisor, url: str, *, timeout_s: float
) -> dict[str, Any] | None:
    """Wait for ``ok: true`` with every model loaded; return the health body.

    ``None`` means the agent never became ready (timeout or an early exit); an
    empty dict means it was ready but the body could not be re-read (a test
    double that answers the readiness probe without a server).
    """
    if not _wait_for_url(supervisor, url, timeout_s=timeout_s, ready=_health_ready):
        return None
    response = _response(url, timeout_s=2.0)
    if response is None:
        return {}
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _child_env(settings: Settings) -> dict[str, str]:
    """The environment every child inherits, with this worktree's ports."""
    env = dict(os.environ)
    if settings.port_base is None:
        env.pop("DUPLEX_PORT_BASE", None)
    else:
        env["DUPLEX_PORT_BASE"] = str(settings.port_base)
    env["CLINIC_ADMIN"] = "1"
    return env


def _pnpm_command() -> list[str]:
    pnpm = shutil.which("pnpm")
    if pnpm is None:
        return ["pnpm"]
    return [pnpm]


def run_stack(
    settings: Settings,
    *,
    engines: Literal["real", "fake"],
    seed: int = DEFAULT_SEED,
    phone: bool = False,
    echo: Callable[..., None] = typer.echo,
    supervisor: ProcessSupervisor | None = None,
) -> int:
    """Start clinic, agent and web, print their URLs and supervise until Ctrl-C."""
    ports = settings.ports
    env = _child_env(settings)
    runner = supervisor or ProcessSupervisor()
    try:
        runner.start(
            "clinic",
            [*console_command("clinic", "clinic.cli", "main"), "serve", "--seed", str(seed)],
            env=env,
            cwd=REPO_ROOT,
        )
        clinic_url = f"http://127.0.0.1:{ports.clinic}"
        if not _wait_for_url(runner, f"{clinic_url}/services", timeout_s=CLINIC_TIMEOUT_S):
            echo("duplex dev: the clinic did not start; see the log above", err=True)
            return 1

        agent = runner.start(
            "agent",
            [
                *console_command("duplex", "duplex.cli", "main"),
                "serve",
                "--engines",
                engines,
                *(["--phone"] if phone else []),
            ],
            env=env,
            cwd=REPO_ROOT,
        )
        agent_url = f"http://127.0.0.1:{ports.agent}"
        started = time.monotonic()
        health = _wait_for_health(runner, f"{agent_url}/api/health", timeout_s=AGENT_TIMEOUT_S)
        if health is None:
            user = gpu_user() if engines == "real" else None
            if user is not None and not user.in_group(agent.pid):
                echo(
                    f"duplex dev: gave up waiting for the GPU, in use by {user}. Try again "
                    "when that is done, or run `make dev-fake`, which needs no GPU",
                    err=True,
                )
            else:
                echo(
                    "duplex dev: the agent API did not become ready (models not loaded); "
                    "see the log above",
                    err=True,
                )
            return 1
        ready_s = time.monotonic() - started
        if ready_s > AGENT_READY_BUDGET_S:
            echo(
                f"duplex dev: the agent took {ready_s:.0f} s to become ready "
                f"(DoD budget {AGENT_READY_BUDGET_S:.0f} s; the machine is loaded)",
                err=True,
            )

        runner.start(
            "web",
            [
                *_pnpm_command(),
                "dev",
                "--port",
                str(ports.web),
                "--strictPort",
            ],
            env=env,
            # Not ``pnpm -C web``: corepack reads the pinned pnpm version from
            # the working directory, before pnpm sees its own options.
            cwd=REPO_ROOT / "web",
        )
        web_url = f"http://127.0.0.1:{ports.web}"
        if not _wait_for_url(runner, f"{web_url}/", timeout_s=WEB_TIMEOUT_S):
            echo("duplex dev: the web dev server did not start; see the log above", err=True)
            return 1

        echo(f"duplex dev: web    {web_url}/?agent={agent_url}")
        echo(f"duplex dev: agent  {agent_url}  (engines: {engines}, ready in {ready_s:.1f} s)")
        echo(f"duplex dev: clinic {clinic_url}  (seed {seed}, admin on)")
        models = health.get("models")
        if isinstance(models, dict) and models:
            echo("duplex dev: models " + ", ".join(f"{name}={v}" for name, v in models.items()))
        echo(f"duplex dev: jaeger http://127.0.0.1:{ports.jaeger_ui}")
        echo("duplex dev: Ctrl-C stops all three processes")
        return runner.wait_forever()
    finally:
        runner.stop()


def _dev(*, engines: Literal["real", "fake"], seed: int = DEFAULT_SEED, phone: bool = False) -> int:
    """Check the prerequisites, then run the stack (the testable body)."""
    from duplex.core.config import load_settings

    settings = load_settings()
    if not infra_ready(settings.ports):
        typer.echo(
            "duplex dev: LiveKit and Jaeger are not running; run `make infra-up` and try again",
            err=True,
        )
        return 1
    if not web_deps_ready():
        typer.echo("duplex dev: web dependencies are missing; run `make setup` first", err=True)
        return 1
    return run_stack(settings, engines=engines, seed=seed, phone=phone)


def dev_command(
    engines: str = typer.Option(
        "real", "--engines", help="Engine profile: 'real' (MLX/ONNX) or 'fake'."
    ),
    seed: int = typer.Option(DEFAULT_SEED, "--seed", help="Clinic data seed."),
    phone: bool = typer.Option(
        False, "--phone", help="Also answer phone calls (docs/telephony.md)."
    ),
) -> None:
    """Start the local development stack (agent, clinic, web)."""
    raise typer.Exit(_dev(engines=_profile(engines), seed=seed, phone=phone))
