"""Question (a)(2): does real audio flow browser <-> Python SDK?

Phase 1 (browser -> Python): headless Chromium (Playwright, fake media device)
joins with livekit-client and publishes a 997 Hz WAV as its microphone; a
Python participant subscribes and measures RMS / frequency / packets.

Phase 2 (Python -> browser): the Python SDK publishes the tone; the browser
receives it and reports inbound-rtp stats (bytes/packets) plus the selected
ICE pair via ``track.getRTCStatsReport()``.

Run from the repo root (stack up, Node available, web/node_modules installed):

    DUPLEX_PORT_BASE=12000 uv run python spikes/livekit/browser_audio.py

The script re-invokes itself for the Python-side participant
(``--role receive|publish``); do not run those roles directly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import wave
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from common import (
    PORT_BASE,
    TMP_DIR,
    WS_URL,
    connect,
    make_frame,
    mint_token,
    receive_until,
    result_line,
    selected_ice,
    tone_pcm,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DRIVER = HERE / "browser" / "driver.mjs"


def write_tone_wav(path: Path, seconds: float = 15.0, sample_rate: int = 48000) -> None:
    pcm = tone_pcm(seconds, sample_rate=sample_rate)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


def start_static_server() -> tuple[ThreadingHTTPServer, int]:
    handler = partial(_QuietHandler, directory=str(REPO_ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, int(server.server_address[1])


async def python_side(role: str, room_name: str, seconds: float, output: Path) -> None:
    """The Python participant used by each phase; writes its report to output."""
    identity = f"spike-py-{role}"
    room = await connect(WS_URL, mint_token(identity, room_name))
    if role == "receive":
        received = await receive_until(room, timeout_s=seconds, sample_rate=16000)
        report = received.report("python-receive")
        report["ice"] = [ice.__dict__ for ice in await selected_ice(room)]
    else:
        source = rtc_imports().AudioSource(48000, 1)
        track = rtc_imports().LocalAudioTrack.create_audio_track("tone", source)
        options = rtc_imports().TrackPublishOptions()
        options.source = rtc_imports().TrackSource.SOURCE_MICROPHONE
        await room.local_participant.publish_track(track, options)
        pcm = tone_pcm(seconds, sample_rate=48000)
        frame_samples = 960
        deadline = time.monotonic()
        for i in range(0, len(pcm), frame_samples):
            await source.capture_frame(make_frame(pcm[i : i + frame_samples], 48000))
            deadline += frame_samples / 48000
            delay = deadline - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
        await source.wait_for_playout()
        report = {
            "pushed_seconds": seconds,
            "ice": [ice.__dict__ for ice in await selected_ice(room)],
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(output.write_text, json.dumps(report, indent=2, sort_keys=True))
    await room.disconnect()


def rtc_imports() -> object:
    import livekit.rtc as rtc

    return rtc


def run_driver(
    mode: str, page_url: str, out_path: Path, wav: Path | None, attempts: int = 2
) -> dict[str, object]:
    node = shutil.which("node")
    if node is None:
        msg = "node not found on PATH (activate fnm first)"
        raise RuntimeError(msg)
    command = [
        node,
        str(DRIVER),
        "--mode",
        mode,
        "--page-url",
        page_url,
        "--hold-ms",
        "8000",
        "--out",
        str(out_path),
    ]
    if wav is not None:
        command += ["--wav", str(wav)]
    last: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, attempts + 1):
        proc = subprocess.run(command, capture_output=True, text=True, timeout=150, check=False)
        print(f"driver[{mode}] attempt {attempt} rc={proc.returncode}")
        for line in (proc.stdout + proc.stderr).splitlines():
            if "DRIVER:" in line or "error" in line.lower():
                print(f"  {line[:400]}")
        if proc.returncode == 0:
            return json.loads(out_path.read_text())
        last = proc
    msg = f"driver failed after {attempts} attempts (rc={last.returncode if last else '?'})"
    raise RuntimeError(msg)


def spawn_python(role: str, room_name: str, seconds: float, output: Path) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--role",
            role,
            "--room",
            room_name,
            "--seconds",
            str(seconds),
            "--output",
            str(output),
        ],
        cwd=str(HERE),
        text=True,
    )


def page_url(port: int, mode: str, room_name: str, identity: str) -> str:
    query = urllib.parse.urlencode(
        {
            "mode": mode,
            "url": WS_URL,
            "token": mint_token(identity, room_name),
            "hold_ms": "8000",
        }
    )
    return f"http://127.0.0.1:{port}/spikes/livekit/browser/page.html?{query}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["receive", "publish"], default=None)
    parser.add_argument("--room", default=None)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.role is not None:
        asyncio.run(python_side(args.role, args.room, args.seconds, Path(args.output)))
        return

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    wav = TMP_DIR / "tone_997_48k.wav"
    write_tone_wav(wav)
    server, port = start_static_server()
    print(f"page server: http://127.0.0.1:{port} (repo root {REPO_ROOT})")

    try:
        # Phase 1: browser publishes, Python receives.
        room_1 = f"spike-b2p-{int(time.time())}"
        recv_out = TMP_DIR / "phase1_receiver.json"
        recv_proc = spawn_python("receive", room_1, 20.0, recv_out)
        time.sleep(2.0)
        browser_pub = run_driver(
            "publish",
            page_url(port, "publish", room_1, "spike-browser-pub"),
            TMP_DIR / "phase1_browser.json",
            wav,
        )
        recv_proc.wait(timeout=40)
        phase1_python = json.loads(recv_out.read_text()) if recv_out.exists() else {}
        phase1 = {"python_receiver": phase1_python, "browser_publisher": browser_pub["state"]}

        # Phase 2: Python publishes, browser receives.
        room_2 = f"spike-p2b-{int(time.time())}"
        pub_out = TMP_DIR / "phase2_publisher.json"
        pub_proc = spawn_python("publish", room_2, 14.0, pub_out)
        time.sleep(1.5)
        browser_recv = run_driver(
            "receive",
            page_url(port, "receive", room_2, "spike-browser-recv"),
            TMP_DIR / "phase2_browser.json",
            None,
        )
        pub_proc.wait(timeout=40)
        phase2_python = json.loads(pub_out.read_text()) if pub_out.exists() else {}
        phase2 = {
            "browser_receiver": browser_recv["state"],
            "browser_stats": browser_recv["stats"],
            "python_publisher": phase2_python,
        }
    finally:
        server.shutdown()

    result_line({"phase1_browser_to_python": phase1, "phase2_python_to_browser": phase2})
    print(json.dumps({"phase1": phase1, "phase2": phase2}, indent=2)[:4000])


if __name__ == "__main__":
    print(f"stack: base {PORT_BASE} -> {WS_URL}")
    main()
