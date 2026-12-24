"""A process that used the LiveKit SDK ends with its own exit code.

On Linux, a native SDK thread that was still inside a Python callback when the
interpreter shut down aborted the process with code 134, after every test or
call had finished. macOS ends such a thread without the abort, so there this
test passes either way. It needs no LiveKit server.
"""

from __future__ import annotations

import subprocess
import sys

#: Exits while an SDK callback is running: each one is held for 50 ms, which
#: also gives the interpreter lock away.
SCRIPT = """
import asyncio, time
import duplex.transport.livekit_rt
import livekit.rtc as rtc
import livekit.rtc._ffi_client as ffi

event_type = ffi.proto_ffi.FfiEvent
callbacks = []

def held_event():
    callbacks.append(1)
    time.sleep(0.05)
    return event_type()

ffi.proto_ffi.FfiEvent = held_event

async def main():
    source = rtc.AudioSource(24000, 1, queue_size_ms=100)
    frame = rtc.AudioFrame.create(24000, 1, 480)
    task = asyncio.create_task(source.capture_frame(frame))
    while not callbacks:
        await asyncio.sleep(0.001)
    task.cancel()

asyncio.run(main())
"""


def test_exit_waits_for_running_sdk_callbacks() -> None:
    # The abort is a race, so one clean exit proves little.
    for _ in range(4):
        result = subprocess.run(
            [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=60, check=False
        )
        assert result.returncode == 0, result.stderr
