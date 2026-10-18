"""A 10-line cross-process GPU lock for the model spike.

Every real-model run in this directory holds ``~/.cache/duplex/gpu.lock``
(fcntl.flock, exclusive) so two agents never touch Metal at once. The lock
file itself is empty; the OS releases the lock when the process exits.

    from gpu_lock import gpu_lock

    with gpu_lock("kokoro"):
        ...  # load and run the model
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOCK_PATH = Path(os.environ.get("DUPLEX_GPU_LOCK", Path.home() / ".cache" / "duplex" / "gpu.lock"))


@contextmanager
def gpu_lock(label: str = "model") -> Iterator[None]:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a+") as handle:
        print(f"gpu lock: waiting for {LOCK_PATH} ({label})", flush=True)
        fcntl.flock(handle, fcntl.LOCK_EX)
        print(f"gpu lock: acquired ({label})", flush=True)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            print(f"gpu lock: released ({label})", flush=True)
