"""Model execution layer: hosts, the model registry and the cross-process GPU lock.

``ModelHost`` gives every model one dedicated OS thread with an asyncio-facing
priority queue; ``GpuLock`` serializes real-model work across processes;
``registry`` (issue #12) pulls and verifies pinned model files.
"""

from duplex.models.gpu_lock import DEFAULT_LOCK_PATH, GpuLock, GpuLockTimeout
from duplex.models.host import Cancelled, HostClosedError, HostStats, ModelHost

__all__ = [
    "DEFAULT_LOCK_PATH",
    "Cancelled",
    "GpuLock",
    "GpuLockTimeout",
    "HostClosedError",
    "HostStats",
    "ModelHost",
]
