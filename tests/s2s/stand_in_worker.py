"""Moshi's worker process with a stand-in for the model: it repeats the caller, one block late."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

WORKER = Path(__file__).parents[2] / "baselines" / "moshi" / "worker.py"


class Parrot:
    """Says "hello there." in pieces, as Moshi does, and stops working if told to."""

    def __init__(self) -> None:
        self.blocks: list[bytes] = []

    def reset(self) -> None:
        self.blocks = []
        print("a library that prints must not break the protocol")

    def step(self, block: bytes) -> tuple[str, bytes]:
        if "--dies" in sys.argv:
            sys.exit(3)
        self.blocks.append(block)
        pieces = [" hel", "lo", " there", ".", ""]
        text = pieces[len(self.blocks) - 1] if len(self.blocks) <= len(pieces) else ""
        return text, self.blocks[-2] if len(self.blocks) > 1 else b""


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("worker", WORKER)
    assert spec is not None
    assert spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.run(Parrot)
