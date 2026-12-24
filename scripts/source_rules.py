"""Two rules for the code in ``src`` that no linter has: part of ``make lint``.

* An ``asyncio`` queue has a size. Without one, a slow reader lets it grow until
  the memory is used up, and nothing says so.
* Nothing calls ``time.time()``. That clock jumps when the computer corrects its
  time; durations and timestamps come from the monotonic clock.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[1]
QUEUES: Final = frozenset(
    f"{module}.{name}"
    for module in ("asyncio", "asyncio.queues")
    for name in ("Queue", "LifoQueue", "PriorityQueue")
)


def _imported(tree: ast.AST) -> dict[str, str]:
    """What each imported name stands for, such as ``q`` for ``asyncio.Queue``."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    first = alias.name.split(".")[0]
                    names[first] = first
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def _name(node: ast.expr, imported: dict[str, str]) -> str:
    """The full name of what is called; empty when it isn't a plain name."""
    if isinstance(node, ast.Subscript):  # asyncio.Queue[int]()
        node = node.value
    if isinstance(node, ast.Attribute):
        owner = _name(node.value, imported)
        return f"{owner}.{node.attr}" if owner else ""
    return imported.get(node.id, "") if isinstance(node, ast.Name) else ""


def _has_no_size(call: ast.Call) -> bool:
    size = next((word.value for word in call.keywords if word.arg == "maxsize"), None)
    if size is None and call.args:
        size = call.args[0]
    if size is None:
        return not any(word.arg is None for word in call.keywords)  # **options may hold it
    try:
        value = ast.literal_eval(size)
    except ValueError:
        return False  # a constant or a setting, which this can't look up
    return not isinstance(value, int) or value <= 0


def broken_rules(source: str) -> Iterator[tuple[int, str]]:
    """The line and the problem of every broken rule in one file."""
    tree = ast.parse(source)
    imported = _imported(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _name(node.func, imported)
        if name in QUEUES and _has_no_size(node):
            yield node.lineno, "this queue can grow without limit; give it a maxsize"
        elif name == "time.time":
            yield node.lineno, "time.time() can jump; use the monotonic clock"


def main(argv: Sequence[str] | None = None) -> int:
    folders = [Path(name) for name in (sys.argv[1:] if argv is None else argv)] or [ROOT / "src"]
    found = 0
    files = sorted(path for folder in folders for path in folder.rglob("*.py"))
    for path in files:
        for line, problem in broken_rules(path.read_text(encoding="utf-8")):
            found += 1
            print(f"{path}:{line}: {problem}")
    if not files:
        print("source rules: there are no Python files to check", file=sys.stderr)
        return 1
    print(f"source rules: {found} problems in {len(files)} files")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
