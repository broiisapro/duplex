"""The committed OpenAPI document for the fictional clinic API.

``schemas/clinic.openapi.json`` is the frozen contract between the clinic app
and its clients (the ``ClinicClient`` tool backend in wave 03). It is built
from ``create_app(admin=True).openapi()`` so the admin routes are documented
(their descriptions say they only exist when ``CLINIC_ADMIN=1``), serialised
with sorted keys and a trailing newline so the document is byte-identical on
every machine, and checked in by ``tests/clinic/test_openapi.py``: regenerate
with ``uv run clinic openapi``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clinic.app import create_app


def generate_document() -> dict[str, Any]:
    """The app's OpenAPI document, built with admin routes enabled."""
    return create_app(admin=True).openapi()


def dumps(document: dict[str, Any]) -> str:
    """Serialise a document deterministically: sorted keys, two-space indent, newline."""
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def default_path() -> Path:
    """``<repo>/schemas/clinic.openapi.json``; falls back to the current directory."""
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file() and (root / "src").is_dir():
        return root / "schemas" / "clinic.openapi.json"
    return Path.cwd() / "schemas" / "clinic.openapi.json"


def write_document(path: Path | None = None) -> Path:
    """Write the document to ``path`` (default :func:`default_path`) and return it."""
    target = Path(path) if path is not None else default_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps(generate_document()), encoding="utf-8")
    return target
