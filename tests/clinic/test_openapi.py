"""The committed OpenAPI document matches the app and documents every route."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from typer.testing import CliRunner

from clinic import __version__
from clinic.app import create_app
from clinic.cli import app as clinic_cli
from clinic.openapi import default_path, dumps, generate_document, write_document

#: The committed contract, relative to the repository root.
COMMITTED = Path(__file__).resolve().parents[2] / "schemas" / "clinic.openapi.json"

HTTP_METHODS = {"get", "post", "put", "patch", "delete"}

EXPECTED_PATHS = {
    "/health",
    "/services",
    "/practitioners",
    "/slots",
    "/faq",
    "/bookings/propose",
    "/bookings/confirm",
    "/bookings/{booking_id}",
    "/bookings/{booking_id}/cancel/propose",
    "/bookings/{booking_id}/cancel/confirm",
    "/admin/reset",
    "/admin/state",
}

runner = CliRunner()


def _document() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(COMMITTED.read_text(encoding="utf-8")))


def _operations(path: str) -> list[tuple[str, dict[str, Any]]]:
    return [
        (method, operation)
        for method, operation in _document()["paths"][path].items()
        if method in HTTP_METHODS
    ]


def test_committed_document_matches_the_app() -> None:
    committed = COMMITTED.read_text(encoding="utf-8")
    expected = dumps(generate_document())
    assert committed == expected, (
        "schemas/clinic.openapi.json is out of date; run: uv run clinic openapi"
    )


def test_title_version_and_fictional_label() -> None:
    info = _document()["info"]
    assert info["title"] == "Harbourview Physio (fictional demo clinic) API"
    assert info["version"] == __version__
    assert "fictional" in info["description"].lower()


def test_every_route_is_documented_with_tags_and_success_models() -> None:
    document = _document()
    assert set(document["paths"]) == EXPECTED_PATHS
    assert {tag["name"] for tag in document["tags"]} == {
        "meta",
        "clinic",
        "scheduling",
        "bookings",
        "faq",
        "admin",
    }
    for path, operations in document["paths"].items():
        methods = set(operations) & HTTP_METHODS
        assert methods, path
        for method in methods:
            operation = operations[method]
            assert operation["tags"], (path, method)
            schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
            assert schema, (path, method)


def test_success_responses_reference_component_schemas() -> None:
    for path, operations in _document()["paths"].items():
        for method, operation in operations.items():
            if method not in HTTP_METHODS:
                continue
            schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
            if "$ref" in schema:
                continue
            assert schema.get("type") == "array", (path, method, schema)
            assert "$ref" in schema.get("items", {}), (path, method, schema)


def test_error_responses_use_the_shared_shape() -> None:
    document = _document()
    assert "ErrorResponse" in document["components"]["schemas"]
    assert "HTTPValidationError" not in document["components"]["schemas"]
    for path, operations in document["paths"].items():
        for method, operation in operations.items():
            if method not in HTTP_METHODS:
                continue
            for code, response in operation["responses"].items():
                if not code.startswith("4"):
                    continue
                reference = response["content"]["application/json"]["schema"]["$ref"]
                assert reference.endswith("/ErrorResponse"), (path, method, code)


def test_admin_routes_are_documented_as_gated() -> None:
    for path in ("/admin/reset", "/admin/state"):
        for method, operation in _operations(path):
            assert "CLINIC_ADMIN=1" in operation.get("description", ""), (path, method)
    public_document = create_app(admin=False).openapi()
    assert not any("admin" in path for path in public_document["paths"])


def test_propose_and_confirm_carry_examples() -> None:
    schemas = _document()["components"]["schemas"]
    for name in (
        "ProposeBookingRequest",
        "ProposalResponse",
        "ConfirmRequest",
        "BookingConfirmed",
        "CancellationConfirmed",
    ):
        assert schemas[name].get("examples"), name


def test_document_is_deterministic_sorted_and_newline_terminated() -> None:
    text = COMMITTED.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert not text.endswith("\n\n")
    assert dumps(json.loads(text)) == text
    assert dumps(generate_document()) == dumps(generate_document())


def test_default_path_points_at_the_committed_file() -> None:
    assert default_path() == COMMITTED


def test_write_document_writes_the_same_bytes(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "clinic.openapi.json"
    written = write_document(target)
    assert written == target
    assert target.read_text(encoding="utf-8") == COMMITTED.read_text(encoding="utf-8")


def test_cli_openapi_command_writes_the_document(tmp_path: Path) -> None:
    target = tmp_path / "clinic.openapi.json"
    result = runner.invoke(clinic_cli, ["openapi", "--out", str(target)])
    assert result.exit_code == 0, result.output
    assert str(target) in result.output
    assert target.read_text(encoding="utf-8") == COMMITTED.read_text(encoding="utf-8")


def test_help_lists_the_openapi_command() -> None:
    result = runner.invoke(clinic_cli, ["--help"])
    assert result.exit_code == 0, result.output
    assert "openapi" in result.output
