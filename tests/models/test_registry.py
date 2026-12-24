"""Model registry tests: lock parsing, pull/verify/resume, CLI output — no internet.

Every download test runs against a local HTTP fixture server (bound to an
ephemeral port) that supports HTTP Range, so the resume path is exercised for
real without touching the network.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from duplex.cli import app as duplex_app
from duplex.models.registry import (
    DEFAULT_LOCK_PATH,
    PART_SUFFIX,
    Registry,
    RegistryError,
    load_lock,
)

runner = CliRunner()


class FixtureServer:
    """A threaded localhost HTTP server with injectable routes and Range support."""

    def __init__(self) -> None:
        self.routes: dict[str, bytes] = {}
        self.requests: list[tuple[str, str | None]] = []
        handler = self._handler()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_port}"

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def add(self, path: str, body: bytes) -> None:
        self.routes[path] = body

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                server.requests.append((self.path, self.headers.get("Range")))
                body = server.routes.get(self.path)
                if body is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                range_header = self.headers.get("Range")
                if range_header and range_header.startswith("bytes="):
                    start = int(range_header[len("bytes=") :].split("-")[0])
                    if start >= len(body):
                        self.send_response(416)
                        self.end_headers()
                        return
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
                    payload = body[start:]
                else:
                    self.send_response(200)
                    payload = body
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:  # silence the test log
                return

        return Handler


@pytest.fixture
def server() -> Iterator[FixtureServer]:
    fixture = FixtureServer()
    fixture.start()
    try:
        yield fixture
    finally:
        fixture.stop()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lock_text(models: list[tuple[str, str, str, list[tuple[str, bytes]]]]) -> str:
    """Build a lock file: (name, repo, revision, [(path, body)]) per model."""
    local_members = ", ".join(f'"{name}"' for name, _, _, _ in models)
    lines = [
        "version = 1",
        "",
        "[profiles]",
        'ci = ["tiny"]',
        f"local = [{local_members}]",
        "",
    ]
    for name, repo, revision, files in models:
        lines += [
            "[[models]]",
            f'name = "{name}"',
            'source = "huggingface"',
            f'repo = "{repo}"',
            f'revision = "{revision}"',
            "files = [",
        ]
        lines += [
            f'  {{ path = "{path}", size = {len(body)}, sha256 = "{sha256(body)}" }},'
            for path, body in files
        ]
        lines += ["]", ""]
    return "\n".join(lines)


def make_registry(
    tmp_path: Path,
    server: FixtureServer,
    models: list[tuple[str, str, str, list[tuple[str, bytes]]]],
    *,
    lock_name: str = "models.lock.toml",
) -> Registry:
    lock_path = tmp_path / lock_name
    lock_path.write_text(lock_text(models), encoding="utf-8")
    for _, repo, revision, files in models:
        for path, body in files:
            server.add(f"/{repo}/resolve/{revision}/{path}", body)
    return Registry(
        lock_path=lock_path,
        models_dir=tmp_path / "models",
        hf_base_url=server.base_url,
        github_base_url=server.base_url,
    )


TINY = ("tiny", "acme/tiny", "a" * 40, [("weights.bin", b"tiny-model-bytes")])
SMALL = ("small", "acme/small", "b" * 40, [("weights.bin", b"small-model-bytes" * 100)])


def test_verify_reports_missing_files_by_name(tmp_path: Path, server: FixtureServer) -> None:
    registry = make_registry(tmp_path, server, [TINY, SMALL])
    report = registry.verify("local")
    assert report.ok is False
    assert report.verified_models == 0
    assert report.total_models == 2
    assert report.models[0].problems == (("weights.bin", "missing"),)
    assert "missing: weights.bin" in report.models[0].problem_summary()


def test_pull_downloads_verifies_and_skips_complete_files(
    tmp_path: Path, server: FixtureServer
) -> None:
    registry = make_registry(tmp_path, server, [TINY, SMALL])
    report = registry.pull("local")
    assert report.ok is True
    assert report.verified_models == 2
    tiny_file = registry.file_path(
        registry.lock.model("tiny"), registry.lock.model("tiny").files[0]
    )
    assert tiny_file.read_bytes() == b"tiny-model-bytes"
    assert not tiny_file.with_name(tiny_file.name + PART_SUFFIX).exists()

    requests_before = len(server.requests)
    again = registry.pull("local")
    assert again.ok is True
    assert len(server.requests) == requests_before, "verified files must not be re-downloaded"


def test_pull_resumes_a_part_file_with_http_range(tmp_path: Path, server: FixtureServer) -> None:
    registry = make_registry(tmp_path, server, [TINY])
    model = registry.lock.model("tiny")
    destination = registry.file_path(model, model.files[0])
    destination.parent.mkdir(parents=True)
    body = b"tiny-model-bytes"
    part = destination.with_name(destination.name + PART_SUFFIX)
    part.write_bytes(body[:7])

    report = registry.pull("ci")
    assert report.ok is True
    assert destination.read_bytes() == body
    assert not part.exists()
    assert (f"/acme/tiny/resolve/{'a' * 40}/weights.bin", "bytes=7-") in server.requests


def test_pull_fails_on_hash_mismatch(tmp_path: Path, server: FixtureServer) -> None:
    registry = make_registry(tmp_path, server, [TINY])
    server.routes[f"/acme/tiny/resolve/{'a' * 40}/weights.bin"] = b"corrupted-bytes"
    with pytest.raises(RegistryError, match="sha256 mismatch"):
        registry.pull("ci")
    destination = registry.model_path("tiny") / "weights.bin"
    assert not destination.exists()
    assert not destination.with_name(destination.name + PART_SUFFIX).exists()


def test_pull_fails_on_missing_file(tmp_path: Path, server: FixtureServer) -> None:
    registry = make_registry(tmp_path, server, [TINY])
    del server.routes[f"/acme/tiny/resolve/{'a' * 40}/weights.bin"]
    with pytest.raises(RegistryError, match="download failed"):
        registry.pull("ci")


def test_profile_selection_downloads_only_that_profile(
    tmp_path: Path, server: FixtureServer
) -> None:
    registry = make_registry(tmp_path, server, [TINY, SMALL])
    registry.pull("ci")
    requested = {path for path, _ in server.requests}
    assert any("acme/tiny" in path for path in requested)
    assert not any("acme/small" in path for path in requested)


def test_unknown_profile_and_model_raise(tmp_path: Path, server: FixtureServer) -> None:
    registry = make_registry(tmp_path, server, [TINY])
    with pytest.raises(RegistryError, match="unknown profile"):
        registry.verify("nope")
    with pytest.raises(RegistryError, match="unknown model"):
        registry.model_path("nope")


def test_lock_with_unknown_profile_member_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.lock.toml"
    path.write_text('version = 1\n[profiles]\nci = ["ghost"]\n', encoding="utf-8")
    with pytest.raises(RegistryError, match="unknown model 'ghost'"):
        load_lock(path)


def test_lock_entry_hashes_lfs_and_plain_files(tmp_path: Path, server: FixtureServer) -> None:
    revision = "c" * 40
    plain = b'{"model_type": "tiny"}'
    lfs = b"lfs-bytes" * 50
    api = {
        "sha": revision,
        "siblings": [
            {"rfilename": "config.json", "size": len(plain)},
            {
                "rfilename": "weights.safetensors",
                "size": len(lfs),
                "lfs": {"sha256": sha256(lfs)},
            },
        ],
    }
    server.add(f"/api/models/acme/tiny/revision/{revision}?blobs=true", json.dumps(api).encode())
    server.add(f"/acme/tiny/resolve/{revision}/config.json", plain)
    registry = Registry(
        lock_path=tmp_path / "unused.toml",
        models_dir=tmp_path / "models",
        hf_base_url=server.base_url,
    )
    entry = registry.lock_entry("acme/tiny", revision, files=["config.json", "weights.safetensors"])
    assert 'name = "tiny"' in entry
    assert 'source = "huggingface"' in entry
    assert f'revision = "{revision}"' in entry
    assert f'sha256 = "{sha256(plain)}"' in entry
    assert f'sha256 = "{sha256(lfs)}"' in entry
    assert f"size = {len(lfs)}" in entry


def test_cli_pull_prints_the_documented_final_line(
    tmp_path: Path, server: FixtureServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = make_registry(tmp_path, server, [TINY])
    monkeypatch.setenv("DUPLEX_MODELS_LOCK", str(registry.lock_path))
    monkeypatch.setenv("DUPLEX_MODELS_DIR", str(registry.models_dir))
    monkeypatch.setenv("DUPLEX_HF_BASE_URL", server.base_url)

    result = runner.invoke(duplex_app, ["models", "pull", "--profile", "ci"])
    assert result.exit_code == 0, result.output
    lines = result.output.strip().splitlines()
    assert lines[-1] == "models: 1/1 verified (sha256 OK)"
    assert lines[0] == "tiny: 1/1 files verified (sha256 OK)"


def test_cli_verify_exits_1_and_names_missing_files(
    tmp_path: Path, server: FixtureServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = make_registry(tmp_path, server, [TINY])
    monkeypatch.setenv("DUPLEX_MODELS_LOCK", str(registry.lock_path))
    monkeypatch.setenv("DUPLEX_MODELS_DIR", str(registry.models_dir))

    result = runner.invoke(duplex_app, ["models", "verify", "--profile", "ci"])
    assert result.exit_code == 1
    assert "missing: weights.bin" in result.output
    assert "models: FAIL" in result.stderr


def test_cli_path_prints_the_model_directory(
    tmp_path: Path, server: FixtureServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = make_registry(tmp_path, server, [TINY])
    monkeypatch.setenv("DUPLEX_MODELS_LOCK", str(registry.lock_path))
    monkeypatch.setenv("DUPLEX_MODELS_DIR", str(registry.models_dir))

    result = runner.invoke(duplex_app, ["models", "path", "tiny"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == str(registry.model_path("tiny"))
    assert result.output.strip().endswith(f"tiny/{'a' * 40}")


def test_committed_lock_is_well_formed() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    assert lock.version == 1
    assert set(lock.profiles) == {"ci", "local", "full", "s2s"}
    assert lock.profiles["ci"] == ("silero-vad", "smart-turn")
    assert len(lock.profiles["local"]) == 5
    assert len(lock.profiles["full"]) == 7
    assert lock.profiles["s2s"] == ("moshi",)
    for model in lock.models:
        assert len(model.revision) == 40, model.name
        assert all(character in "0123456789abcdef" for character in model.revision), model.name
        assert model.files, model.name
        for model_file in model.files:
            assert len(model_file.sha256) == 64, (model.name, model_file.path)
            assert model_file.size > 0, (model.name, model_file.path)
    ci_bytes = sum(model_file.size for model in lock.profile("ci") for model_file in model.files)
    assert ci_bytes < 12 * 1024 * 1024, "the ci profile must stay around 11 MB"
