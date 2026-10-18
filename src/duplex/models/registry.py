"""The pinned model registry: read ``config/models.lock.toml``, pull, verify, locate.

Every model file Duplex loads is pinned by repository, commit revision, size
and sha256 in ``config/models.lock.toml`` (PRD section 5, "Reproducibility").
This module turns that lock into actions:

* :meth:`Registry.pull` downloads a profile into
  ``~/.cache/duplex/models/<model>/<revision>/…`` (override with
  ``DUPLEX_MODELS_DIR``), resuming ``.part`` files with HTTP Range and
  verifying sha256 before an atomic rename;
* :meth:`Registry.verify` re-checks the local files without downloading;
* :meth:`Registry.model_path` prints where an engine should load from;
* :meth:`Registry.lock_entry` queries the upstream (Hugging Face API or
  GitHub raw) and prints a lock entry, which is how the lock was built.

Engines later load from the local directory, so nothing at run time depends on
the network. ``httpx`` is the only third-party import (no new dependency).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import httpx

from duplex.core.config import DEFAULT_MODELS_DIR

__all__ = [
    "DEFAULT_LOCK_PATH",
    "GITHUB_BASE_URL",
    "HF_BASE_URL",
    "Lock",
    "LockedModel",
    "ModelFile",
    "ModelStatus",
    "ProfileStatus",
    "Registry",
    "RegistryError",
    "registry_from_env",
]

HF_BASE_URL: Final = "https://huggingface.co"
GITHUB_BASE_URL: Final = "https://raw.githubusercontent.com"
#: Repository-relative location of the lock file.
DEFAULT_LOCK_PATH: Final = Path(__file__).resolve().parents[3] / "config" / "models.lock.toml"
#: Suffix of an in-progress download.
PART_SUFFIX: Final = ".part"
_DOWNLOAD_CHUNK: Final = 1 << 16

Source = Literal["huggingface", "github"]


class RegistryError(RuntimeError):
    """A lock, download or verification failure with a user-readable message."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    """One pinned file: repository-relative path, size in bytes, sha256 hex."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class LockedModel:
    """One model entry of the lock: where it comes from and every pinned file."""

    name: str
    source: str  # "huggingface" or "github"; validated while loading the lock
    repo: str
    revision: str
    license: str
    files: tuple[ModelFile, ...]


@dataclass(frozen=True, slots=True)
class Lock:
    """The parsed lock file: profiles (name -> model names) and models."""

    version: int
    profiles: Mapping[str, tuple[str, ...]]
    models: tuple[LockedModel, ...]

    def model(self, name: str) -> LockedModel:
        for model in self.models:
            if model.name == name:
                return model
        known = ", ".join(model.name for model in self.models)
        msg = f"unknown model {name!r}; known models: {known}"
        raise RegistryError(msg)

    def profile(self, name: str) -> tuple[LockedModel, ...]:
        members = self.profiles.get(name)
        if members is None:
            known = ", ".join(sorted(self.profiles))
            msg = f"unknown profile {name!r}; known profiles: {known}"
            raise RegistryError(msg)
        return tuple(self.model(member) for member in members)


@dataclass(frozen=True, slots=True)
class ModelStatus:
    """Verification result for one model: how many files are OK and what is not."""

    name: str
    revision: str
    files_total: int
    files_ok: int
    problems: tuple[tuple[str, str], ...]

    @property
    def ok(self) -> bool:
        return self.files_ok == self.files_total and not self.problems

    def problem_summary(self) -> str:
        """``missing: a, b; sha256 mismatch: c`` for the failing files."""
        grouped: dict[str, list[str]] = {}
        for path, reason in self.problems:
            grouped.setdefault(reason, []).append(path)
        return "; ".join(f"{reason}: {', '.join(paths)}" for reason, paths in grouped.items())


@dataclass(frozen=True, slots=True)
class ProfileStatus:
    """Verification result for a profile; ``expected_models`` counts the profile."""

    profile: str
    models: tuple[ModelStatus, ...]
    expected_models: int

    @property
    def verified_models(self) -> int:
        return sum(1 for model in self.models if model.ok)

    @property
    def total_models(self) -> int:
        return self.expected_models

    @property
    def ok(self) -> bool:
        return self.verified_models == self.total_models and len(self.models) == self.total_models


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_lock(path: Path) -> Lock:
    """Parse and validate the lock file; unknown profile members are errors."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        msg = f"model lock file not found: {path}"
        raise RegistryError(msg) from None
    data: dict[str, Any] = tomllib.loads(raw)
    profiles = {
        name: tuple(str(member) for member in members)
        for name, members in data.get("profiles", {}).items()
    }
    models: list[LockedModel] = []
    for entry in data.get("models", []):
        files = tuple(
            ModelFile(path=str(item["path"]), size=int(item["size"]), sha256=str(item["sha256"]))
            for item in entry["files"]
        )
        source = str(entry.get("source", "huggingface"))
        if source not in ("huggingface", "github"):
            msg = f"{entry['name']}: unsupported source {source!r} in the lock"
            raise RegistryError(msg)
        models.append(
            LockedModel(
                name=str(entry["name"]),
                source=source,
                repo=str(entry["repo"]),
                revision=str(entry["revision"]),
                license=str(entry.get("license", "")),
                files=files,
            )
        )
    lock = Lock(version=int(data.get("version", 1)), profiles=profiles, models=tuple(models))
    for members in lock.profiles.values():
        for member in members:
            lock.model(member)  # raises for unknown names
    return lock


class Registry:
    """Lock-backed model management. Base URLs are injectable for tests."""

    def __init__(
        self,
        *,
        lock_path: Path = DEFAULT_LOCK_PATH,
        models_dir: Path = DEFAULT_MODELS_DIR,
        hf_base_url: str = HF_BASE_URL,
        github_base_url: str = GITHUB_BASE_URL,
        client: httpx.Client | None = None,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.models_dir = Path(models_dir)
        self.hf_base_url = hf_base_url.rstrip("/")
        self.github_base_url = github_base_url.rstrip("/")
        self._client = client
        self._lock: Lock | None = None

    @property
    def lock(self) -> Lock:
        """The parsed lock file, read once."""
        if self._lock is None:
            self._lock = load_lock(self.lock_path)
        return self._lock

    # -- locations -----------------------------------------------------------

    def model_dir(self, model: LockedModel) -> Path:
        """The local directory for one model at its pinned revision."""
        return self.models_dir / model.name / model.revision

    def file_path(self, model: LockedModel, model_file: ModelFile) -> Path:
        """The local path one pinned file is downloaded to."""
        return self.model_dir(model) / model_file.path

    def model_path(self, name: str) -> Path:
        """The local directory for the model called ``name``."""
        return self.model_dir(self.lock.model(name))

    def profile(self, name: str) -> tuple[LockedModel, ...]:
        """The models that make up profile ``name``, in lock order."""
        return self.lock.profile(name)

    def file_url(self, model: LockedModel, model_file: ModelFile) -> str:
        """The pinned download URL for one file."""
        if model.source == "huggingface":
            return f"{self.hf_base_url}/{model.repo}/resolve/{model.revision}/{model_file.path}"
        if model.source == "github":
            return f"{self.github_base_url}/{model.repo}/{model.revision}/{model_file.path}"
        msg = f"{model.name}: unsupported source {model.source!r}"
        raise RegistryError(msg)

    # -- verification --------------------------------------------------------

    def verify(self, profile: str) -> ProfileStatus:
        """Check every file of every model in ``profile``; never downloads."""
        models = self.profile(profile)
        statuses = tuple(self._verify_model(model) for model in models)
        return ProfileStatus(profile=profile, models=statuses, expected_models=len(models))

    def _verify_model(self, model: LockedModel) -> ModelStatus:
        problems: list[tuple[str, str]] = []
        for model_file in model.files:
            reason = self._file_problem(self.file_path(model, model_file), model_file)
            if reason is not None:
                problems.append((model_file.path, reason))
        return ModelStatus(
            name=model.name,
            revision=model.revision,
            files_total=len(model.files),
            files_ok=len(model.files) - len(problems),
            problems=tuple(problems),
        )

    @staticmethod
    def _file_problem(path: Path, expected: ModelFile) -> str | None:
        if not path.is_file():
            return "missing"
        actual_size = path.stat().st_size
        if actual_size != expected.size:
            return f"size mismatch ({actual_size} != {expected.size})"
        if _sha256_file(path) != expected.sha256:
            return "sha256 mismatch"
        return None

    # -- downloads -----------------------------------------------------------

    def pull(
        self,
        profile: str,
        *,
        on_model: Callable[[ModelStatus], None] | None = None,
    ) -> ProfileStatus:
        """Download and verify every file of ``profile``.

        Files that already verify are skipped; partial ``.part`` files resume
        with HTTP Range. Raises :class:`RegistryError` on the first model whose
        files cannot be downloaded and verified.
        """
        models = self.profile(profile)
        statuses: list[ModelStatus] = []
        with self._client_cm() as client:
            for model in models:
                status = self._pull_model(model, client)
                statuses.append(status)
                if on_model is not None:
                    on_model(status)
                if not status.ok:
                    msg = f"{model.name}: {status.problem_summary()}"
                    raise RegistryError(msg)
        return ProfileStatus(profile=profile, models=tuple(statuses), expected_models=len(models))

    def _pull_model(self, model: LockedModel, client: httpx.Client) -> ModelStatus:
        problems: list[tuple[str, str]] = []
        for model_file in model.files:
            destination = self.file_path(model, model_file)
            reason = self._file_problem(destination, model_file)
            if reason is None:
                continue
            try:
                self._download_file(
                    client, self.file_url(model, model_file), destination, model_file
                )
            except RegistryError as exc:
                problems.append((model_file.path, str(exc)))
        return ModelStatus(
            name=model.name,
            revision=model.revision,
            files_total=len(model.files),
            files_ok=len(model.files) - len(problems),
            problems=tuple(problems),
        )

    def _download_file(
        self,
        client: httpx.Client,
        url: str,
        destination: Path,
        expected: ModelFile,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        part = destination.with_name(destination.name + PART_SUFFIX)
        for _ in range(2):
            resume_from = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}
            try:
                with client.stream("GET", url, headers=headers) as response:
                    if response.status_code == 416 and resume_from:
                        # The .part file is not a valid prefix; start over.
                        part.unlink(missing_ok=True)
                        continue
                    response.raise_for_status()
                    append = resume_from > 0 and response.status_code == 206
                    with part.open("ab" if append else "wb") as handle:
                        for chunk in response.iter_bytes(_DOWNLOAD_CHUNK):
                            handle.write(chunk)
            except httpx.HTTPError as exc:
                msg = f"download failed: {exc}"
                raise RegistryError(msg) from exc
            if _sha256_file(part) == expected.sha256:
                os.replace(part, destination)
                return
            part.unlink(missing_ok=True)
        msg = f"sha256 mismatch after download (expected {expected.sha256})"
        raise RegistryError(msg)

    @contextlib.contextmanager
    def _client_cm(self) -> Iterator[httpx.Client]:
        if self._client is not None:
            yield self._client
            return
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, read=600.0)) as client:
            yield client

    # -- lock building -------------------------------------------------------

    def lock_entry(
        self,
        repo: str,
        revision: str,
        *,
        source: str = "huggingface",
        files: Sequence[str] | None = None,
        name: str | None = None,
    ) -> str:
        """Print a ``[[models]]`` lock entry for ``repo`` at ``revision``.

        For Hugging Face, LFS hashes come from the API and every other selected
        file is downloaded and hashed. For GitHub, every selected file is
        downloaded from the pinned commit. Without ``files`` the Hugging Face
        entry lists every file in the repository.
        """
        if source == "huggingface":
            entries = self._huggingface_files(repo, revision, files)
        elif source == "github":
            if not files:
                msg = "github sources need --files (there is no listing API used here)"
                raise RegistryError(msg)
            entries = self._github_files(repo, revision, files)
        else:
            msg = f"unsupported source {source!r}"
            raise RegistryError(msg)
        model_name = name or repo.rsplit("/", 1)[-1]
        lines = [
            "[[models]]",
            f'name = "{model_name}"',
            f'source = "{source}"',
            f'repo = "{repo}"',
            f'revision = "{revision}"',
            "files = [",
        ]
        lines.extend(
            f'  {{ path = "{entry.path}", size = {entry.size}, sha256 = "{entry.sha256}" }},'
            for entry in entries
        )
        lines.append("]")
        return "\n".join(lines)

    def _huggingface_files(
        self, repo: str, revision: str, selected: Sequence[str] | None
    ) -> list[ModelFile]:
        wanted = set(selected) if selected else None
        url = f"{self.hf_base_url}/api/models/{repo}/revision/{revision}?blobs=true"
        with self._client_cm() as client:
            response = client.get(url)
            try:
                response.raise_for_status()
            except httpx.HTTPError as exc:
                msg = f"{repo}: Hugging Face API request failed: {exc}"
                raise RegistryError(msg) from exc
            payload = response.json()
            entries: list[ModelFile] = []
            for sibling in payload.get("siblings", []):
                path = str(sibling["rfilename"])
                if wanted is not None and path not in wanted:
                    continue
                lfs = sibling.get("lfs") or {}
                size = sibling.get("size") or lfs.get("size")
                sha256 = lfs.get("sha256")
                if sha256 is None:
                    data = client.get(f"{self.hf_base_url}/{repo}/resolve/{revision}/{path}")
                    data.raise_for_status()
                    sha256 = hashlib.sha256(data.content).hexdigest()
                    size = len(data.content)
                if size is None:
                    msg = f"{repo}/{path}: the API reported no size"
                    raise RegistryError(msg)
                entries.append(ModelFile(path=path, size=int(size), sha256=str(sha256)))
        return entries

    def _github_files(self, repo: str, revision: str, files: Sequence[str]) -> list[ModelFile]:
        entries: list[ModelFile] = []
        with self._client_cm() as client:
            for path in files:
                response = client.get(f"{self.github_base_url}/{repo}/{revision}/{path}")
                try:
                    response.raise_for_status()
                except httpx.HTTPError as exc:
                    msg = f"{repo}/{path}@{revision}: download failed: {exc}"
                    raise RegistryError(msg) from exc
                entries.append(
                    ModelFile(
                        path=path,
                        size=len(response.content),
                        sha256=hashlib.sha256(response.content).hexdigest(),
                    )
                )
        return entries


def registry_from_env() -> Registry:
    """Build the default registry from ``DUPLEX_*`` environment variables."""
    from duplex.core.config import Settings

    settings = Settings.from_env()
    lock_override = os.environ.get("DUPLEX_MODELS_LOCK", "").strip()
    return Registry(
        lock_path=Path(lock_override) if lock_override else DEFAULT_LOCK_PATH,
        models_dir=settings.models_dir,
        hf_base_url=os.environ.get("DUPLEX_HF_BASE_URL", "").strip() or HF_BASE_URL,
        github_base_url=os.environ.get("DUPLEX_GITHUB_BASE_URL", "").strip() or GITHUB_BASE_URL,
    )
