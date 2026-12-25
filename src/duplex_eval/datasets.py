"""Dataset acquisition: real speech, sampled into a local cache.

The ASR benchmark needs real human speech, and no audio is committed.
``duplex-eval datasets pull <name>`` downloads a dataset once, verifies every
file's size and sha256 against ``config/datasets.lock.toml``, extracts it, keeps
a fixed seeded subset of 200 utterances, and deletes the downloads (kept with
``--keep-archive``).

Two datasets are known:

* ``librispeech-test-clean``: English, a 346 MB archive from ``openslr.org/12``
  with the transcripts inside it.
* ``fleurs-fr``: French, the test split of FLEURS ``fr_fr`` at a pinned revision,
  a 349 MB archive of float WAV files and a separate table of transcripts.

The cache layout (override the root with ``DUPLEX_DATASETS_DIR``)::

    ~/.cache/duplex/datasets/<name>/
        manifest.json          # seeded subset, transcripts, relative files
        utterances/<id>.flac   # 16-bit mono FLAC
        .download/             # resumable downloads while pulling

The utterance ids in the lock file are canonical: a pull reuses them directly,
so the subset cannot move if a Python release changes its sampler.  Without a
lock entry (a new dataset under development) the subset is
``random.Random(seed).sample(sorted(ids), n)``.

Audio is decoded on load to mono int16 at 16 kHz with soundfile (and soxr when
a file is not already 16 kHz).  No network access happens at load time.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tarfile
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import httpx
import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from duplex.audio.resample import resample

__all__ = [
    "DATASETS",
    "DatasetError",
    "DatasetManifest",
    "DatasetSpec",
    "DatasetUtterance",
    "LockEntry",
    "PullResult",
    "UtteranceMeta",
    "dataset_dir",
    "datasets_root",
    "download_archive",
    "load_lock",
    "load_manifest",
    "load_utterances",
    "pull_dataset",
]

#: Manifest format marker written by :func:`pull_dataset`.
MANIFEST_FORMAT: Final = "duplex.dataset.v1"

#: Sample rate every loaded utterance is converted to (PRD section 5).
SAMPLE_RATE: Final = 16_000

#: Committed lock: archive size, sha256 and the canonical sampled utterance ids.
LOCK_PATH: Final = Path(__file__).resolve().parents[2] / "config" / "datasets.lock.toml"


class DatasetError(RuntimeError):
    """A dataset cannot be downloaded, verified, pulled or loaded."""


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """One supported dataset: where it comes from and how it is licensed."""

    name: str
    url: str
    license: str
    archive_name: str
    sample_rate: int = SAMPLE_RATE
    #: Language of the speech, which picks the word-error normalizer.
    language: str = "en"
    #: A transcript table published next to the archive; empty when the
    #: transcripts are inside it.
    transcripts_url: str = ""
    transcripts_name: str = ""


#: The FLEURS French test split at the revision the lock pins.
_FLEURS_FR: Final = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    "70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/fr_fr"
)

#: Every dataset ``duplex-eval datasets`` knows about.
DATASETS: Final[dict[str, DatasetSpec]] = {
    "librispeech-test-clean": DatasetSpec(
        name="librispeech-test-clean",
        url="https://www.openslr.org/resources/12/test-clean.tar.gz",
        license="CC-BY-4.0",
        archive_name="test-clean.tar.gz",
    ),
    "fleurs-fr": DatasetSpec(
        name="fleurs-fr",
        url=f"{_FLEURS_FR}/audio/test.tar.gz",
        license="CC-BY-4.0",
        archive_name="test.tar.gz",
        language="fr",
        transcripts_url=f"{_FLEURS_FR}/test.tsv",
        transcripts_name="test.tsv",
    ),
}


@dataclass(frozen=True, slots=True)
class LockEntry:
    """The committed pin for one dataset."""

    url: str
    size: int | None
    sha256: str | None
    seed: int
    n: int
    utterance_ids: tuple[str, ...] = ()
    transcripts_url: str = ""
    transcripts_size: int | None = None
    transcripts_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class UtteranceMeta:
    """One sampled utterance as recorded in ``manifest.json``."""

    id: str
    text: str
    file: str
    speaker: str
    chapter: str


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """The sampled subset stored in the cache."""

    name: str
    seed: int
    count: int
    sample_rate: int
    license: str
    source: str
    utterances: tuple[UtteranceMeta, ...]


@dataclass(frozen=True, slots=True)
class PullResult:
    """Outcome of :func:`pull_dataset`."""

    name: str
    destination: Path
    seed: int
    count: int
    downloaded: bool
    kept_archive: bool
    utterance_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DatasetUtterance:
    """One decoded utterance: 16 kHz mono int16 samples plus its transcript."""

    id: str
    text: str
    pcm: NDArray[np.int16]
    sample_rate: int


#: A download seam: fetch ``url`` into ``target`` and return its sha256.
Fetch = Callable[..., str]


# --- paths and lock ---------------------------------------------------------


def datasets_root(root: Path | None = None) -> Path:
    """The cache root: ``DUPLEX_DATASETS_DIR`` or ``~/.cache/duplex/datasets``."""
    if root is not None:
        return Path(root)
    override = os.environ.get("DUPLEX_DATASETS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "duplex" / "datasets"


def dataset_dir(name: str, root: Path | None = None) -> Path:
    """The cache directory of one dataset (``<root>/<name>``)."""
    return datasets_root(root) / name


def _spec(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError:
        known = ", ".join(sorted(DATASETS))
        msg = f"unknown dataset {name!r} (known: {known})"
        raise DatasetError(msg) from None


def load_lock(path: Path | None = None) -> dict[str, LockEntry]:
    """Read ``config/datasets.lock.toml`` (an absent file is an empty lock)."""
    lock_path = Path(path) if path is not None else LOCK_PATH
    if not lock_path.is_file():
        return {}
    try:
        data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        msg = f"{lock_path}: cannot read the dataset lock: {error}"
        raise DatasetError(msg) from error
    entries: dict[str, LockEntry] = {}
    for name, raw in data.items():
        if name == "version" or not isinstance(raw, dict):
            continue
        entries[name] = LockEntry(
            url=str(raw.get("url", "")),
            size=None if raw.get("size") is None else int(raw["size"]),
            sha256=None if raw.get("sha256") is None else str(raw["sha256"]),
            seed=int(raw.get("seed", 1234)),
            n=int(raw.get("n", 200)),
            utterance_ids=tuple(str(item) for item in raw.get("utterance_ids", [])),
            transcripts_url=str(raw.get("transcripts_url", "")),
            transcripts_size=(
                None if raw.get("transcripts_size") is None else int(raw["transcripts_size"])
            ),
            transcripts_sha256=(
                None if raw.get("transcripts_sha256") is None else str(raw["transcripts_sha256"])
            ),
        )
    return entries


# --- download ---------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_archive(path: Path, *, expected_size: int | None, expected_sha256: str | None) -> str:
    """Verify an existing archive; return its sha256 (raise on a mismatch)."""
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        msg = f"{path}: expected {expected_size} bytes, found {size}"
        raise DatasetError(msg)
    digest = _sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        msg = f"{path}: sha256 {digest} does not match the lock's {expected_sha256}"
        raise DatasetError(msg)
    return digest


def download_archive(
    url: str,
    target: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    client: httpx.Client | None = None,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Download ``url`` to ``target``, resuming a partial file, and verify it.

    A completed file is verified and reused.  A ``<target>.part`` file is
    resumed with an HTTP ``Range`` request; a server that ignores the range
    restarts from zero.  The digest recorded in the lock is checked before the
    partial file is promoted, so a corrupt download is never used (and is
    removed).  Returns the archive's sha256.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")

    if target.is_file():
        try:
            return _check_archive(
                target, expected_size=expected_size, expected_sha256=expected_sha256
            )
        except DatasetError:
            target.unlink()

    offset = partial.stat().st_size if partial.is_file() else 0
    if expected_size is not None and offset > expected_size:
        partial.unlink()
        offset = 0

    if expected_size is not None and offset == expected_size:
        digest = _sha256(partial)
        if expected_sha256 is not None and digest != expected_sha256:
            partial.unlink()
            msg = f"{partial}: sha256 {digest} does not match the lock's {expected_sha256}"
            raise DatasetError(msg)
        os.replace(partial, target)
        return digest

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    owned = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120.0, connect=30.0))
    try:
        try:
            with http.stream("GET", url, headers=headers) as response:
                if response.status_code == 416 and offset and expected_size is None:
                    # A complete partial file the server refuses to range past:
                    # fall through to the digest check below.
                    pass
                else:
                    response.raise_for_status()
                    if offset and response.status_code == 206:
                        mode = "ab"
                    else:
                        # No resume support (200) or a fresh download: start over.
                        mode = "wb"
                        offset = 0
                    with partial.open(mode) as handle:
                        for chunk in response.iter_bytes(chunk_size):
                            handle.write(chunk)
        except httpx.HTTPError as error:
            msg = f"{url}: download failed: {error}"
            raise DatasetError(msg) from error
    finally:
        if owned:
            http.close()

    size = partial.stat().st_size
    if expected_size is not None and size != expected_size:
        if size > expected_size:
            partial.unlink()
        msg = f"{url}: downloaded {size} bytes, expected {expected_size}"
        raise DatasetError(msg)
    digest = _sha256(partial)
    if expected_sha256 is not None and digest != expected_sha256:
        partial.unlink()
        msg = f"{url}: sha256 {digest} does not match the lock's {expected_sha256}"
        raise DatasetError(msg)
    os.replace(partial, target)
    return digest


# --- extraction and sampling ------------------------------------------------


def _extract(archive: Path, staging: Path) -> None:
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(staging, filter="data")
    except (OSError, tarfile.TarError) as error:
        msg = f"{archive}: cannot extract: {error}"
        raise DatasetError(msg) from error


def _transcripts(staging: Path) -> dict[str, str]:
    """Map utterance id to transcript text from every ``*.trans.txt`` file."""
    found: dict[str, str] = {}
    for path in sorted(staging.rglob("*.trans.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            utterance_id, _, text = line.partition(" ")
            if not utterance_id or not text.strip():
                msg = f"{path}: malformed transcript line {line!r}"
                raise DatasetError(msg)
            if utterance_id in found:
                msg = f"{path}: duplicate transcript for {utterance_id}"
                raise DatasetError(msg)
            found[utterance_id] = text.strip()
    return found


def _fleurs_transcripts(table: Path) -> dict[str, str]:
    """Map utterance id (the WAV's name) to the raw transcription in a FLEURS table.

    The columns are sentence id, file name, raw transcription, normalized
    transcription, characters, sample count and gender.  Only the raw text is
    used, so this project's normalizer is the one that decides what matches.

    A raw text that contains quotes is quoted as in CSV, but the normalized
    column has bare quotes, so rows are split on tabs rather than parsed as CSV.
    """
    try:
        lines = table.read_text(encoding="utf-8").removesuffix("\n").split("\n")
    except (OSError, UnicodeDecodeError) as error:
        msg = f"{table}: cannot read the transcripts: {error}"
        raise DatasetError(msg) from error
    found: dict[str, str] = {}
    for number, line in enumerate(lines, start=1):
        row = line.split("\t")
        text = row[2].strip() if len(row) == 7 else ""
        if len(text) > 1 and text.startswith('"') and text.endswith('"'):
            text = text[1:-1].replace('""', '"').strip()
        if not text or not row[1].endswith(".wav"):
            msg = f"{table}: malformed transcript row {number}"
            raise DatasetError(msg)
        utterance_id = row[1].removesuffix(".wav")
        if utterance_id in found:
            msg = f"{table}: duplicate transcript for {utterance_id}"
            raise DatasetError(msg)
        found[utterance_id] = text
    return found


def _audio_files(staging: Path, suffix: str) -> dict[str, Path]:
    """Map utterance id to its audio path (both datasets name files ``<id><suffix>``)."""
    found: dict[str, Path] = {}
    for path in sorted(staging.rglob(f"*{suffix}")):
        if path.stem in found:
            msg = f"{path}: duplicate audio for {path.stem}"
            raise DatasetError(msg)
        found[path.stem] = path
    return found


def _speaker_chapter(path: Path) -> tuple[str, str]:
    """``.../LibriSpeech/test-clean/<speaker>/<chapter>/<id>.flac`` parts."""
    parts = path.parent.parts
    return (parts[-2], parts[-1]) if len(parts) >= 2 else ("", "")


def _write_flac(source: Path, target: Path) -> None:
    """Store a float WAV as 16-bit FLAC.

    The samples are read as floats and scaled here: asked for int16 directly,
    libsndfile does not scale float files, and every sample comes out near zero.
    """
    try:
        samples, rate = sf.read(str(source), dtype="float32", always_2d=False)
        pcm = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype(np.int16)
        sf.write(str(target), pcm, int(rate), format="FLAC", subtype="PCM_16")
    except (OSError, RuntimeError) as error:
        msg = f"{source}: cannot convert: {error}"
        raise DatasetError(msg) from error


def _fetch_pinned(
    fetch: Fetch, url: str, target: Path, *, size: int | None, sha256: str | None
) -> None:
    """Fetch one file and check its digest against the pin."""
    digest = fetch(url, target, expected_size=size, expected_sha256=sha256)
    if sha256 is not None and digest != sha256:
        msg = f"{target}: sha256 {digest} does not match the lock's {sha256}"
        raise DatasetError(msg)


def _read_manifest(path: Path) -> DatasetManifest:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        msg = f"{path}: cannot read the dataset manifest: {error}"
        raise DatasetError(msg) from error
    if not isinstance(payload, dict) or payload.get("format") != MANIFEST_FORMAT:
        msg = f"{path}: expected format {MANIFEST_FORMAT!r}"
        raise DatasetError(msg)
    try:
        utterances = tuple(
            UtteranceMeta(
                id=str(item["id"]),
                text=str(item["text"]),
                file=str(item["file"]),
                speaker=str(item.get("speaker", "")),
                chapter=str(item.get("chapter", "")),
            )
            for item in payload["utterances"]
        )
        manifest = DatasetManifest(
            name=str(payload["name"]),
            seed=int(payload["seed"]),
            count=int(payload["count"]),
            sample_rate=int(payload["sample_rate"]),
            license=str(payload.get("license", "")),
            source=str(payload.get("source", "")),
            utterances=utterances,
        )
    except (KeyError, TypeError, ValueError) as error:
        msg = f"{path}: not a valid dataset manifest: {error}"
        raise DatasetError(msg) from error
    if manifest.count != len(manifest.utterances):
        msg = f"{path}: count {manifest.count} does not match {len(manifest.utterances)} entries"
        raise DatasetError(msg)
    return manifest


def _write_manifest(path: Path, manifest: DatasetManifest) -> None:
    payload: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "name": manifest.name,
        "seed": manifest.seed,
        "count": manifest.count,
        "sample_rate": manifest.sample_rate,
        "license": manifest.license,
        "source": manifest.source,
        "utterances": [
            {
                "id": item.id,
                "text": item.text,
                "file": item.file,
                "speaker": item.speaker,
                "chapter": item.chapter,
            }
            for item in manifest.utterances
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _select_ids(
    all_ids: Iterable[str],
    *,
    entry: LockEntry | None,
    n: int,
    seed: int,
) -> tuple[str, ...]:
    """Pick the subset: the lock's canonical ids, else a fixed seed sample."""
    candidates = sorted(all_ids)
    if entry is not None and entry.utterance_ids:
        if entry.n != n or entry.seed != seed:
            msg = (
                f"the lock pins {entry.n} utterances at seed {entry.seed}; "
                f"requested {n} at seed {seed}. Update config/datasets.lock.toml "
                "(maintainer action) instead of rescaling the committed subset."
            )
            raise DatasetError(msg)
        return tuple(entry.utterance_ids)
    if n < 1:
        msg = f"n must be positive (got {n})"
        raise DatasetError(msg)
    if n > len(candidates):
        msg = f"only {len(candidates)} utterances are available (requested {n})"
        raise DatasetError(msg)
    return tuple(sorted(random.Random(seed).sample(candidates, n)))


def pull_dataset(
    name: str = "librispeech-test-clean",
    *,
    n: int | None = None,
    seed: int | None = None,
    root: Path | None = None,
    lock_path: Path | None = None,
    keep_archive: bool = False,
    force: bool = False,
    fetch: Fetch | None = None,
) -> PullResult:
    """Download, verify, sample and cache one dataset.

    Already-present caches are returned unchanged unless ``force`` is set.  The
    downloads are deleted after a successful extraction unless ``keep_archive``
    is set (a failed pull leaves the resumable ``.part`` file in place).
    """
    spec = _spec(name)
    lock_entries = load_lock(lock_path)
    entry = lock_entries.get(name)
    resolved_n = n if n is not None else (entry.n if entry else 200)
    resolved_seed = seed if seed is not None else (entry.seed if entry else 1234)

    destination = dataset_dir(name, root)
    manifest_path = destination / "manifest.json"
    if manifest_path.is_file() and not force:
        manifest = _read_manifest(manifest_path)
        return PullResult(
            name=name,
            destination=destination,
            seed=manifest.seed,
            count=manifest.count,
            downloaded=False,
            kept_archive=False,
            utterance_ids=tuple(item.id for item in manifest.utterances),
        )

    url = entry.url if entry is not None and entry.url else spec.url
    download_dir = destination / ".download"
    archive = download_dir / spec.archive_name
    table = download_dir / spec.transcripts_name if spec.transcripts_name else None
    fetcher = fetch or download_archive
    if table is not None:
        _fetch_pinned(
            fetcher,
            entry.transcripts_url if entry and entry.transcripts_url else spec.transcripts_url,
            table,
            size=entry.transcripts_size if entry else None,
            sha256=entry.transcripts_sha256 if entry else None,
        )
    _fetch_pinned(
        fetcher,
        url,
        archive,
        size=entry.size if entry else None,
        sha256=entry.sha256 if entry else None,
    )

    staging = destination / ".extract"
    _extract(archive, staging)
    transcripts = _transcripts(staging) if table is None else _fleurs_transcripts(table)
    audio = _audio_files(staging, ".flac" if table is None else ".wav")
    ids = _select_ids(audio, entry=entry, n=resolved_n, seed=resolved_seed)
    missing_audio = [utterance_id for utterance_id in ids if utterance_id not in audio]
    missing_text = [utterance_id for utterance_id in ids if utterance_id not in transcripts]
    if missing_audio or missing_text:
        missing = ", ".join((missing_audio + missing_text)[:5])
        msg = f"{archive}: the sampled subset is missing {missing}"
        raise DatasetError(msg)

    utterances_dir = destination / "utterances"
    if utterances_dir.exists():
        shutil.rmtree(utterances_dir)
    utterances_dir.mkdir(parents=True)
    sampled: list[UtteranceMeta] = []
    for utterance_id in ids:
        source = audio[utterance_id]
        relative = f"utterances/{utterance_id}.flac"
        if table is None:
            shutil.copyfile(source, destination / relative)
            speaker, chapter = _speaker_chapter(source)
        else:
            _write_flac(source, destination / relative)
            speaker, chapter = "", ""  # FLEURS names neither
        sampled.append(
            UtteranceMeta(
                id=utterance_id,
                text=transcripts[utterance_id],
                file=relative,
                speaker=speaker,
                chapter=chapter,
            )
        )
    manifest = DatasetManifest(
        name=name,
        seed=resolved_seed,
        count=len(sampled),
        sample_rate=spec.sample_rate,
        license=spec.license,
        source=url,
        utterances=tuple(sampled),
    )
    _write_manifest(manifest_path, manifest)

    shutil.rmtree(staging, ignore_errors=True)
    if not keep_archive:
        archive.unlink(missing_ok=True)
        if table is not None:
            table.unlink(missing_ok=True)
        if download_dir.is_dir() and not any(download_dir.iterdir()):
            download_dir.rmdir()

    return PullResult(
        name=name,
        destination=destination,
        seed=resolved_seed,
        count=len(sampled),
        downloaded=True,
        kept_archive=keep_archive,
        utterance_ids=ids,
    )


# --- loading ----------------------------------------------------------------


def load_manifest(
    name: str = "librispeech-test-clean", *, root: Path | None = None
) -> DatasetManifest:
    """Read the cached subset's manifest; raise ``DatasetError`` when absent."""
    manifest_path = dataset_dir(name, root) / "manifest.json"
    if not manifest_path.is_file():
        msg = f"{name} is not in the dataset cache; run `duplex-eval datasets pull {name}` first"
        raise DatasetError(msg)
    return _read_manifest(manifest_path)


def load_utterances(
    name: str = "librispeech-test-clean",
    *,
    n: int | None = None,
    seed: int | None = None,
    root: Path | None = None,
) -> list[DatasetUtterance]:
    """Decode cached utterances to 16 kHz mono int16.

    The pulled subset is already the seeded sample.  A smaller ``n`` selects
    that many entries deterministically from it with ``seed`` (default: the
    manifest's seed), so ``asr-bench --n 5`` runs a stable five utterances.
    """
    manifest = load_manifest(name, root=root)
    entries = list(manifest.utterances)
    if n is not None:
        if n < 1:
            msg = f"n must be positive (got {n})"
            raise DatasetError(msg)
        if n > len(entries):
            msg = f"the cache holds {len(entries)} utterances (requested {n})"
            raise DatasetError(msg)
        if n < len(entries):
            selected = random.Random(manifest.seed if seed is None else seed).sample(entries, n)
            entries = sorted(selected, key=lambda item: item.id)

    base = dataset_dir(name, root)
    decoded: list[DatasetUtterance] = []
    for item in entries:
        path = base / item.file
        if not path.is_file():
            msg = f"{path}: the cached utterance file is missing; pull {name} again"
            raise DatasetError(msg)
        try:
            samples, rate = sf.read(str(path), dtype="int16", always_2d=False)
        except (OSError, RuntimeError) as error:
            msg = f"{path}: cannot decode: {error}"
            raise DatasetError(msg) from error
        pcm = np.asarray(samples, dtype=np.int16)
        if pcm.ndim != 1:
            pcm = pcm[:, 0]
        if int(rate) != manifest.sample_rate:
            pcm = resample(pcm, int(rate), manifest.sample_rate)
        decoded.append(
            DatasetUtterance(
                id=item.id,
                text=item.text,
                pcm=pcm,
                sample_rate=manifest.sample_rate,
            )
        )
    return decoded
