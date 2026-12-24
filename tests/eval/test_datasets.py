"""Dataset download, verification, sampling and loading (no network)."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import tarfile
import tomllib
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.datasets import (
    DATASETS,
    LOCK_PATH,
    MANIFEST_FORMAT,
    DatasetError,
    PullResult,
    dataset_dir,
    download_archive,
    load_lock,
    load_manifest,
    load_utterances,
    pull_dataset,
)

IDS = ["19-198-0000", "19-198-0001", "19-198-0002", "26-495-0000", "26-495-0001", "26-495-0002"]


def _tone(path: Path, *, rate: int = 16000, seconds: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.arange(int(rate * seconds))
    pcm = (np.sin(2 * np.pi * 440.0 * samples / rate) * 8000).astype(np.int16)
    sf.write(str(path), pcm, rate, subtype="PCM_16")


def _tarball(tmp_path: Path, *, rate: int = 16000) -> tuple[Path, dict[str, str]]:
    """A tiny archive shaped like ``LibriSpeech/test-clean/<spk>/<chapter>/<id>.flac``."""
    staging = tmp_path / "staging"
    texts = {utterance_id: f"TEXT FOR {utterance_id}" for utterance_id in IDS}
    for utterance_id in IDS:
        speaker, chapter, _ = utterance_id.split("-")
        folder = staging / "LibriSpeech" / "test-clean" / speaker / chapter
        _tone(folder / f"{utterance_id}.flac", rate=rate)
    for chapter_path in sorted(staging.glob("LibriSpeech/test-clean/*/*")):
        speaker, chapter = chapter_path.parts[-2:]
        lines = [
            f"{utterance_id} {texts[utterance_id]}"
            for utterance_id in IDS
            if utterance_id.startswith(f"{speaker}-{chapter}-")
        ]
        (chapter_path / f"{speaker}-{chapter}.trans.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    archive = tmp_path / "test-clean.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging / "LibriSpeech", arcname="LibriSpeech")
    return archive, texts


def _lock(tmp_path: Path, archive: Path, *, ids: list[str], seed: int = 7, n: int = 3) -> Path:
    payload = archive.read_bytes()
    path = tmp_path / "datasets.lock.toml"
    quoted = ",\n  ".join(f'"{utterance_id}"' for utterance_id in ids)
    path.write_text(
        "version = 1\n\n"
        "[librispeech-test-clean]\n"
        'url = "https://example.test/test-clean.tar.gz"\n'
        'license = "CC-BY-4.0"\n'
        f"size = {len(payload)}\n"
        f'sha256 = "{hashlib.sha256(payload).hexdigest()}"\n'
        f"seed = {seed}\n"
        f"n = {n}\n"
        f"utterance_ids = [\n  {quoted},\n]\n",
        encoding="utf-8",
    )
    return path


def _fetcher(archive: Path) -> Callable[..., str]:
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    def fetch(
        url: str,
        target: Path,
        *,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
    ) -> str:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, target)
        if expected_size is not None:
            assert target.stat().st_size == expected_size
        if expected_sha256 is not None:
            assert digest == expected_sha256
        return digest

    return fetch


def test_pull_extracts_the_locked_subset_and_deletes_the_archive(tmp_path: Path) -> None:
    archive, texts = _tarball(tmp_path)
    chosen = ["19-198-0000", "26-495-0001", "19-198-0002"]
    lock = _lock(tmp_path, archive, ids=chosen)

    result = pull_dataset(
        root=tmp_path / "cache",
        lock_path=lock,
        fetch=_fetcher(archive),
    )

    destination = dataset_dir("librispeech-test-clean", tmp_path / "cache")
    assert result.downloaded is True
    assert result.count == 3
    assert result.kept_archive is False
    assert list(result.utterance_ids) == chosen
    assert not (destination / ".download" / "test-clean.tar.gz").exists()
    assert not (destination / ".extract").exists()
    assert sorted(path.name for path in (destination / "utterances").glob("*.flac")) == sorted(
        f"{utterance_id}.flac" for utterance_id in chosen
    )

    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == MANIFEST_FORMAT
    assert manifest["count"] == 3
    assert manifest["seed"] == 7
    assert [item["id"] for item in manifest["utterances"]] == chosen
    assert [item["text"] for item in manifest["utterances"]] == [texts[item] for item in chosen]


def test_pull_keeps_the_archive_when_asked(tmp_path: Path) -> None:
    archive, _texts = _tarball(tmp_path)
    lock = _lock(tmp_path, archive, ids=IDS[:2], n=2)

    pull_dataset(
        root=tmp_path / "cache",
        lock_path=lock,
        fetch=_fetcher(archive),
        keep_archive=True,
    )

    destination = dataset_dir("librispeech-test-clean", tmp_path / "cache")
    assert (destination / ".download" / "test-clean.tar.gz").is_file()


def test_a_second_pull_is_a_no_op(tmp_path: Path) -> None:
    archive, _texts = _tarball(tmp_path)
    lock = _lock(tmp_path, archive, ids=IDS[:3])

    first = pull_dataset(root=tmp_path / "cache", lock_path=lock, fetch=_fetcher(archive))
    second = pull_dataset(
        root=tmp_path / "cache",
        lock_path=lock,
        fetch=lambda *args, **kwargs: pytest.fail("the second pull must not download"),
    )

    assert first.count == second.count == 3
    assert second.downloaded is False


def test_pull_without_lock_ids_samples_a_fixed_seed(tmp_path: Path) -> None:
    archive, _texts = _tarball(tmp_path)
    lock = tmp_path / "empty.lock.toml"
    lock.write_text("version = 1\n", encoding="utf-8")

    result = pull_dataset(
        root=tmp_path / "cache",
        lock_path=lock,
        n=2,
        seed=42,
        fetch=_fetcher(archive),
    )

    expected = tuple(sorted(random.Random(42).sample(sorted(IDS), 2)))
    assert result.utterance_ids == expected


def test_a_bad_checksum_leaves_no_manifest(tmp_path: Path) -> None:
    archive, _texts = _tarball(tmp_path)
    lock = _lock(tmp_path, archive, ids=IDS[:2], n=2)
    bad = lock.read_text(encoding="utf-8").replace(
        hashlib.sha256(archive.read_bytes()).hexdigest(), "0" * 64
    )
    lock.write_text(bad, encoding="utf-8")

    def fetch(url: str, target: Path, **kwargs: object) -> str:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, target)
        return hashlib.sha256(archive.read_bytes()).hexdigest()

    with pytest.raises(DatasetError, match="does not match the lock"):
        pull_dataset(root=tmp_path / "cache", lock_path=lock, fetch=fetch)
    assert not (
        dataset_dir("librispeech-test-clean", tmp_path / "cache") / "manifest.json"
    ).exists()


def test_load_utterances_decodes_mono_16k_int16(tmp_path: Path) -> None:
    archive, texts = _tarball(tmp_path)
    lock = _lock(tmp_path, archive, ids=IDS[:3])
    pull_dataset(root=tmp_path / "cache", lock_path=lock, fetch=_fetcher(archive))

    utterances = load_utterances(root=tmp_path / "cache")

    assert [item.id for item in utterances] == IDS[:3]
    assert [item.text for item in utterances] == [texts[utterance_id] for utterance_id in IDS[:3]]
    first = utterances[0]
    assert first.pcm.dtype == np.int16
    assert first.pcm.ndim == 1
    assert first.sample_rate == 16000
    assert len(first.pcm) == pytest.approx(0.25 * 16000, abs=8)


def test_load_resamples_an_8k_file_to_16k(tmp_path: Path) -> None:
    archive, _texts = _tarball(tmp_path, rate=8000)
    lock = _lock(tmp_path, archive, ids=IDS[:1], n=1)
    pull_dataset(root=tmp_path / "cache", lock_path=lock, fetch=_fetcher(archive))

    utterance = load_utterances(root=tmp_path / "cache")[0]

    assert utterance.sample_rate == 16000
    assert len(utterance.pcm) == pytest.approx(0.25 * 16000, abs=8)


def test_loading_without_a_pull_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="datasets pull librispeech-test-clean"):
        load_utterances(root=tmp_path / "empty")


def test_a_smaller_n_is_selected_deterministically(tmp_path: Path) -> None:
    archive, _texts = _tarball(tmp_path)
    lock = _lock(tmp_path, archive, ids=IDS, n=6)
    pull_dataset(root=tmp_path / "cache", lock_path=lock, fetch=_fetcher(archive))

    first = [item.id for item in load_utterances(root=tmp_path / "cache", n=2, seed=11)]
    second = [item.id for item in load_utterances(root=tmp_path / "cache", n=2, seed=11)]

    assert first == second
    assert len(first) == 2
    assert set(first) <= set(IDS)


def test_lock_is_read_with_the_committed_shape(tmp_path: Path) -> None:
    archive, _texts = _tarball(tmp_path)
    lock = _lock(tmp_path, archive, ids=IDS[:2], n=2)

    entry = load_lock(lock)["librispeech-test-clean"]

    assert entry.n == 2
    assert entry.seed == 7
    assert entry.utterance_ids == tuple(IDS[:2])
    assert entry.size == archive.stat().st_size


def test_manifest_round_trips_through_load_manifest(tmp_path: Path) -> None:
    archive, _texts = _tarball(tmp_path)
    lock = _lock(tmp_path, archive, ids=IDS[:3])
    pull_dataset(root=tmp_path / "cache", lock_path=lock, fetch=_fetcher(archive))

    manifest = load_manifest(root=tmp_path / "cache")

    assert manifest.count == 3
    assert manifest.sample_rate == 16000
    assert manifest.license == "CC-BY-4.0"
    assert manifest.utterances[1].speaker == IDS[1].split("-")[0]


def _stream_client(payload: bytes, *, status: int, seen: list[httpx.Request]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        headers = {}
        if status == 206:
            start = int(request.headers["range"].removeprefix("bytes=").removesuffix("-"))
            headers["content-range"] = f"bytes {start}-{len(payload) - 1}/{len(payload)}"
            return httpx.Response(206, content=payload[start:], headers=headers)
        return httpx.Response(200, content=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_resumes_a_partial_file_with_a_range_request(tmp_path: Path) -> None:
    payload = b"0123456789" * 100
    target = tmp_path / "data.tar.gz"
    target.with_name(target.name + ".part").write_bytes(payload[:345])
    seen: list[httpx.Request] = []

    with _stream_client(payload, status=206, seen=seen) as client:
        digest = download_archive(
            "https://example.test/data.tar.gz",
            target,
            expected_size=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            client=client,
        )

    assert digest == hashlib.sha256(payload).hexdigest()
    assert seen[0].headers["range"] == "bytes=345-"
    assert target.read_bytes() == payload
    assert not target.with_name(target.name + ".part").exists()


def test_download_restarts_when_the_server_ignores_the_range(tmp_path: Path) -> None:
    payload = b"abcdefghij" * 50
    target = tmp_path / "data.tar.gz"
    target.with_name(target.name + ".part").write_bytes(payload[:100])
    seen: list[httpx.Request] = []

    with _stream_client(payload, status=200, seen=seen) as client:
        download_archive(
            "https://example.test/data.tar.gz",
            target,
            expected_size=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            client=client,
        )

    assert seen[0].headers["range"] == "bytes=100-"
    assert target.read_bytes() == payload


def test_a_corrupt_download_is_removed(tmp_path: Path) -> None:
    payload = b"abcdefghij" * 50
    target = tmp_path / "data.tar.gz"

    with _stream_client(payload, status=200, seen=[]) as client, pytest.raises(DatasetError):
        download_archive(
            "https://example.test/data.tar.gz",
            target,
            expected_size=len(payload),
            expected_sha256="0" * 64,
            client=client,
        )

    assert not target.exists()
    assert not target.with_name(target.name + ".part").exists()


def test_a_network_error_is_a_dataset_error_and_keeps_the_partial(tmp_path: Path) -> None:
    payload = b"abcdefghij" * 50
    target = tmp_path / "data.tar.gz"
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(payload[:100])

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection reset", request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(DatasetError, match="download failed"),
    ):
        download_archive(
            "https://example.test/data.tar.gz",
            target,
            expected_size=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            client=client,
        )

    assert partial.read_bytes() == payload[:100]


def test_datasets_pull_cli_prints_a_machine_readable_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "cache" / "librispeech-test-clean"
    expected = PullResult(
        name="librispeech-test-clean",
        destination=destination,
        seed=9,
        count=3,
        downloaded=True,
        kept_archive=False,
        utterance_ids=("a", "b", "c"),
    )
    monkeypatch.setattr("duplex_eval.datasets.pull_dataset", lambda *a, **k: expected)

    result = CliRunner().invoke(
        duplex_eval_app,
        ["datasets", "pull", "librispeech-test-clean", "--n", "3", "--seed", "9"],
    )

    assert result.exit_code == 0, result.output
    assert "DATASETS: librispeech-test-clean downloaded: 3 utterances (seed 9)" in result.stdout
    assert str(destination) in result.stdout


def test_datasets_pull_cli_reports_errors_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise DatasetError("no network")

    monkeypatch.setattr("duplex_eval.datasets.pull_dataset", fail)

    result = CliRunner().invoke(duplex_eval_app, ["datasets", "pull"])

    assert result.exit_code == 1
    assert "datasets: no network" in result.output
    assert "Traceback" not in result.output


# --- FLEURS French: a table of transcripts beside an archive of float WAVs ----

FR_IDS = ["1001", "1002", "1003"]


def _fleurs_files(tmp_path: Path, *, rows: list[str] | None = None) -> tuple[Path, Path]:
    """A tiny table and archive shaped like ``data/fr_fr/test.tsv`` and ``test.tar.gz``."""
    staging = tmp_path / "staging"
    (staging / "test").mkdir(parents=True)
    wave = 0.25 * np.sin(2 * np.pi * 440.0 * np.arange(4000) / 16000)
    for utterance_id in FR_IDS:
        sf.write(str(staging / "test" / f"{utterance_id}.wav"), wave, 16000, subtype="FLOAT")
    if rows is None:
        rows = [
            "1\t1001.wav\tL'été à Paris.\tl'été à paris\tl\t4000\tFEMALE",
            # As published: the raw text is quoted as in CSV, the next column is not.
            '2\t1002.wav\t"Il dit ""oui""."\t"il dit "oui".\ti\t4000\tMALE',
            "3\t1003.wav\tÀ 9 h.\tà 9 h\tà\t4000\tMALE",
        ]
    table = tmp_path / "test.tsv"
    table.write_text("\n".join(rows) + "\n", encoding="utf-8")
    archive = tmp_path / "test.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging / "test", arcname="test")
    return table, archive


def _fleurs_lock(tmp_path: Path, table: Path, archive: Path, *, table_sha: str = "") -> Path:
    path = tmp_path / "fleurs.lock.toml"
    path.write_text(
        "version = 1\n\n[fleurs-fr]\n"
        'url = "https://example.test/test.tar.gz"\n'
        f"size = {archive.stat().st_size}\n"
        f'sha256 = "{hashlib.sha256(archive.read_bytes()).hexdigest()}"\n'
        'transcripts_url = "https://example.test/test.tsv"\n'
        f"transcripts_size = {table.stat().st_size}\n"
        f'transcripts_sha256 = "{table_sha or hashlib.sha256(table.read_bytes()).hexdigest()}"\n'
        "seed = 1234\nn = 3\n"
        'utterance_ids = ["1001", "1002", "1003"]\n',
        encoding="utf-8",
    )
    return path


def _copying_fetcher(*sources: Path) -> Callable[..., str]:
    """Serve each download from the local file of the same name."""
    by_name = {source.name: source for source in sources}

    def fetch(url: str, target: Path, **pins: object) -> str:
        source = by_name[url.rsplit("/", 1)[-1]]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return hashlib.sha256(source.read_bytes()).hexdigest()

    return fetch


def test_pull_fleurs_reads_the_table_and_keeps_the_audio_level(tmp_path: Path) -> None:
    table, archive = _fleurs_files(tmp_path)

    result = pull_dataset(
        "fleurs-fr",
        root=tmp_path / "cache",
        lock_path=_fleurs_lock(tmp_path, table, archive),
        fetch=_copying_fetcher(table, archive),
    )
    utterances = load_utterances("fleurs-fr", root=tmp_path / "cache")

    assert result.count == 3
    assert [item.text for item in utterances] == ["L'été à Paris.", 'Il dit "oui".', "À 9 h."]
    # A float WAV read straight to int16 is silent; a quarter of full scale is 8192.
    assert int(np.abs(utterances[0].pcm).max()) == pytest.approx(8192, abs=8)
    destination = dataset_dir("fleurs-fr", tmp_path / "cache")
    assert sf.info(str(destination / "utterances" / "1001.flac")).subtype == "PCM_16"
    assert not (destination / ".download").exists()
    assert not (destination / ".extract").exists()


def test_a_changed_fleurs_table_is_refused(tmp_path: Path) -> None:
    table, archive = _fleurs_files(tmp_path)

    with pytest.raises(DatasetError, match="does not match the lock"):
        pull_dataset(
            "fleurs-fr",
            root=tmp_path / "cache",
            lock_path=_fleurs_lock(tmp_path, table, archive, table_sha="0" * 64),
            fetch=_copying_fetcher(table, archive),
        )

    assert not (dataset_dir("fleurs-fr", tmp_path / "cache") / "manifest.json").exists()


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (["1\t1001.wav\ttoo few columns"], "malformed transcript row 1"),
        (["1\t1001.wav\t \tx\tx\t4000\tMALE"], "malformed transcript row 1"),
        (["1\t1001.wav\tOui.\toui\to\t4000\tMALE"] * 2, "duplicate transcript"),
    ],
)
def test_a_malformed_fleurs_table_is_refused(tmp_path: Path, rows: list[str], message: str) -> None:
    table, archive = _fleurs_files(tmp_path, rows=rows)

    with pytest.raises(DatasetError, match=message):
        pull_dataset(
            "fleurs-fr",
            root=tmp_path / "cache",
            lock_path=_fleurs_lock(tmp_path, table, archive),
            fetch=_copying_fetcher(table, archive),
        )


def test_the_committed_lock_pins_the_french_set() -> None:
    raw = tomllib.loads(LOCK_PATH.read_text(encoding="utf-8"))["fleurs-fr"]
    spec = DATASETS["fleurs-fr"]

    assert (raw["url"], raw["transcripts_url"]) == (spec.url, spec.transcripts_url)
    assert f"/resolve/{raw['revision']}/" in raw["url"]
    assert f"/resolve/{raw['revision']}/" in raw["transcripts_url"]
    assert len(raw["sha256"]) == len(raw["transcripts_sha256"]) == 64
    assert raw["license"] == spec.license == "CC-BY-4.0"
    assert raw["n"] == len(set(raw["utterance_ids"])) == 200
    assert raw["utterance_ids"] == sorted(raw["utterance_ids"])
