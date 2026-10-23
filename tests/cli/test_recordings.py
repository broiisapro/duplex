"""``duplex recordings purge``: bounded cleanup, dry run and refusal rules."""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from typer.testing import CliRunner

from duplex.cli import app

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def plain(text: str) -> str:
    """Help output without ANSI colour: Rich forces colour when CI=true is set."""
    return _ANSI_RE.sub("", text)


NOW = datetime.now(UTC)


def _age(path: Path, *, days: float) -> None:
    stamp = (NOW - timedelta(days=days)).timestamp()
    os.utime(path, (stamp, stamp))


def _make(tmp_path: Path, name: str, *, days_old: float) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    (folder / "mix.wav").write_bytes(b"RIFF")
    _age(folder, days=days_old)
    return folder


def test_purge_removes_old_folders_and_prints_them(tmp_path: Path) -> None:
    old = _make(tmp_path, "old-session", days_old=10)
    new = _make(tmp_path, "new-session", days_old=1)
    result = runner.invoke(
        app, ["recordings", "purge", "--older-than", "7d", "--root", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "removed" in result.output
    assert str(old) in result.output
    assert not old.exists()
    assert new.exists()
    assert "removed 1 folder(s)" in result.output


def test_purge_dry_run_deletes_nothing(tmp_path: Path) -> None:
    old = _make(tmp_path, "old-session", days_old=10)
    result = runner.invoke(
        app,
        ["recordings", "purge", "--older-than", "7d", "--dry-run", "--root", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    assert "would remove" in result.output
    assert "(dry run)" in result.output
    assert old.exists()


def test_purge_reports_when_nothing_is_old_enough(tmp_path: Path) -> None:
    _make(tmp_path, "new-session", days_old=1)
    result = runner.invoke(app, ["recordings", "purge", "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "nothing older than 7d" in result.output


def test_purge_honours_hour_and_minute_units(tmp_path: Path) -> None:
    _make(tmp_path, "two-hours", days_old=2 / 24)
    result = runner.invoke(
        app, ["recordings", "purge", "--older-than", "90m", "--root", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "removed 1 folder(s)" in result.output


def test_purge_rejects_an_unknown_unit(tmp_path: Path) -> None:
    result = runner.invoke(app, ["recordings", "purge", "--older-than", "7w"])
    assert result.exit_code == 2
    assert "older-than" in result.output


def test_purge_refuses_a_symlinked_root(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "recordings"
    link.symlink_to(real, target_is_directory=True)
    result = runner.invoke(app, ["recordings", "purge", "--root", str(link)])
    assert result.exit_code == 1
    assert "symlink" in result.output


def test_purge_missing_root_is_a_no_op(tmp_path: Path) -> None:
    result = runner.invoke(app, ["recordings", "purge", "--root", str(tmp_path / "absent")])
    assert result.exit_code == 0, result.output
    assert "nothing older" in result.output


def test_purge_help_documents_the_options() -> None:
    result = runner.invoke(app, ["recordings", "purge", "--help"])
    assert result.exit_code == 0
    help_text = plain(result.output)
    assert "--older-than" in help_text
    assert "--dry-run" in help_text
    assert "--root" in help_text
