"""One measured run of the French speech benchmark; this branch is not for merging."""

import subprocess

import pytest

COMMANDS = (
    ["duplex", "models", "pull", "--profile", "local"],
    ["duplex-eval", "datasets", "pull", "fleurs-fr"],
    ["duplex-eval", "asr-bench", "--dataset", "fleurs-fr", "--n", "200", "--max-wer", "0.15"],
)


@pytest.mark.mlx
def test_the_french_benchmark() -> None:
    subprocess.run(["sw_vers"], check=True)
    for command in COMMANDS:
        print("$ uv run", *command, flush=True)
        subprocess.run(["uv", "run", *command], check=True)
