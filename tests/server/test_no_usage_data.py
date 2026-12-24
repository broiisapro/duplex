"""ONNX Runtime sends usage data to Microsoft unless it is told not to."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", ["duplex.audio.vad", "duplex.turn.smart_turn", "duplex_eval"])
def test_usage_data_is_off_before_onnx_runtime_loads(module: str) -> None:
    script = (
        "import os, sys\n"
        "class Watch:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'onnxruntime':\n"
        "            assert os.environ.get('ORT_DISABLE_TELEMETRY') == '1', 'loaded too early'\n"
        "sys.meta_path.insert(0, Watch())\n"
        f"import {module}\n"
        "import duplex.audio.vad\n"
        "assert 'onnxruntime' in sys.modules\n"
    )
    env = {name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 0, result.stderr
