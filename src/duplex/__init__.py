"""Duplex voice agent.

Streaming speech recognition, a local LLM with tool calling, streaming speech
synthesis and barge-in, wired together over LiveKit.
"""

import os

# ONNX Runtime (voice and turn detection) sends usage data to Microsoft unless
# this is set before it loads. Its own disable_telemetry_events() isn't enough.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

__version__ = "0.1.0"
