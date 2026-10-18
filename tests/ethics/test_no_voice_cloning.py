"""FR-1.27: preset voices only — no TTS code path accepts reference audio.

The check inspects the public ``synthesize`` signature of every
:class:`~duplex.core.protocols.TTSEngine` implementation (and the protocol
itself) for any parameter that could carry a voice sample: the only allowed
parameters are ``text``, ``voice`` and ``cancel``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import pytest

from duplex.core.protocols import TTSEngine
from duplex.testing.fakes import FakeTTS
from duplex.tts.kokoro_mlx import KokoroTTS

ALLOWED_PARAMETERS = frozenset({"self", "text", "voice", "cancel"})

IMPLEMENTATIONS: list[type[TTSEngine]] = [FakeTTS, KokoroTTS]


def parameter_names(callable_: Callable[..., Any]) -> set[str]:
    return set(inspect.signature(callable_).parameters)


@pytest.mark.parametrize(
    "implementation", IMPLEMENTATIONS, ids=[cls.__name__ for cls in IMPLEMENTATIONS]
)
def test_synthesize_accepts_only_text_voice_and_cancel(
    implementation: type[TTSEngine],
) -> None:
    names = parameter_names(implementation.synthesize)
    assert names == ALLOWED_PARAMETERS, (
        f"{implementation.__name__}.synthesize accepts {sorted(names - ALLOWED_PARAMETERS)}: "
        "no TTS entry point may take reference audio (FR-1.27)"
    )


def test_the_protocol_itself_has_no_audio_input() -> None:
    assert parameter_names(TTSEngine.synthesize) == ALLOWED_PARAMETERS


def test_no_implementation_exposes_a_cloning_api() -> None:
    banned = ("clone", "reference_audio", "ref_audio", "speaker_wav", "enroll")
    for implementation in IMPLEMENTATIONS:
        members = dir(implementation)
        offenders = [name for name in members for token in banned if token in name.lower()]
        assert not offenders, f"{implementation.__name__} exposes {offenders}"
