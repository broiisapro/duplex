"""The look-ahead transducer decoder must find the same tokens as the library."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from duplex.asr._tdt import GreedyWalk, greedy_text, latin_tokens
from duplex.asr.parakeet import ParakeetASR
from duplex.core.types import Priority

BLANK = 5
DURATIONS = [0, 1, 2, 3, 4]
FIXTURES = Path(__file__).parents[2] / "fixtures" / "audio"

Scores = dict[tuple[int, int], tuple[int, int]]


def one_step_at_a_time(best: Scores, length: int, max_symbols: int) -> list[int]:
    """The library's rules: score one frame, then move by the best duration."""
    found: list[int] = []
    step = stuck = 0
    while step < length:
        token, decision = best[len(found), step]
        if token != BLANK:
            found.append(token)
        step += DURATIONS[decision]
        stuck += 1
        if DURATIONS[decision] != 0:
            stuck = 0
        elif max_symbols <= stuck:
            step += 1
            stuck = 0
    return found


def with_lookahead(best: Scores, length: int, max_symbols: int, lookahead: int) -> list[int]:
    walk = GreedyWalk(length, BLANK, DURATIONS, max_symbols)
    found: list[int] = []
    while not walk.done:
        frames = range(walk.step, min(walk.step + lookahead, length))
        scored = [best[len(found), frame] for frame in frames]
        token = walk.advance([t for t, _ in scored], [d for _, d in scored])
        if token is not None:
            found.append(token)
    return found


@pytest.mark.parametrize("lookahead", [1, 2, 8, 100])
def test_lookahead_finds_the_same_tokens(lookahead: int) -> None:
    rng = random.Random(20261224)
    for _ in range(300):
        length = rng.randint(0, 30)
        max_symbols = rng.randint(1, 4)
        # Mostly blanks, as in speech, and often a duration of zero.
        best = {
            (found, frame): (
                rng.choice([BLANK, BLANK, BLANK, 0, 1, 2]),
                rng.choice([0, 0, 1, 1, 2, 3, 4]),
            )
            for found in range(length * max_symbols + 1)
            for frame in range(length)
        }
        expected = one_step_at_a_time(best, length, max_symbols)
        assert with_lookahead(best, length, max_symbols, lookahead) == expected


def test_a_frame_that_never_advances_is_left_after_max_symbols() -> None:
    walk = GreedyWalk(2, BLANK, DURATIONS, 3)
    assert walk.advance([BLANK, BLANK], [0, 0]) is None
    assert walk.done


def test_only_letters_of_other_alphabets_are_left_out() -> None:
    kept = ["▁the", "é", "œ", "ß", "▁", "'", "?", "7", "€", "<|3|>"]
    left_out = [
        "\N{CYRILLIC CAPITAL LETTER ZHE}",
        "\N{GREEK SMALL LETTER LAMDA}",
        "a\N{CYRILLIC SMALL LETTER DE}",
    ]
    assert latin_tokens(kept + left_out) == [True] * len(kept) + [False] * len(left_out) + [True]


class OneFrameModel:
    """Hears one frame, in which the Cyrillic token scores best (needs MLX, no weights)."""

    vocabulary = ("\N{CYRILLIC CAPITAL LETTER YA}", "yeah")
    durations = (0, 1)
    max_symbols = 10

    def __init__(self) -> None:
        import mlx.core as mx
        from parakeet_mlx.audio import PreprocessArgs

        self.preprocessor_config = PreprocessArgs(
            sample_rate=16000,
            normalize="per_feature",
            window_size=0.025,
            window_stride=0.01,
            window="hann",
            features=80,
            n_fft=512,
            dither=0.0,
        )
        # Scores of the two tokens and the blank, then of the two durations.
        scores = mx.array([[[3.0, 2.0, 1.0, 0.0, 1.0]]])
        nothing = mx.zeros((1, 1, 1))
        self.encoder = lambda mel: (scores, mx.array([1]))
        self.decoder = lambda token, state: (nothing, (nothing, nothing))
        self.joint = SimpleNamespace(enc=lambda x: x, pred=lambda x: x, joint_net=[])


@pytest.mark.mlx
def test_the_engine_never_picks_a_cyrillic_token() -> None:
    model, second_of_audio = OneFrameModel(), np.zeros(16000, dtype=np.int16)
    assert ParakeetASR()._transcribe_blocking(model, second_of_audio) == "yeah"


@pytest.mark.mlx
async def test_the_real_model_gives_the_library_text() -> None:
    engine = ParakeetASR()

    def compare(model: Any) -> dict[str, tuple[str, str]]:
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        texts = {}
        for path in sorted(FIXTURES.glob("*.wav")):
            pcm, _ = sf.read(path, dtype="float32")
            mel = get_logmel(mx.array(np.asarray(pcm)), model.preprocessor_config)
            features, lengths = model.encoder(mel)
            tokens = model.decode_greedy(features, lengths)[0][0]
            expected = "".join(token.text for token in tokens).strip()
            texts[path.stem] = (greedy_text(model, features, int(lengths[0])), expected)
        return texts

    try:
        texts: dict[str, tuple[str, str]] = await engine._host.submit(
            compare, priority=Priority.ASR
        )
    finally:
        await engine.aclose()
    assert any(expected for _, expected in texts.values())
    assert {name: found for name, (found, _) in texts.items()} == {
        name: expected for name, (_, expected) in texts.items()
    }
