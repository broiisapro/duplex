"""Runs Moshi for ``duplex.s2s``: sound in on standard input, sound and words out.

Every question is a size (4 bytes, big-endian) and that many bytes: 80 ms of the
caller as 1,920 little-endian int16 samples at 24 kHz. Size 0 starts a new call.
Every answer is two sizes and then the text (UTF-8) and the sound, each of which
may be empty. There is exactly one answer to each question, in order. The end of
the input ends the process.
"""

from __future__ import annotations

import os
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO, Protocol

BLOCK_SAMPLES = 1920
#: Ten minutes. Moshi's generator needs to know the longest call in advance.
MAX_STEPS = 7500
SEED = 299792458
#: Text tokens that stand for "no word now".
NO_WORD = (0, 3)


class Talker(Protocol):
    def reset(self) -> None: ...
    def step(self, block: bytes) -> tuple[str, bytes]: ...


class Moshi:
    """The 4-bit Moshi with its sound codec, set up as in ``moshi_mlx.run_inference``."""

    def __init__(self, folder: Path) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        import rustymimi
        import sentencepiece
        from moshi_mlx import models, utils

        self._mx, self._np, self._models, self._utils = mx, np, models, utils
        config = models.config_v0_1()
        self._other = config.other_codebooks
        self._model = models.Lm(config)
        self._model.set_dtype(mx.bfloat16)
        nn.quantize(self._model, bits=4, group_size=32)
        self._model.load_weights(str(folder / "model.q4.safetensors"), strict=True)
        self._model.warmup()
        self._words = sentencepiece.SentencePieceProcessor(
            str(folder / "tokenizer_spm_32k_3.model")
        )
        self._sound = rustymimi.Tokenizer(
            str(folder / "tokenizer-e351c8d8-checkpoint125.safetensors"),
            num_codebooks=max(config.generated_codebooks, config.other_codebooks),
        )
        self._talk: Any = None
        # The first steps are slower, so they shouldn't be a caller's.
        self.reset()
        for _ in range(4):
            self.step(bytes(2 * BLOCK_SAMPLES))

    def reset(self) -> None:
        self._mx.random.seed(SEED)
        self._sound.reset()
        for cache in self._model.transformer_cache:
            cache.reset()
        self._talk = self._models.LmGen(
            model=self._model,
            max_steps=MAX_STEPS,
            text_sampler=self._utils.Sampler(top_k=25),
            audio_sampler=self._utils.Sampler(top_k=250),
        )

    def step(self, block: bytes) -> tuple[str, bytes]:
        np = self._np
        pcm = np.frombuffer(block, dtype="<i2").astype(np.float32) / 32768
        codes = self._mx.array(self._sound.encode_step(pcm[None, None]))
        token = self._talk.step(codes.transpose(0, 2, 1)[0, :, : self._other])[0].item()
        text = "" if token in NO_WORD else self._words.id_to_piece(token).replace("▁", " ")
        said = self._talk.last_audio_tokens()
        if said is None:
            return text, b""
        sound = self._sound.decode_step(np.array(said[:, :, None]).astype(np.uint32))
        samples = np.clip(np.rint(sound[0, 0] * 32767), -32768, 32767)
        return text, samples.astype("<i2").tobytes()


def answer(talker: Talker, questions: BinaryIO, answers: BinaryIO) -> None:
    """Answer until the input ends."""
    while head := questions.read(4):
        text, sound = "", b""
        if size := int.from_bytes(head, "big"):
            text, sound = talker.step(questions.read(size))
        else:
            talker.reset()
        words = text.encode()
        answers.write(struct.pack(">II", len(words), len(sound)) + words + sound)
        answers.flush()


def run(load: Callable[[], Talker]) -> None:
    """Keep standard output for answers; anything a library prints goes to the error output."""
    with os.fdopen(os.dup(1), "wb") as answers:
        os.dup2(2, 1)
        answer(load(), sys.stdin.buffer, answers)


if __name__ == "__main__":
    run(lambda: Moshi(Path(sys.argv[1])))
