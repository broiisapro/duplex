"""Greedy decoding for Parakeet's transducer with fewer round trips to the GPU.

``parakeet_mlx`` waits for the GPU three times per step and works out a
confidence nobody here reads. Most steps find no token, and then the prediction
network's output stays the same, so the next frames can be scored together: one
round trip per token instead of three per step. The tokens are the same.

The model knows 25 European languages and writes some short sounds, "mm-hm" for
one, in Cyrillic. :func:`latin_tokens` finds the tokens that can be used without
leaving the Latin alphabet.

It also hears the hums people make while they listen as "Ma'am" or "M M.". The
first word of a turn therefore leans a little towards them (:func:`hum_tokens`).

When the sound stops in the middle of a sentence, the model likes to finish it:
"The reference is" became "The reference is a very good thing." It writes all those
words on one frame of 80 ms at the end, and :func:`without_made_up_words` drops them.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Final

__all__ = [
    "DEFAULT_LOOKAHEAD",
    "HUM_BONUS",
    "GreedyWalk",
    "greedy_text",
    "hum_tokens",
    "latin_tokens",
    "without_made_up_words",
]

#: Encoder frames (80 ms each) scored per round trip.
DEFAULT_LOOKAHEAD: Final = 8
#: Length of one encoder frame in milliseconds.
FRAME_MS: Final = 80
#: Added to the score of a token that starts or continues a hum. With 2, "Um, no."
#: began to turn into "Mm-hmm."; with 1, one of 141 other short clips changed.
HUM_BONUS: Final = 1.0
_HUMS: Final = (" Mm-hmm", " Mm-hm", " Mmhm", " Uh-huh", " Aha", " Mm")


@dataclass(slots=True)
class GreedyWalk:
    """The position in the encoder frames, following the library's rules.

    A step that doesn't advance may repeat ``max_symbols`` times; then the walk
    moves on by one frame.
    """

    length: int
    blank: int
    durations: Sequence[int]
    max_symbols: int | None
    step: int = 0
    stuck: int = 0
    #: The frame of the token that :meth:`advance` returned last.
    found_at: int = 0

    @property
    def done(self) -> bool:
        return self.step >= self.length

    def advance(self, tokens: Sequence[int], decisions: Sequence[int]) -> int | None:
        """Follow the best tokens and durations of the frames from ``step`` on.

        Returns the first token found, or ``None`` when the frames run out.
        """
        start = self.step
        while not self.done and self.step - start < len(tokens):
            index = self.step - start
            duration = self.durations[decisions[index]]
            self.step += duration
            if duration:
                self.stuck = 0
            else:
                self.stuck += 1
                if self.max_symbols is not None and self.stuck >= self.max_symbols:
                    self.step += 1
                    self.stuck = 0
            if tokens[index] != self.blank:
                self.found_at = start + index
                return tokens[index]
        return None


def latin_tokens(vocabulary: Sequence[str]) -> list[bool]:
    """For each token, whether all its letters are Latin; the blank comes last.

    Digits, punctuation and control tokens have no letters of another alphabet,
    so they stay.
    """
    return [
        all(not char.isalpha() or "LATIN" in unicodedata.name(char, "") for char in token)
        for token in vocabulary
    ] + [True]


def hum_tokens(vocabulary: Sequence[str], said: str) -> list[int]:
    """The tokens that continue ``said``, the turn's tokens so far, to a hum."""
    said = said.replace("▁", " ")
    if not any(hum.startswith(said) for hum in _HUMS):
        return []
    return [
        index
        for index, token in enumerate(vocabulary)
        if token and any(hum.startswith(said + token.replace("▁", " ")) for hum in _HUMS)
    ]


def without_made_up_words(
    found: Sequence[int], frames: Sequence[int], vocabulary: Sequence[str], last_frame: int
) -> list[int]:
    """The tokens without an ending that nobody said.

    ``frames`` has the encoder frame of each token and ``last_frame`` the one where
    the sound ends. Nobody starts two words within 80 ms, so if two start on one
    frame there or later, both are dropped, with all that follows. A word that began
    before keeps its last tokens. Within a turn two short words can share a frame
    ("il y a environ"), so there nothing is dropped.
    """
    starts = [i for i, token in enumerate(found) if vocabulary[token].startswith("▁")]
    for first, second in pairwise(starts):
        if frames[first] == frames[second] and frames[first] >= last_frame:
            return list(found[:first])
    return list(found)


def greedy_text(
    model: Any,
    features: Any,
    length: int,
    *,
    lookahead: int = DEFAULT_LOOKAHEAD,
    allowed: Any = None,
    hum_bonus: Callable[[str], Any] | None = None,
    stop: Callable[[], bool] | None = None,
    last_frame: int | None = None,
) -> str:
    """Decode one utterance's encoder output (batch of one) to text.

    ``allowed`` is a boolean array over the tokens and the blank; the others are
    never chosen. ``hum_bonus`` gives an array to add to the token scores for the
    tokens so far, or None; it decides between words, never between a word and
    silence. ``stop`` is asked before every round trip; the text so far is returned.
    ``last_frame`` is where the sound ends; words made up there are left out.
    """
    import mlx.core as mx
    from parakeet_mlx import tokenizer

    walk = GreedyWalk(length, len(model.vocabulary), model.durations, model.max_symbols)
    found: list[int] = []
    frames: list[int] = []
    said = ""
    encoded = model.joint.enc(features)
    output, state = model.decoder(None, None)
    while not walk.done and not (stop is not None and stop()):
        joined = encoded[:, walk.step : min(walk.step + lookahead, length)] + model.joint.pred(
            output.astype(features.dtype)
        )
        for layer in model.joint.joint_net:
            joined = layer(joined)
        scores = joined[0]
        token_scores = scores[:, : walk.blank + 1]
        if allowed is not None:
            token_scores = mx.where(allowed, token_scores, -mx.inf)
        choice = mx.argmax(token_scores, axis=-1)
        bonus = hum_bonus(said) if hum_bonus is not None else None
        if bonus is not None:
            word = mx.argmax(token_scores[:, : walk.blank] + bonus, axis=-1)
            choice = mx.where(choice == walk.blank, choice, word)
        best: Any = mx.stack(
            [
                choice,
                mx.argmax(scores[:, walk.blank + 1 :], axis=-1),
            ]
        )
        tokens, decisions = best.tolist()
        token = walk.advance(tokens, decisions)
        if token is not None:
            found.append(token)
            frames.append(walk.found_at)
            said += model.vocabulary[token]
            hidden = tuple(part.astype(features.dtype) for part in state)
            output, state = model.decoder(mx.array([[token]]), hidden)
    if last_frame is not None:
        found = without_made_up_words(found, frames, model.vocabulary, last_frame)
    return str(tokenizer.decode(found, model.vocabulary)).strip()
