"""Ask the model whether somebody is in danger, beside the normal answer.

Word patterns miss emergencies that nobody thought of: "He's gone all floppy and he
won't look at me." So every caller turn is also put to the model as one yes-or-no
question. The patterns stay in charge of the emergency text, which they give at once.
A yes that only the model gives means asking "Is anyone in danger right now?"
(``FixedTexts.danger_question``), so a wrong yes costs one question.

The local model does one thing at a time, and this question takes it about 0.4 s.
Ask it once the answer has begun, never before: the caller would wait that much
longer for the first word.

``DUPLEX_DANGER_QUESTION=0`` switches it off.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Mapping
from typing import Final

from duplex.core.cancel import CancelToken
from duplex.core.config import Settings
from duplex.core.protocols import LLMProvider
from duplex.core.types import Message, TextDelta
from duplex.llm.mlx_local import MLXLocalProvider

__all__ = ["DangerQuestion", "make_danger_question"]

_logger = logging.getLogger("duplex.llm.danger")

_ENGLISH: Final = Message(
    role="system",
    content=(
        "You listen to calls to a physiotherapy clinic. Could someone be in danger of their life "
        "right now, going by what the caller says? Say yes if you aren't sure. Say no for "
        "appointments, ordinary pain, old illnesses and figures of speech. Answer with one word: "
        "yes or no."
    ),
)
#: In a trial the English question missed 6 of 20 French emergencies, this one none.
#: It asks for an English yes or no, so that both answers are read the same way.
_FRENCH: Final = Message(
    role="system",
    content=(
        "Tu écoutes les appels d'une clinique de physiothérapie. D'après ce que dit la personne, "
        "quelqu'un pourrait-il être en danger de mort en ce moment ? Réponds oui si tu n'es pas "
        "sûr. Réponds non pour les rendez-vous, les douleurs ordinaires, les anciennes maladies "
        "et les expressions. Réponds par un seul mot : yes ou no."
    ),
)
#: A reference or a number read out. The model takes "B K seed zero zero one" for danger.
_ONLY_A_NUMBER: Final = re.compile(
    r"(?:(?:it's|it is|the reference is|my number is) )?"
    r"(?:(?:[a-z]|\d+|bk|seed|underscore|dash|zero|oh|one|two|three|four|five|six|seven|eight|nine)"
    r"(?: |$))+"
)
#: After this the answer comes too late to be of use.
_TIMEOUT_S: Final = 5.0
_OFF: Final = frozenset({"0", "false", "no", "off"})


class DangerQuestion:
    """One question per caller turn, with a provider of its own.

    The conversation's provider keeps the processed conversation; asking something
    else in between would throw that away.
    """

    def __init__(self, provider: LLMProvider, *, timeout_s: float = _TIMEOUT_S) -> None:
        self.provider = provider
        self._timeout_s = timeout_s

    async def ask(self, said: str, cancel: CancelToken, *, language: str = "en") -> bool:
        """Whether the model thinks that ``said`` tells of danger right now.

        No answer counts as a no: the patterns have judged the turn already, and the
        call must go on. What the caller said is never logged.
        """
        words = " ".join(re.findall(r"[^\W_]+(?:'[a-z]+)?", said.lower()))
        if cancel.is_set or not words or _is_only_a_number(words):
            return False
        try:
            async with asyncio.timeout(self._timeout_s):
                french = language.lower().split("-")[0] == "fr"
                return await self._answer(_FRENCH if french else _ENGLISH, said, cancel)
        except Exception as error:
            _logger.warning("no answer to the danger question: %s", type(error).__name__)
            return False

    async def _answer(self, question: Message, said: str, cancel: CancelToken) -> bool:
        messages = [question, Message(role="user", content=f'Caller: "{said}"')]
        answer = ""
        began = time.monotonic()
        async for event in self.provider.stream(messages, [], cancel):
            if isinstance(event, TextDelta):
                answer += event.text
        _logger.warning(
            "TRIAL danger question answered %r after %.1f s", answer, time.monotonic() - began
        )
        return re.match(r"\s*yes\b", answer, re.IGNORECASE) is not None


def _is_only_a_number(words: str) -> bool:
    return _ONLY_A_NUMBER.fullmatch(words) is not None and "nine one one" not in words


def make_danger_question(
    settings: Settings,
    *,
    model: str = "qwen3-4b",
    env: Mapping[str, str] | None = None,
    slowdown: float = 1.0,
) -> DangerQuestion | None:
    """The question for one call, or ``None`` if it isn't to be asked.

    ``model`` is the name of the conversation's local model. With another one, a
    second model would be loaded beside it.

    Only the local model is asked. Replayed calls know no extra question, and a paid
    remote model would get a second request for every turn.
    """
    values = os.environ if env is None else env
    if values.get("DUPLEX_DANGER_QUESTION", "").strip().lower() in _OFF:
        return None
    if settings.llm_provider != "mlx":
        return None
    provider = MLXLocalProvider(model, max_tokens=1, background=True)
    # A test call can run on a slower clock, and the limit has to follow it.
    return DangerQuestion(provider, timeout_s=_TIMEOUT_S * slowdown)
