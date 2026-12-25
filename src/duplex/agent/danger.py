"""When the question "Is anyone in danger right now?" is asked a second time.

A caller who goes on with their sentence, or who didn't understand, hasn't
answered it. Everything else that isn't a plain no counts as danger.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

from duplex.tools.policy import classify_user_text, emergency_is_over

__all__ = ["didnt_understand", "is_no_answer_yet", "without_asking_back"]

_WHAT: Final = (
    r"(?:(?:im |i am )?sorry|pardon(?: me)?|excuse me|huh|hello|hi|come again|one more time"
    r"|what(?: was that| did you say| was the question)?|are you (?:still )?there"
    r"|(?:(?:can|could|would) you )?(?:please )?(?:repeat|say)(?: that| it| the question)?(?: again)?"
    r"|i (?:didnt|did not|couldnt|could not|cant|dont) (?:quite )?(?:hear|catch|get|understand)"
    r"(?: you| that| it| the question)?"
    r"|(?:je suis )?desolee?|excusez moi|quoi|comment|hein|allo|vous dites|vous etes (?:encore )?la"
    r"|(?:est ce que )?(?:vous )?(?:pouvez|pourriez)(?: vous)? (?:repeter|redire)(?: ca| la question)?"
    r"|repetez|(?:je n |j )ai (?:pas|rien|mal) (?:bien )?(?:compris|entendu)(?: la question)?"
    r"|um+|uh+|euh+|(?:please )?(?:wait|hang on|hold on)|(?:just )?(?:a|one) (?:moment|second|sec|minute)"
    r"|attendez|(?:un|une|deux) (?:instants?|moments?|secondes?|minutes?))"
)
_DIDNT_UNDERSTAND: Final = re.compile(rf"{_WHAT}(?: (?:{_WHAT}|please|s il vous plait))*")
_YES: Final = re.compile(
    r"(?:(?:um|uh|oh|well|euh|ben) )*"
    r"(?:yes|yeah|yep|yup|help|hurry|please (?:help|hurry|send)|oui|ouais|si$|aidez|au secours|vite)\b"
)

#: The question from its first word on: the agent's echo, or a caller asking back.
_THE_QUESTION: Final = re.compile(
    r"is anyone in(?: danger(?: right(?: now)?)?)?"
    r"|est ce que quelqu un est(?: en(?: danger(?: en(?: ce(?: moment)?)?)?)?)?"
)
#: "He's in danger", but not "in danger of falling". "Quelqu'un est en danger" is
#: part of the question itself, so it may be the agent's own echo.
_IN_DANGER: Final = re.compile(
    r"(?<!\bquelqu un )\b(?:is|s|am|m|are|re|est|suis|sommes|sont)"
    r"(?: (?:still|now|really|probably|maybe|definitely|encore|toujours|vraiment|peut etre))*"
    r" (?:in|en) (?:(?:real|great|serious|grave|mortal|grand) )?danger\b"
    r"(?! of (?!dying\b|death\b)| de (?!mort\b|mourir\b))"
)
_NOT: Final = re.compile(
    r"\b(?:not|never|nobody|no one|none|dont|doesnt|isnt|arent|if|when|pas|jamais|personne|si|quand)\b"
)


def _words(text: str) -> str:
    letters = unicodedata.normalize("NFD", re.sub(r"(?<=n)['\u2019](?=t\b)", "", text.lower()))
    plain = "".join(c for c in letters if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", plain).strip()


def didnt_understand(answer: str) -> bool:
    """Whether the caller only asks back or asks for time: "Sorry, what?", "Euh."."""
    return _DIDNT_UNDERSTAND.fullmatch(_words(answer)) is not None


def without_asking_back(answer: str) -> str:
    """``answer`` without a "What?" or "Sorry," before the answer itself."""
    while (parts := re.match(r"([^.,!?]+)[.,!?\s]+(.*\w.*)", answer, re.DOTALL)) and (
        didnt_understand(parts[1])
    ):
        answer = parts[2]
    return answer


def _says_danger(answer: str) -> bool:
    """Whether a part of ``answer`` says that somebody is in danger now."""
    parts = [_words(part) for part in re.split(r"[.,;!?]", answer)]
    return any(_IN_DANGER.search(part) and not _NOT.search(part) for part in parts)


def is_no_answer_yet(answer: str, *, heard_it_all: bool) -> bool:
    """Whether to ask again. ``answer`` is no plain no.

    Words over a question that wasn't heard to its end are the rest of the
    caller's own sentence, unless they are a yes or tell of danger by themselves.
    """
    if didnt_understand(answer) or _THE_QUESTION.fullmatch(_words(answer)):
        return True
    if heard_it_all or _YES.match(_words(answer)) or _says_danger(answer):
        return False
    return classify_user_text(answer) != "emergency" or emergency_is_over(answer)
