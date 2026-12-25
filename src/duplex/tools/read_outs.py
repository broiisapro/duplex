"""The sentences that tool results give the model to say, in English and French."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

from duplex.tools.french import read_back, service_in_french, time_in_french

__all__ = ["EnglishReadOuts", "FrenchReadOuts", "read_outs"]

_SUMMARY_RE: Final[re.Pattern[str]] = re.compile(
    r" with (?P<who>.+?) on (?P<day>\w+day), \w+ \d+ at (?P<time>.+)$"
)
_FRENCH_DONE_RE: Final[re.Pattern[str]] = re.compile(
    r" avec (?P<who>.+?) le (?P<day>\w+) \w+ \w+ à (?P<time>.+)$"
)


class EnglishReadOuts:
    """What the agent says about the clinic's answers."""

    nothing_free = "There's nothing free then. Shall I look at another day?"
    no_answer = "I'm sorry, I don't have any information about that."
    anything_else = "Is there anything else I can help with?"
    which_one = "Which one shall I book?"

    def clock(self, start: str) -> str:
        """A slot's ISO start the way the clinic's summaries write it ("2:00 PM")."""
        hour, minute = int(start[11:13]), start[14:16]
        return f"{hour % 12 or 12}:{minute} {'AM' if hour < 12 else 'PM'}"

    def offer(self, times: Sequence[str], *, taken: bool) -> str:
        sorry = "That time isn't free. " if taken else ""
        return f"{sorry}I have {' or '.join(times)}. Which suits you?"

    def offer_both(self, first: str, second: str) -> str | None:
        """Two proposals in one sentence, each with all its details, or ``None``.

        The day is said once, and so is the practitioner if both are with the same one.
        """
        one, two = _SUMMARY_RE.search(first), _SUMMARY_RE.search(second)
        if one is None or two is None or one["day"] != two["day"]:
            return None
        other = two["time"]
        if one["who"] != two["who"]:
            other = f"with {two['who']} at {two['time']}"
            first += ","
        return f"I have {first} or {other}. {self.which_one}"

    def book(self, summary: str) -> str:
        return f"That's {summary}. Shall I book it?"

    def move(self, new: str, old: str) -> str:
        return f"I'd book {new}, and {old}. Shall I go ahead?"

    def cancel(self, summary: str) -> str | None:
        """The question before a cancellation; in English the model asks it itself."""
        return None

    def both_stand(self, new: str, old: str) -> str:
        return f"You now have both: {new}, and {old.removeprefix('cancel ')}. I couldn't cancel the old one."

    def done(self, summary: str, *, cancelled: bool) -> str:
        """The sentence that says a proposal went through, or "" for an unknown summary.

        It names the day, time and practitioner in at most twelve words: the voice cuts
        longer ones, and the claim guard judges each piece alone.
        """
        match = _SUMMARY_RE.search(summary)
        if match is None:
            return ""
        appointment = f"with {match['who']} on {match['day']} at {match['time']}"
        if cancelled:
            return f"The appointment {appointment} is cancelled."
        return f"You're booked {appointment}."

    def about(self, service: Mapping[str, Any]) -> str:
        """The length and price of a service."""
        dollars, cents = divmod(int(service["price_cents"]), 100)
        price = f"{dollars} dollars" + (f" and {cents} cents" if cents else "")
        return f"{service['name']} takes {service['duration_min']} minutes and costs {price}."


class FrenchReadOuts(EnglishReadOuts):
    """The same in French. ``summary`` is always the clinic's English one."""

    nothing_free = "Il n'y a rien de libre à ce moment-là. Je regarde un autre jour ?"
    no_answer = "Désolée, je n'ai pas d'information à ce sujet."
    anything_else = "Puis-je vous aider avec autre chose ?"

    def clock(self, start: str) -> str:
        return time_in_french(int(start[11:13]), int(start[14:16]))

    def offer(self, times: Sequence[str], *, taken: bool) -> str:
        sorry = "Cette heure n'est pas libre. " if taken else ""
        return f"{sorry}J'ai {' ou '.join(times)}. Qu'est-ce qui vous convient ?"

    def book(self, summary: str) -> str:
        return f"Ce serait {read_back(summary)}. Je le réserve ?"

    def move(self, new: str, old: str) -> str:
        return f"Je vais réserver {read_back(new)}, et {read_back(old)}. Est-ce que je confirme ?"

    def cancel(self, summary: str) -> str | None:
        return f"Je vais {read_back(summary)}. Est-ce que je confirme ?"

    def both_stand(self, new: str, old: str) -> str:
        old = read_back(old).removeprefix("annuler ")
        return f"Vous avez maintenant les deux : {read_back(new)}, et {old}. Je n'ai pas pu annuler l'ancien."

    def done(self, summary: str, *, cancelled: bool) -> str:
        match = _FRENCH_DONE_RE.search(read_back(summary))
        if match is None:
            return ""
        appointment = f"avec {match['who']} {match['day']} à {match['time']}"
        if cancelled:
            return f"Le rendez-vous {appointment} est annulé."
        return f"C'est réservé {appointment}."

    def about(self, service: Mapping[str, Any]) -> str:
        dollars, cents = divmod(int(service["price_cents"]), 100)
        name = service_in_french(str(service["name"]), definite=True)
        price = f"{dollars} dollars" + (f" et {cents} cents" if cents else "")
        return (
            f"{name[0].upper()}{name[1:]} dure {service['duration_min']} minutes et coûte {price}."
        )


def read_outs(language: str) -> EnglishReadOuts:
    """The sentences in ``language`` ("fr", "fr-CA"); English for any other."""
    return FrenchReadOuts() if language.lower().split("-")[0] == "fr" else EnglishReadOuts()
