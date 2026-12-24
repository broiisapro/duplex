"""Which facts about the clinic a caller asks for, and how to say them.

A small model sometimes answers "Where are you located?" with an address it made
up. So the question is recognised here, in code, and the answer is looked up
before the model speaks (see :mod:`duplex.llm.lookup`).

The patterns only match questions about the clinic itself. "Do you have anything
on Friday at three?" and "I'd like a sports massage" are for the scheduler, and
"How much is that?" is about the service that was just offered.
"""

from __future__ import annotations

import re
from typing import Final

from duplex.tools.french import plain_words

__all__ = [
    "asked_topics",
    "asks_about_the_clinic",
    "asks_only_about_the_clinic",
    "faq_question",
    "french_answer",
    "spoken_answer",
]

_THE_CLINIC: Final = r"(?:you|you guys|the clinic|the place|the office)"
_IS: Final = r"(?:is|are|'s|'re)"

#: Per topic: the clinic's own question, and how callers ask it.
_TOPICS: Final[dict[str, tuple[str, str]]] = {
    "hours": (
        "What are your opening hours?",
        r"\b(?:opening|business|office|working) (?:hours|times)\b|\b(?:your|the clinic's) hours\b"
        rf"|\b(?:when|what time|how late|how early|what days) (?:do|does|{_IS}) {_THE_CLINIC} "
        r"(?:open|close|closed|there)\b"
        rf"|\b{_IS} {_THE_CLINIC} (?:open|closed)\b|\bdo(?:es)? {_THE_CLINIC} (?:open|close)\b"
        r"|\bhours (?:on|for) (?:the )?(?:week|satur|sun|mon|fri)",
    ),
    "location": (
        "Where are you located?",
        rf"\bwhere(?: exactly)? ?{_IS} {_THE_CLINIC}\b(?! from)|\bwhere(?:abouts)? .*\blocated\b"
        r"|\b(?:your|the clinic's|the) (?:address|location)\b|\bdirections\b"
        rf"|\bhow (?:do|can|would) i (?:find|get to) {_THE_CLINIC}\b",
    ),
    "parking": ("Is there parking at the clinic?", r"\bparking\b|\b(?:can|could|do|to) i? ?park\b"),
    "prices": (
        "How much do treatments cost?",
        r"\bhow much (?:do(?:es)?|is|are|would|for|will)\b(?! (?:it|that|this|time)\b)"
        r"|\bwhat (?:do(?:es)?|would|will) (?!it\b|that\b|this\b).*\bcost\b"
        r"|\b(?:your|the) (?:prices|price list|rates|fees)\b|\b(?:price|cost) (?:of|for) an? ",
    ),
    "direct_billing": (
        "Do you offer direct billing to insurance?",
        r"\bdirect(?:ly)? bill|\bbill (?:my|the|our|to)\b|\bextended health\b|\bmy benefits\b"
        r"|\b(?:take|accept|cover(?:ed)?|bill|claim|through|with|use|have) .*\binsur"
        r"|\binsurance (?:cover|claim|compan|plan)",
    ),
    "what_to_bring": (
        "What should I bring to my appointment?",
        r"\b(?:what|anything|something) .*\b(?:bring|wear)\b"
        r"|\b(?:do|should|must) i (?:need to |have to )?(?:bring|wear)\b"
        r"|\bdo i need (?:a|any) (?:referral|doctor's note)\b",
    ),
    "cancellation_policy": (
        "What is your cancellation policy?",
        r"\b(?:cancellation|no-show|late) (?:policy|fee|charge)|\bhow much notice\b"
        r"|\bif i(?:'m| am| come| arrive| show up) (?:running )?late\b",
    ),
    "first_visit": (
        "What happens at the first visit?",
        r"\bwhat (?:happens|to expect|should i expect|can i expect)\b.*"
        r"\b(?:first|initial|visit|appointment|assessment)\b",
    ),
    "accessibility": (
        "Is the clinic accessible?",
        r"\bwheelchair\b|\baccessib|\bstep[- ]free\b|\b(?:an|any) (?:elevator|stairs|lift)\b",
    ),
    "practitioners": (
        "Who works at the clinic?",
        r"\bwho works\b|\bwho (?:are|is) (?:the|your) (?:practition|therap|physio|team|staff)"
        r"|\bhow many (?:practition|therap|physio)",
    ),
    "services": (
        "What services do you offer?",
        r"\bwhat (?:services|treatments|kinds? of|types? of) .*\b(?:offer|have|do|provide)\b"
        rf"|\bwhat do(?:es)? {_THE_CLINIC} (?:offer|do|treat)\b",
    ),
    "real_clinic": (
        "Is this a real clinic?",
        rf"\b(?:is this|{_IS} {_THE_CLINIC}|is it) (?:a |an )?(?:real|actual|fake|fictional)\b"
        rf"|\bdo(?:es)? {_THE_CLINIC} (?:really|actually) exist\b",
    ),
    "payment": (
        "How can I pay?",
        r"\b(?:how|can|could|do) (?:do |can |should )?i pay\b"
        r"|\b(?:take|accept) (?:credit|debit|cash|cards?|visa|mastercard)\b",
    ),
    "contact": (
        "How do I contact the clinic?",
        r"\byour (?:phone )?number\b|\b(?:an|your) e-?mail\b"
        r"|\bhow (?:do|can) i (?:contact|reach|call|email) (?:you|the clinic)\b",
    ),
}
_CLINIC_FR: Final = r"(?:vous|la clinique|le bureau)"
#: The same questions in French, without accents, apostrophes and punctuation.
_TOPICS_FR: Final[dict[str, str]] = {
    "hours": r"\bheures? d ouverture\b|\b(?:vos|les) heures\b|\bhoraires?\b(?! de rendez)"
    r"|\b(?:etes vous|vous etes|est elle|clinique est) (?:ouverte?s?|fermee?s?)\b"
    r"|\b(?:ouvrez|fermez)(?: vous)?\b|\bvous (?:ouvrez|fermez)\b|\bclinique (?:ouvre|ferme)\b",
    "location": r"\bou (?:etes vous|est ce que vous etes|se trouve|est (?:situee )?la clinique|vous trouvez)"
    r"|\bou est ce que (?:la clinique|c est situe)|\bvous etes (?:ou|situes?)\b|\b(?:votre|l) adresse\b"
    r"|\bcomment (?:je fais pour )?(?:se rendre|me rendre|venir|y aller)\b",
    "parking": r"\bstationne\w*|\bparking\b|\bme garer\b|\bse garer\b",
    "prices": r"\b(?:combien|c est combien)\b.{0,20}\b(?:coute\w*|pour|un|une|l|le|la)\b(?! (?:ca|cela|temps|heure))"
    r"|\b(?:vos|les|quels sont les) (?:prix|tarifs)\b|\b(?:le )?(?:prix|tarif) (?:d|de|du|pour)\b",
    "direct_billing": r"\bassurances?\b(?! maladie de)|\bassureurs?\b|\bfactur\w+ direct\w*|\breclamation\b",
    "what_to_bring": r"\b(?:quoi|qu est ce que|que|quelque chose)\b.{0,25}\b(?:apporter|amener|porter|mettre)\b"
    r"|\b(?:dois je|je dois|faut il)\b.{0,12}\b(?:apporter|amener)\b",
    "cancellation_policy": r"\bpolitique d annulation\b|\bfrais d annulation\b|\bsi j(?: annule| arrive en retard| e manque)\b"
    r"|\bannuler\b.{0,20}\b(?:sans frais|a la derniere minute)\b",
    "first_visit": r"\b(?:premiere visite|premier rendez vous|premiere fois)\b.{0,30}\b(?:passe|deroule|dure)\w*"
    r"|\b(?:passe|deroule)\w*\b.{0,30}\b(?:premiere visite|premier rendez vous|premiere fois)\b",
    "accessibility": r"\bfauteuil roulant\b|\baccessible\b|\bascenseur\b|\bescaliers?\b|\bmobilite reduite\b",
    "practitioners": r"\bqui travaille\b|\bvotre equipe\b|\bcombien de (?:physio|therapeute|masso)\w*"
    r"|\bqui sont (?:les|vos) (?:physio|therapeute|masso)\w*",
    "services": r"\bquels? (?:services|traitements|soins|types? de)\b|\b(?:vos|les) services\b"
    rf"|\bqu est ce que {_CLINIC_FR} (?:offre\w*|fait\w*|propose\w*)\b",
    "real_clinic": r"\b(?:vraie|veritable|fausse|fictive) clinique\b|\bclinique (?:reelle|fictive)\b"
    r"|\bexiste\w* (?:vraiment|pour vrai)\b",
    "payment": r"\bcomment\b.{0,20}\bpayer\b|\b(?:acceptez|prenez)(?: vous)?\b.{0,20}\b(?:cartes?|comptant|cash|debit|credit"
    r"|visa|interac)\b|\bpayer (?:par|en|avec)\b",
    "contact": r"\bvotre (?:numero|courriel|email|telephone)\b|\bcomment vous (?:joindre|contacter|rejoindre)\b",
}
_PATTERNS_FR: Final = {topic: re.compile(asked) for topic, asked in _TOPICS_FR.items()}
_GENERAL_FR: Final = re.compile(
    r"\b(?:avez vous|vous avez|offrez vous|vendez vous|traitez vous|parlez vous|est ce qu il y a|y a t il) "
    r"(?:un|une|des|du|de l|les)\b"
)
_SCHEDULING_FR: Final = re.compile(
    r"\b(?:\w+di|dimanche|demain|aujourd hui|matin|midi|soir|heures?|\d+|semaine|places?|rendez vous|disponib\w+"
    r"|libres?|autres?|quelque chose|plus tard|plus tot|massages?|acupuncture|evaluations?|suivi"
    r"|dana|priya|marcus|yusuf|reservation|creneaux?|trous?)\b"
)
_WANTS_MORE_FR: Final = re.compile(
    r"\b(?:oui|ouais|non|d accord|attendez|(?<!d )(?:reserv|deplac|report)\w+|annulez|rendez vous (?:pour|avec|le|\w+di)"
    r"|prendre (?:un )?rendez vous|je (?:voudrais|veux|prefere)|j aimerais|j ai besoin|libres?|disponib\w+)\b"
)
_PATTERNS: Final = {topic: re.compile(asked) for topic, (_, asked) in _TOPICS.items()}

#: "Do you have a pool?": no known topic, but still a question about the clinic.
_GENERAL: Final = re.compile(
    r"\bdo(?:es)? (?:you|the clinic|the place) (?:have|offer|allow|sell|provide|accept|treat|speak)\b"
    r"|\b(?:is|are) there (?:a|an|any)\b|\bcan i bring\b"
)
#: Words that make it a question for the scheduler instead.
_SCHEDULING: Final = re.compile(
    r"day\b|days\b|\b(?:any(?:thing|one|body)|something|else|other|another|slots?|times?|openings?"
    r"|spots?|space|room for|appointments?|booking|availab\w+|free|later|earlier|sooner|next|week"
    r"|tomorrow|morning|noon|afternoon|evening|tonight|o'clock|half past|quarter|am|pm|at \w+"
    r"|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+"
    r"|massages?|acupuncture|assessments?|follow[- ]ups?|dana|priya|marcus|yusuf)\b"
)

#: An answer to the agent, or a wish that the clinic's answer doesn't cover.
_WANTS_MORE: Final = re.compile(
    r"\b(?:yes|yeah|yep|no|nope|wait|book|reschedule|move|change|cancel|available|availability"
    r"|anything (?:on|at|for|free|open|later|earlier)|slots?|(?:can|could|may) i (?:get|have|come)"
    r"|i(?:'d| would) (?:like|love|prefer)|i(?:'m| am) looking|(?<!do )i (?:need|want))\b"
)

#: Words that name a priced service, as in the clinic's price list.
_PRICED: Final = ("follow-up", "acupuncture")
#: "a massage" means every massage, "a sports massage" just that one.
_PRICED_GROUPS: Final = {
    "massage": ("sports", "therapeutic"),
    "assessment": ("initial", "vestibular"),
}
_DEMO: Final = re.compile(r"\b(?:invented|fictional)\b")


def asked_topics(text: str) -> tuple[str, ...]:
    """The facts about the clinic that ``text`` asks for, in the order they come up."""
    said = _plain(text)
    found = [(match.start(), topic) for topic, p in _PATTERNS.items() if (match := p.search(said))]
    french = plain_words(text)
    known = {topic for _, topic in found}
    found += [
        (match.start(), topic)
        for topic, p in _PATTERNS_FR.items()
        if topic not in known and (match := p.search(french))
    ]
    return tuple(topic for _, topic in sorted(found))


def asks_about_the_clinic(text: str) -> bool:
    """Whether the clinic should be asked, even if it may not know the answer."""
    said = _plain(text)
    general = _GENERAL.search(said) is not None and _SCHEDULING.search(said) is None
    french = plain_words(text)
    if _GENERAL_FR.search(french) is not None and _SCHEDULING_FR.search(french) is None:
        general = True
    return general or bool(asked_topics(text))


def asks_only_about_the_clinic(text: str) -> bool:
    """Whether ``text`` is such a question, and the caller wants nothing else."""
    wants_more = _WANTS_MORE.search(_plain(text)) or _WANTS_MORE_FR.search(plain_words(text))
    return asks_about_the_clinic(text) and wants_more is None


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").lower())


def faq_question(topic: str) -> str:
    """The clinic's own question for ``topic``, which always finds its answer."""
    return _TOPICS[topic][0]


def spoken_answer(topic: str, answer: str, asked: str) -> str:
    """The clinic's ``answer`` as the agent says it: only what was ``asked``."""
    if topic == "prices":
        return _prices(answer, asked.lower())
    if topic != "real_clinic":
        # The caller hears that the clinic is fictional at the start of every call.
        kept = [s for s in re.split(r"(?<=[.!?]) ", answer) if not _DEMO.search(s)]
        answer = " ".join(kept) or answer
    answer = answer.removeprefix("In general terms: ").replace(" \N{EM DASH} ", ", ")
    return answer[0].upper() + answer[1:]


def _prices(answer: str, asked: str) -> str:
    """The prices of the services that were ``asked`` for, or the whole list."""
    items = re.findall(r"([a-z][a-z -]*?) (\$\d+)", answer.replace(" and ", ", "))
    words = [word for word in _PRICED if word in asked.replace("follow up", "follow-up")]
    for group, kinds in _PRICED_GROUPS.items():
        words += [kind for kind in kinds if kind in asked] or [group] * (group in asked)
    named = [item for item in items if any(w in item[0] for w in words)]
    if not named:
        return answer
    said = [f"{name} is {price}" for name, price in named]
    text = " and ".join([", ".join(said[:-1]), said[-1]] if len(said) > 1 else said)
    return f"{text[0].upper()}{text[1:]}, before tax."


def french_answer(topic: str, answer: str, asked: str) -> str:
    """The clinic's French ``answer``; of the price list, only what was ``asked`` for."""
    if topic != "prices":
        return answer
    said = plain_words(asked)
    items = re.findall(
        r"([^\W\d][\w ]*?) (\d+ dollars)", answer.split(": ")[-1].replace(" et ", ", ")
    )
    exact = [item for item in items if plain_words(item[0]) in said]
    groups = [g for g in ("massage", "evaluation", "suivi") if g in said]
    named = exact or [item for item in items if any(g in plain_words(item[0]) for g in groups)]
    if not named:
        return answer
    text = ", ".join(f"{name} : {price}" for name, price in named)
    return f"{text[0].upper()}{text[1:]}, avant taxes."
