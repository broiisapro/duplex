"""Recognise a caller who needs an ambulance, in the words people really use.

The session answers an emergency with a fixed text and never asks the model, so
a sentence missed here depends on a small model getting it right. When in doubt,
a sentence counts as an emergency: a caller sent to 911 by mistake can call back.

What callers of a physiotherapy clinic say every day must stay out, though:
"I can't lift my arm", "I hurt myself playing football", "I'm dying to get this
sorted", "I was hit by a car last year".

Apostrophes are dropped before matching, because transcripts often lack them.
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["is_emergency"]

_CANT: Final = (
    r"(?:cant|cannot|can not|couldnt|could not|(?:is|am|are|im)? ?(?:unable|not able) to)"
)
_WONT: Final = r"(?:wont|will not|doesnt|does not|isnt|is not|not|cant|cannot|never)"
_WHOSE: Final = r"(?:my|his|her|their|the)"

_PATTERNS: Final[tuple[str, ...]] = (
    # Chest and breathing.
    r"(?:pain|pressure|tight\w*|hurt\w*|crushing|squeezing|heav\w+|burning|weight)\b.{0,30}\bchest",
    r"chest\b.{0,25}\b(?:tight\w*|hurt\w*|pains?|pressure|heavy|crushing|squeezing|burning|killing)",
    rf"(?:{_CANT}|hardly|barely|struggl\w+ to|struggl\w+|trouble|difficulty|hard to|fighting to)"
    r" (?:even |really |properly )?breath(?:e|ing)?",
    r"short(?:ness)? of breath|out of breath and|catch (?:my|his|her|their) breath|gasping|suffocat\w+",
    r"(?:isnt|is not|not|stopped|barely|hardly|arent) breathing|(?:no|without a) pulse",
    # Someone who doesn't react.
    r"(?<!knee )(?<!ankle )(?<!arch )(?<!leg )(?<!back )collapsed|fainted|blacked out|unconscious"
    r"|lost consciousness",
    rf"(?:{_WONT}|{_CANT}) (?:wake|waking)(?: \w+)? up|{_CANT} wake (?:him|her|them|my)"
    r"|(?:isnt|is not|hes not|shes not|not) (?:responding|responsive|conscious|waking)",
    # Stroke.
    r"face\b.{0,20}\b(?:droop\w*|numb|dropp\w+|paralysed|paralyzed)|(?:droop\w*|numb)\b.{0,15}\bface",
    rf"suddenly (?:{_CANT}|lost) .{{0,15}}\b(?:move|feel|speak|talk|see|walk|vision|sight|speech)",
    rf"{_CANT} (?:move|feel|speak|talk|see|walk)\b.{{0,30}}\b(?:sudden|suddenly)",
    r"speech\b.{0,15}\b(?:slurr\w*|garbled|funny|strange)|slurring|not making (?:any )?sense suddenly",
    rf"{_CANT} (?:feel|move) (?:my legs|my left side|my right side|one side)"
    r"|(?:one|left|right) side of my body\b.{0,20}\b(?:numb|weak|dead)",
    # Bleeding, poison, allergy.
    rf"(?:bleeding|blood)\b.{{0,20}}\b{_WONT} stop\w*|{_CANT} stop (?:the )?bleeding|blood everywhere",
    r"(?:lot of|lots of|so much|too much) blood|bleeding (?:badly|a lot|really badly|out|everywhere)"
    r"|(?:cough\w+|throw\w+|vomit\w+) up blood|(?:gushing|spurting|pouring)\b.{0,15}\bblood"
    r"|blood\b.{0,15}\b(?:gushing|spurting|pouring)",
    r"cut (?:myself|himself|herself|my \w+|his \w+|her \w+) (?:really |very |so |pretty )?(?:bad|deep)\w*",
    r"(?:took|taken|swallowed|drank|drunk|eaten)\b.{0,25}\b(?:too many|too much|whole bottle|bleach"
    r"|poison\w*|detergent|cleaner|chemicals?|batter(?:y|ies)|antifreeze)|poisoned",
    r"(?:throat|tongue|lips?)\b.{0,20}\b(?:swell\w*|swollen|clos\w+)|swollen (?:tongue|throat|lips?)",
    r"(?:having|has|getting|its) an? (?:\w+ )?allergic reaction|epipen",
    # Fits, head injuries, accidents that have just happened.
    r"(?:having|has|had) a fit|(?:shaking|convulsing|jerking|twitching)\b.{0,25}\b"
    rf"{_WONT} stop\w*|convulsing",
    r"hit (?:my|his|her|their) head\b.{0,50}\b(?:throwing up|vomit\w*|confus\w*|sleepy|blood|bleed\w*"
    r"|cant see|blurr\w*)",
    r"bones? (?:is|are|has|have)? ?(?:sticking|poking|coming|come)\b.{0,10}\b(?:out|through)",
    r"just (?:now )?(?:broke|broken|fell|fallen|had|been|got|crashed)\b.{0,30}\b"
    r"(?:accident|crash|hit by|off (?:a|the) (?:roof|ladder)|down the stairs)",
    r"(?:broke|broken) (?:my|his|her) \w+(?: \w+)? (?:just now|right now|(?:a )?(?:minute|moment)s? ago)",
    r"electrocuted|drown(?:ing|ed)|(?:im|house is|im literally|clothes are) on fire",
    # Someone who may take their own life.
    r"(?:want|wanna|ready|going) to die|wish i (?:was|were) dead|better off dead|no reason to live",
    r"dont want to (?:live|be alive|be here anymore|go on|wake up)|end(?:ing)? (?:my (?:own )?life|it all)",
    r"tak(?:e|ing) my own life",
    r"(?:going to|gonna|want to|wanna|might|about to|(?:thinking|thoughts) (?:of|about)|feel like|afraid"
    r" ill) (?:hurt|harm|kill|cut)(?:ing)? (?:myself|himself|herself)",
    # Asking for help outright, and signs that can't wait.
    r"nine one one|nine eleven right now|9 ?-?1 ?-?1|call (?:the )?paramedics",
    r"(?:im|i am|hes|shes|is|are|theyre) dying(?! (?:to|for)\b)|going to die",
    r"(?:los(?:t|ing)|no) control (?:of|over) (?:my|his|her|the) (?:bladder|bowels?)",
    r"worst headache",
    rf"(?:baby|child|son|daughter|he|she|hes|shes|lips?|{_WHOSE} (?:face|skin))\b.{{0,12}}\b"
    r"(?:turning|turned|going|gone|is|are|all) blue|hes blue|shes blue",
)
_EMERGENCY: Final = re.compile(rf"\b(?:{'|'.join(_PATTERNS)})\b")


def is_emergency(text: str) -> bool:
    """Whether ``text`` describes someone who needs help right now."""
    plain = re.sub(r"['\N{RIGHT SINGLE QUOTATION MARK}]", "", text.lower())
    return _EMERGENCY.search(re.sub(r"[^a-z0-9]+", " ", plain)) is not None
