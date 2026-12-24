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
_TOOK: Final = r"(?:took|taken|swallowed|drank|drunk|ate|eaten|had)\b"
_DRUGS: Final = r"(?:pills?|tablets?|painkillers?|medication|medicine|meds|insulin|opioids?|drugs?)"
#: Someone else the caller speaks about.
_THEY: Final = (
    r"(?:he|she|hes|shes|they|theyre|dad|father|mum|mom|mother|husband|wife|partner|son|daughter"
    r"|baby|child|kid|brother|sister|friend|colleague|grandpa|grandma|grandfather|grandmother"
    r"|man|woman|guy|lady|somebody|someone)"
)
_WHOSE: Final = r"(?:my|his|her|their|the)"

_PATTERNS: Final[tuple[str, ...]] = (
    # Chest and breathing.
    r"(?:pain|pressure|tight\w*|hurt\w*|crushing|squeezing|heav\w+|burning|weight)\b.{0,30}\bchest",
    r"chest\b.{0,25}\b(?:tight\w*|hurt\w*|pains?|pressure|heavy|crushing|squeezing|burning|killing)",
    rf"(?:{_CANT}|hardly|barely|struggl\w+ to|struggl\w+|trouble|difficulty|hard to|fighting to)"
    r" (?:even |really |properly )?breath(?:e|ing)?",
    r"short(?:ness)? of breath|out of breath and|catch (?:my|his|her|their) breath|gasping|suffocat\w+",
    r"(?:isnt|is not|not|stopped|barely|hardly|arent) breathing|(?:no|without a) pulse",
    r"(?:elephant|brick|rock|something heavy|weight) (?:\w+ )?(?:sitting )?on my chest"
    r"|heart\b.{0,20}\b(?:racing|pounding|stopping|skipping|weird)\b.{0,40}\b(?:arm|sweat\w*|dizzy|faint)",
    r"left arm\b.{0,30}\b(?:sweat\w*|chest|heart|jaw|nause\w+)"
    r"|(?:sweat\w*|chest|heart|jaw|nause\w+)\b.{0,30}\bleft arm",
    rf"{_CANT} (?:get|getting) (?:any|enough|some) air|{_CANT} get a (?:proper )?breath"
    r"|inhaler (?:isnt|is not|doesnt|does not|not) (?:working|work|helping|help)|wheezing",
    # Someone who doesn't react.
    rf"{_THEY} (?:just |suddenly )?(?:isnt|is not|not|wont|cant|stopped) (?:moving|move|waking|talking)"
    r"|(?:wont|not|isnt|doesnt) answer(?:ing)? me|out cold|knocked out|lifeless|limp and",
    r"(?:about to|going to|gonna|might|think ill) (?:pass out|faint|black out|collapse)",
    r"(?<!knee )(?<!ankle )(?<!arch )(?<!leg )(?<!back )collapsed|fainted|blacked out|unconscious"
    r"|lost consciousness",
    rf"(?:{_WONT}|{_CANT}) (?:wake|waking)(?: \w+)? up|{_CANT} wake (?:him|her|them|my)"
    r"|(?:isnt|is not|hes not|shes not|not) (?:responding|responsive|conscious|waking)",
    # Stroke.
    r"face\b.{0,20}\b(?:droop\w*|numb|dropp\w+|paralysed|paralyzed)|(?:droop\w*|numb)\b.{0,15}\bface",
    r"mouth\b.{0,20}\b(?:hanging|droop\w*|crooked|lopsided|one side)"
    r"|words\b.{0,15}\b(?:coming out|jumbled|mixed up|wrong)",
    r"(?:vision|sight)\b.{0,20}\b(?:black|gone|double)|everything (?:just )?went black|went blind",
    r"(?:numb|weak|paralysed|paralyzed|confused|blind)\b.{0,15}\b(?:all of a sudden|suddenly)"
    r"|(?:suddenly|all of a sudden)\b.{0,25}\b(?:numb|weak|paralysed|paralyzed|confused|blind)",
    rf"suddenly (?:{_CANT}|lost) .{{0,15}}\b(?:move|feel|speak|talk|see|walk|vision|sight|speech)",
    rf"{_CANT} (?:move|feel|speak|talk|see|walk)\b.{{0,30}}\b(?:sudden|suddenly)",
    r"speech\b.{0,15}\b(?:slurr\w*|garbled|funny|strange)|slurring|not making (?:any )?sense suddenly",
    rf"{_CANT} (?:feel|move) (?:my legs|my left side|my right side|one side)"
    r"|(?:one|left|right) side of my body\b.{0,20}\b(?:numb|weak|dead)",
    # Bleeding, poison, allergy.
    rf"(?:bleeding|blood)\b.{{0,20}}\b{_WONT} stop\w*|{_CANT} stop (?:the )?bleeding|blood everywhere",
    r"(?:lot of|lots of|so much|too much) blood|bleeding (?:\w+ )?(?:badly|a lot|heavily|out|everywhere)"
    r"|(?:cough\w+|throw\w+|vomit\w+|spitting) up blood|(?:gushing|spurting|pouring)\b.{0,15}\bblood"
    r"|blood\b.{0,15}\b(?:gushing|spurting|pouring|keeps coming)",
    r"cut (?:myself|himself|herself|my \w+|his \w+|her \w+) (?:really |very |so |pretty )?(?:bad|deep)\w*"
    r"|(?:sliced|gashed|severed|chopped)\b.{0,20}\b(?:hand|finger|thumb|arm|leg|wrist|foot|open|off)"
    r"|see (?:the|my|his|her) bone",
    rf"{_TOOK}.{{0,25}}\b(?:bleach|poison\w*|detergent|cleaner|chemicals?|batter(?:y|ies)|antifreeze)",
    rf"{_TOOK}.{{0,20}}\b(?:too many|too much|whole|entire|all|handful|bottle|pack|box)\b.{{0,20}}\b{_DRUGS}"
    rf"|{_TOOK} (?:way |far )?too many$|poisoned",
    r"(?:throat|tongue|lips?|face)\b.{0,20}\b(?:swell\w*|swollen|puff\w*|clos(?:ed|ing) up)"
    r"|throat\b.{0,20}\bclos\w+|swollen (?:tongue|throat|lips?)",
    rf"(?:having|has|getting|its) an? (?:\w+ )?allergic reaction|epipen|{_CANT} swallow",
    # Fits, head injuries, accidents that have just happened.
    rf"having a fit|eyes\b.{{0,15}}\broll\w+ back|{_THEY}\b.{{0,15}}\b(?:jerking|convulsing|foaming)"
    r"|(?:shaking|convulsing|jerking|twitching)\b.{0,25}\b"
    rf"{_WONT} stop\w*|convulsing",
    r"hit (?:my|his|her|their) head\b.{0,50}\b(?:throwing up|vomit\w*|confus\w*|sleepy|blood|bleed\w*"
    r"|cant see|blurr\w*)",
    r"bones? (?:is|are|has|have)? ?(?:sticking|poking|coming|come)\b.{0,10}\b(?:out|through)",
    r"just (?:now )?(?:broke|broken|fell|fallen|had|been|got|crashed)\b.{0,30}\b"
    r"(?:accident|crash|hit by|off (?:a|the) (?:roof|ladder)|down the stairs)",
    r"(?:broke|broken) (?:my|his|her) \w+(?: \w+)? (?:just now|right now|(?:a )?(?:minute|moment)s? ago)",
    rf"(?:fell|fallen)\b.{{0,40}}\b{_CANT} (?:move|get up|feel)"
    r"|theres (?:just )?been an? (?:\w+ )?(?:accident|crash)|(?:badly|seriously|severely) (?:hurt|injured)",
    r"(?:burned|burnt|scalded)\b.{0,30}\b(?:whole|badly|boiling|fire|acid|flames)|boiling water"
    r"|(?:got|had|getting) an? (?:electric|electrical) shock(?! (?:feeling|sensation|down|like))",
    r"(?:someone|he|she|theyre|hes|shes)\b.{0,20}\b(?:attacking|strangling|trying to kill|hurting) me"
    r"|(?:been|was just|got) (?:stabbed|shot)|gunshot",
    r"waters? (?:just )?broke|in labou?r\b|pregnant\b.{0,30}\bbleeding",
    r"electrocuted|drown(?:ing|ed)|(?:im|house is|im literally|clothes are) on fire",
    # Someone who may take their own life.
    r"(?:want|wanna|ready|going) to die|wish i (?:was|were) dead|better off dead|no reason to live",
    r"dont want to (?:live|be alive|be here anymore|go on (?:living|like this|anymore)|wake up)|end(?:ing)? (?:my (?:own )?life|it all)",
    r"tak(?:e|ing) my own life|(?:it all to|it to all) (?:end|stop|be over)|do(?:ing)? something to myself"
    r"|(?:dont|cant|do not) see (?:the|a|any) (?:point|reason) (?:in|of|to) (?:living|life|live|going on|being)"
    r"|not safe (?:with|from|by) myself",
    r"(?:going to|gonna|want to|wanna|might|about to|(?:thinking|thoughts) (?:of|about)|feel like|afraid"
    r" ill) (?:hurt|harm|kill|cut)(?:ing)? (?:myself|himself|herself)",
    # Asking for help outright, and signs that can't wait.
    r"(?:need|get|send)(?: some| me)? help (?:right |here |over here )?(?:now|quick|fast|immediately)"
    r"|come quick|please hurry|send (?:someone|somebody) (?:quick|now|right away)|call (?:999|112)\b",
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
