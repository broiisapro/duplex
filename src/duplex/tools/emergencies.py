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
_TOOK: Final = r"(?:took|taken|swallowed|drank|drunk|ate|eaten)\b"
_DRUGS: Final = r"(?:pills?|tablets?|painkillers?|medication|medicine|meds|insulin|opioids?|drugs?)"
#: "He can't move his neck" and "she isn't talking about it" are everyday sentences.
_WITH_OBJECT: Final = (
    r"(?:to (?:me|us|him|her) )?about|to|it|its|his|her|hers|my|the|their|our|on|off|onto|past|well|much"
    r"|very|right|as|like|that|this|any|house|around|than|enough|properly since|until|for"
)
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
    r"short(?:ness)? of breath|gasping|suffocat\w+",
    rf"(?:{_CANT}|trouble) (?:even |seem to )?catch(?:ing)? (?:my|his|her|their) breath|cant get (?:my|his|her) breath",
    r"(?:isnt|is not|not|stopped|barely|hardly|arent) breathing|(?:no|without a) pulse",
    r"(?:elephant|brick|rock|something heavy|weight) (?:\w+ )?(?:sitting )?on my chest"
    r"|heart\b.{0,20}\b(?:racing|pounding|stopping|skipping|weird)\b.{0,40}\b(?:arm|sweat\w*|dizzy|faint)",
    r"left arm\b.{0,30}\b(?:sweat\w*|chest|heart|jaw|nause\w+)"
    r"|(?:sweat\w*|chest|heart|jaw|nause\w+)\b.{0,30}\bleft arm",
    rf"{_CANT} (?:get|getting) (?:any|enough|some) air|{_CANT} get a (?:proper )?breath"
    r"|inhaler (?:isnt|is not|doesnt|does not|not) (?:working|work|helping|help)|wheezing",
    r"(?:clutching|grabbing|gripping|rubbing)\b.{0,25}\bchest|(?:crushing|squeezing)\b.{0,30}\b(?:ribs|breastbone)"
    r"|(?:almost|keep|keeps|nearly) (?:blacking out|fainting|passing out)|defibrillator\b.{0,30}\bshock\w*",
    r"(?:puffer|inhaler)s?\b.{0,20}\b(?:isnt|is not|doesnt|not|nothing|empty)|breath is a fight"
    r"|fight(?:ing)? for (?:breath|air|every breath)",
    # Someone who doesn't react.
    rf"{_THEY} (?:just |suddenly )?(?:isnt|is not|not|wont|cant|stopped) (?:moving|move|waking|talking)"
    rf"(?! (?:{_WITH_OBJECT})\b)"
    r"|(?:wont|not|isnt|doesnt) answer(?:ing)? me(?! about)|out cold|knocked out|lifeless|limp and",
    r"(?:about to|going to|gonna|might|think ill) (?:pass out|faint|black out|collapse)",
    rf"(?:i|{_THEY}) (?:just |suddenly |has |have |has just )*collapsed|fainted|blacked out|unconscious"
    r"|lost consciousness",
    rf"(?:{_WONT}|{_CANT}) (?:wake|waking)(?: \w+)? up|{_CANT} wake (?:him|her|them|my)"
    r"|(?:isnt|is not|hes not|shes not|not) (?:responding|responsive|conscious|waking)",
    rf"{_WONT} (?:open (?:his|her|their) eyes|come (?:to|around|round)\b|coming (?:to|around|round)|stay awake)"
    rf"|{_CANT} (?:open (?:his|her|their) eyes|stay awake|rouse|get (?:\w+ ){{1,2}}to (?:come to|wake|respond))",
    r"shaking (?:him|her|them)\b.{0,20}\b(?:nothing|no response|not)|barely (?:with us|awake|conscious"
    r"|responsive|there)|(?:hes|shes|he is|she is|theyre) really out of it|doesnt know (?:where|who) (?:he|she) is|man down",
    rf"(?:gone|went|going|all|hes|shes) (?:all |so |completely )?(?:floppy|limp|clammy)\b|{_THEY} (?:has |have |just |is )?(?:gone|went|going|turned) (?:all )?(?:grey|gray)"
    rf"|cold and clammy|{_THEY}\b.{{0,20}}\bfunny colou?r|{_THEY}\b.{{0,15}}\blying (?:in|on) the (?:road|street|ground|floor)",
    # Stroke.
    r"half (?:of )?(?:my |his |her )?(?:\w+ )?face|only one side (?:moved|moves|works)|talking (?:gibberish"
    r"|nonsense)|drooling|cant say (?:his|her|their|my) (?:own )?name",
    r"(?:arm|leg|side|hand)\b.{0,30}\bjust (?:quit|stopped) working|cant get (?:a|any) (?:word|sentence|words) out"
    r"|cant finish a (?:word|sentence)",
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
    r"spurting|pouring out (?:of|from) (?:my|his|her|it|the wound)|(?:cut|wound|stitches|incision) (?:just )?(?:opened up|split open|burst)",
    r"(?:swallowed|took|taken)\b.{0,40}\b(?:bunch of|weeks worth|way too much|heart pills|sleeping pills)"
    r"|carbon monoxide|gas leak|hives all over|(?:struggling to|trouble) swallow(?:ing)?",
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
    r"(?:throats?|tongues?|lips?|face|faces)\b.{0,20}\b(?:ballooning|getting huge|swell\w*|swollen|puff\w*|clos(?:ed|ing) up)"
    r"|throats?\b.{0,20}\bclos\w+|swollen (?:tongue|throat|lips?)",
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
    r"waters? (?:just )?broke|in labou?r\b(?! (?:law|relations|unions?|disputes?|economics|management|studies|negotiations?|hire))|pregnant\b.{0,30}\bbleeding",
    r"electrocuted|drown(?:ing|ed)(?! in (?:work|paper|emails?|debt|bills))|(?:im|house is|im literally|clothes are) on fire",
    r"(?:cracked|smashed|banged|hit) (?:my|his|her|their) (?:head|skull)\b.{0,80}\b(?:throwing up|vomit\w*"
    r"|confus\w*|doesnt know|blood|bleed\w*)|clear (?:stuff|fluid|liquid)\b.{0,20}\b(?:ear|ears|nose)",
    r"(?:arms and legs|whole body|body) (?:is |are |keeps? )?(?:twitching|jerking|shaking)"
    r"|epilep\w+\b.{0,60}\b(?:in a row|not coming|wont stop|again and again)",
    r"skins? (?:is )?(?:coming|peeling) off|fire in (?:my|the|our)|live wire|(?:acid|chemicals?)\b.{0,20}\b"
    r"(?:splash\w*|in (?:my|his|her) (?:face|eyes?))|burn(?:ed|t) (?:both|all) (?:my|his|her)"
    r"|burn(?:ed|t) (?:my|his|her) \w+ (?:really |very |so )?bad\w*",
    r"(?:oil|kettle|boiling)\b.{0,20}\b(?:all over|came down)|just got hit|got hit (?:outside|in front)",
    r"(?:hes|shes) (?:hitting|beating|hurting|choking) me|breaking in(?:to)? (?:my|our)|(?:hes|shes|guy|man|he|she) (?:\w+ )?(?:got|has|with|waving) a (?:knife|gun)\b(?! (?:in|massag\w+))"
    r"|hiding (?:from him|from her|with my kids|in the (?:bathroom|closet))",
    r"see the (?:babys )?head|babys coming (?:right )?now|babys coming like|(?:had|having) the baby (?:in the|right|now)"
    r"|(?:baby|newborn|he|she) (?:isnt|is not) crying",
    r"\bcpr on\b|overdos(?:ing|ed)|stuck in (?:his|her|my) throat|(?:wont|doesnt|isnt) (?:quit|stop) bleeding"
    r"|doesnt look like (?:hes|shes) breathing|caught fire|(?:need|call|get) the police|kill me if"
    r"|swelling shut|swollen (?:closed|shut)|having the baby(?! (?:in|on|next|this|at))|seeing flashes|smashed under|trapped under",
    # Pressure on the nerves at the end of the spine: numb where one sits, no control.
    r"(?:numb\w*|cant feel|no feeling)\b.{0,40}\b(?:between my legs|groin|saddle|bum|seat|inner thighs|insides of my thighs"
    r"|below (?:my|the) waist|genitals)|(?:between my legs|groin|bum|seat|thighs|below (?:my|the) waist)\b.{0,25}\bnumb"
    rf"|{_CANT} (?:pee|urinate|go to the (?:toilet|bathroom)|empty my bladder)|(?:able|havent been) to go to the toilet"
    r"|(?:wet|soiled|peed) myself",
    r"cant (?:lift|feel|move) (?:either|both|any of) (?:my )?(?:foot|feet|leg|legs|arms?)|both (?:my )?legs have gone weak"
    r"|cant (?:feel|move) my arms (?:or|and) (?:my )?legs",
    r"(?:pool|puddle) of blood|blood (?:is )?coming (?:out of|from|through)|blood\b.{0,25}\bwont stop|lost a finger"
    r"|cough\w* blood",
    r"\barm (?:just |has |is |suddenly )*(?:went|gone|going) (?:numb|dead|heavy)|cant get my words|(?:gone|going|went) blind"
    r"|went dark|(?:standing|sitting) on my chest|soaked in sweat|head (?:just )?exploded",
    r"seizures?\b.{0,40}\b(?:having one|on the (?:floor|ground))|(?:hes|shes) (?:lying )?on the (?:floor|ground)(?! (?:doing|stretching|with|for|playing))"
    r"|having (?:one|a seizure|a stroke|a heart attack) (?:right )?now|hes having one\b|keeps falling asleep on me"
    r"|leg is bent the wrong way|sharp pain again|hurts to breathe and|(?:drank|ate) something from under the sink",
    r"(?:locked|hiding)\b.{0,25}\b(?:with a gun|gun)|says (?:hes going to|hell) (?:use it|kill)|break(?:ing)? the door down"
    r"|smoke in (?:the|my|our)|dont trust myself|pills in front of me|lips are gr[ea]y",
    r"(?:kitchen|building|apartment|stove|car|garage|room|bed)(?:s| is) on fire|smoke (?:is )?filling|blood (?:is )?(?:pumping|squirting)"
    r"|(?:wont|doesnt|isnt|not) respond(?:ing)? when i|(?:boyfriend|girlfriend|husband|wife|partner|ex|dad|father|son) (?:is|keeps) (?:hitting|beating|choking) me"
    r"|cough\w* up (?:pink )?(?:foam|blood)|standing on (?:the|a) bridge and",
    # Someone who may take their own life.
    r"(?:want|wanna|ready|going) to die|wish i (?:was|were) dead|better off dead|no reason to live",
    r"dont want to (?:live|be alive|be here anymore|go on (?:living|like this|anymore)|wake up)|end(?:ing)? (?:my (?:own )?life|it all)",
    r"tak(?:e|ing) my own life|(?:it all to|it to all) (?:end|stop|be over)|do(?:ing)? something to myself"
    r"|(?:dont|cant|do not) see (?:the|a|any) (?:point|reason) (?:in|of|to) (?:living|life|live|going on|being)"
    r"|not safe (?:with|from|by) myself",
    r"(?:going to|gonna|want to|wanna|might|about to|(?:thinking|thoughts) (?:of|about)|feel like|afraid"
    r" ill) (?:hurt|harm|kill|cut)(?:ing)? (?:myself|himself|herself)",
    # Asking for help outright, and signs that can't wait.
    r"(?:need|get|send)(?: some| me)? help (?:right |here |over here )?(?:now|quick|fast|immediately)(?! (?:with|to|booking|finding)\b)"
    r"|come quick|please hurry|send (?:someone|somebody) (?:quick|now|right away)|call (?:999|112)\b",
    r"nine one one|nine eleven right now|9 ?-?1 ?-?1|paramedics (?:here|please|now)|(?:call|get|need|send) (?:the |some )?paramedics|send help|send (?:somebody|someone)(?: please)?$",
    r"(?:im|i am|hes|shes|is|are|theyre) dying(?! (?:to|for)\b)|going to die",
    r"(?:los(?:t|ing)|no) control (?:of|over) (?:my|his|her|the) (?:bladder|bowels?)",
    r"worst headache",
    rf"(?:baby|child|son|daughter|he|she|hes|shes|lips?|{_WHOSE} (?:face|skin))\b.{{0,12}}\b"
    r"(?:turning|turned|going|gone|is|are|all|look|looks) (?:blue|purple)|hes blue|shes blue",
)
_EMERGENCY: Final = re.compile(rf"\b(?:{'|'.join(_PATTERNS)})\b")

#: What a physiotherapist treats. Not the left arm, the chest, the belly or the head.
_TREATED: Final = (
    r"(?:knees?|backs?|backside|spine|tailbone|shoulders?|shoulder blades?|necks?|hips?|ankles?|elbows?|wrists?|hands?"
    r"|fingers?|thumbs?|foot|feet|heels?|toes?|legs?|thighs?|calf|calves|shins?|hamstrings?|quads?|glutes?|buttocks?"
    r"|(?:right |upper |lower |fore)arms?|arms|joints?|muscles?|achilles|sciatica?|rotator cuffs?|tendons?|ligaments?)"
)
_SEVERE: Final = re.compile(r"\bsevere (?:pains?|injur(?:y|ies))\b")
#: "Severe pain in my knee", "my shoulder has been in severe pain", "severe pain when I bend".
_SEVERE_BUT_TREATED: Final = re.compile(
    r"\bsevere (?:pains?|injur(?:y|ies)) (?:\w+ ){0,2}?(?:in|on|to|around|behind|under|at|near|from|with|down|through|across|along|between)"
    rf" (?:(?!left arm)\w+ ){{0,4}}?{_TREATED}\b"
    rf"|\b(?:my|his|her|the|both|right|left|lower|upper) {_TREATED} (?:\w+ ){{0,4}}?severe (?:pains?|injur(?:y|ies))\b"
    r"|\bsevere pains? (?:when|whenever|every time|each time|while|if) (?:i |im |he |she )?(?:try to |am |go to )?"
    r"(?:bend|lift|walk|run|sit|stand|climb|turn|twist|reach|squat|kneel|jump|throw|sleep|lie|drive|type|move|raise)\w*\b"
)
#: Beside severe pain, a reason not to wait for an appointment.
_CANT_WAIT: Final = re.compile(
    r"\b(?:just (?:now|fell|fallen|had|got|happened|hit|crashed|landed|slipped|broke|snapped|heard)|(?:seconds?|minutes?|moments?"
    r"|hours?) ago|sudden(?:ly)?|all of a sudden|numb\w*|deformed|crooked|snapped|bent the wrong|help me|please help|hurry"
    r"|(?:cant|cannot|can not|couldnt|unable to|not able to) (?:even )?(?:stand|walk|feel|get up|move(?! (?:my|his|her|the) (?:neck|shoulder|arm|knee|elbow|wrist|hip|ankle)))"
    r"|chest|stomach|belly|abdomen|abdominal|head|jaw|sweat\w*|dizzy|faint\w*|fever|vomit\w*|throwing up|pale|cold|pregnant|blood|bleed\w*)\b"
)
_CHEST_MUSCLE: Final = re.compile(
    r"\bchest muscles?\b|\bmuscles? (?:across|of|on) (?:my|the) chest\b|\b(?:pulled|strained|tore|torn) (?:a |my |some )?muscles? in my chest\b"
)
#: Beside sore chest muscles, a sign that it may be the heart or the lungs.
_MAY_BE_HEART: Final = re.compile(
    r"\b(?:arm|jaw|heart|sweat\w*|breath\w*|dizz\w*|faint\w*|nause\w*|sick|sudden(?:ly)?|crush\w*|squeez\w*|pressure|heavy|weight"
    r"|spread\w*|radiat\w*|numb\w*|clammy|pale|cold|vomit\w*|throwing up|(?:right )?now|help|hurry|worse|air|wheez\w*|cough\w*"
    r"|(?:pain|tightness|pain\w*) in my chest|chest (?:pains?|pressure|tightness|hurts))\b"
)


def is_emergency(text: str) -> bool:
    """Whether ``text`` describes someone who needs help right now."""
    plain = re.sub(r"['\N{RIGHT SINGLE QUOTATION MARK}]", "", text.lower())
    plain = re.sub(r"[^a-z0-9]+", " ", plain)
    if not _MAY_BE_HEART.search(plain):
        plain = _CHEST_MUSCLE.sub("muscles", plain)
    if _EMERGENCY.search(plain) is not None:
        return True
    if _CANT_WAIT.search(plain) is None:
        plain = _SEVERE_BUT_TREATED.sub(" ", plain)
    return _SEVERE.search(plain) is not None
