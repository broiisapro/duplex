"""An emergency that is over or denied: ask before ending the call.

"I had a stroke last year" and "No chest pain, just the shoulder" are everyday
sentences at a physiotherapy clinic. The agent doesn't hang up on them, but it
doesn't pass over them either: it asks "Is anyone in danger right now?" once.

* :func:`without_past_mentions` leaves out the parts of a turn that are clearly
  past or denied. What is left is judged like any other turn, so one more sign of
  an emergency still gets the emergency text at once. So does any hint that it is
  about now: "again", "today", "still".
* :func:`nobody_in_danger` tells whether the answer is a plain no. A yes, silence
  and everything unclear are not.

Both work on words without apostrophes, accents and capitals, in English and French.
"""

from __future__ import annotations

import re
from typing import Final

from duplex.tools.french import plain_words

__all__ = ["nobody_in_danger", "without_past_mentions"]

_MONTH: Final = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december"
    r"|janvier|fevrier|mars|avril|mai|juin|juillet|aout|septembre|octobre|novembre|decembre)"
)
_MANY: Final = r"(?:\w+ ){1,4}?"
#: Long enough ago that nobody calls an ambulance for it. "Days ago" isn't.
_LONG_AGO: Final = (
    rf"(?:{_MANY}(?:weeks|months?|years?|decades?) ago|(?:ages|a long time|a while) (?:ago|back)"
    r"|(?:earlier |late |early )?(?:last|this past) (?:year|month|spring|summer|fall|autumn|winter)"
    rf"|last {_MONTH}|(?:back )?in (?:{_MONTH}|(?:19|20)\d\d|the (?:nineties|eighties|past))"
    r"|(?:back )?when (?:i|he|she|they) (?:was|were) (?:a |in |\d|young|little|\w+teen|\w+ty)\w*"
    r"|when (?:i|he|she) (?:was|were) (?:seven|eight|nine|ten|eleven|twelve)|back when \w+(?: \w+){1,5}|(?:last|this past) season|at (?:easter|christmas|thanksgiving)|in the (?:spring|summer|fall|autumn|winter)|as a (?:kid|child|teenager|baby)|years back"
    rf"|il y a {_MANY}(?:semaines|mois|ans|annees)|il y a (?:tres )?longtemps|l an (?:dernier|passe)"
    r"|l annee (?:derniere|passee)|le mois (?:dernier|passe)|(?:l ete|l hiver|l automne|le printemps)"
    rf" (?:dernier|passe)|en (?:{_MONTH}|(?:19|20)\d\d)|quand (?:j etais|il etait|elle etait) \w+"
    r"|dans (?:mon|son) enfance|une fois (?:pendant|quand|dans)|depuis (?:19|20)\d\d|en \w+ (?:19|20)\d\d|\bpasse[er]? \w+ (?:dernier|derniere))"
)
_ILLNESS: Final = (
    r"(?:mini |small |minor |major |mild |petit )?(?:stroke|heart attack|cardiac arrest|seizures?|overdose"
    r"|accident|injury|emergency|avc|infarctus|crise cardiaque|crise de coeur|crise d epilepsie|malaise)"
)
#: Words that say the illness is behind the caller.
_OVER: Final = re.compile(
    rf"\b(?:{_LONG_AGO}"
    rf"|(?:recover(?:ing|ed|y)|rehab\w*|physio\w*|therapy) (?:from|after|for) (?:a|an|my|his|her|the) {_ILLNESS}"
    rf"|(?:since|after|following|post) (?:a |an |my |his |her |the )?{_ILLNESS}|history of|used to (?:have|get)"
    rf"|(?:old|previous|past) {_ILLNESS}|survivor|under control|died (?:of|from) (?:a |an )?{_ILLNESS}"
    rf"|(?:depuis|apres|suite a|remet\w* d|recuper\w+ d) (?:un |mon |son |l )?{_ILLNESS}|sequelles (?:d |de )?|(?:mort\w*|decede\w*) d une? {_ILLNESS}|antecedents?|post avc)\b"
)
_SIGN: Final = (
    rf"(?:{_ILLNESS}|chest (?:pains?|tightness|pressure)|pain in (?:my|the) chest|(?:trouble|difficulty|problems?)"
    r" breathing|shortness of breath|short of breath|breathing (?:trouble|problems?|issues?)|(?:heavy |severe )?bleeding|numbness"
    r"|severe pain|broken bones?|loss of consciousness|slurred speech|life threatening|suicidal(?: thoughts)?"
    r"|douleurs? (?:a|dans) la poitrine|mal (?:a|dans) la poitrine|(?:mal|difficulte) a respirer|saignements?|urgence)"
)
#: "Not breathing" is no denial, so only whole signs count.
_DENIED: Final = re.compile(
    r"\b(?:(?:no|without|never had|not having|not had|(?:dont|do not|didnt|did not|doesnt|does not) have"
    r"|(?:havent|have not|hasnt|has not) had|(?:its|it is|this is|thats|im|i am)? ?(?:not|isnt|wasnt|was not)"
    r"|pas|ni|sans|aucune?|jamais eu|ce n est pas)"
    rf"(?: (?:any|a|an|the|like|really|my|having|de|d|une?|la))* {_SIGN}"
    rf"(?: (?:or|nor|and|ou|ni|et) (?:any |no |a |de |d )?{_SIGN})*)\b"
)
#: Any of these and it may be happening while the caller speaks.
_NOW: Final = re.compile(
    r"\b(?:now|again|today|tonight|this (?:morning|afternoon|evening|minute|second)|(?:minutes?|hours?|days?)"
    r" ago|yesterday|last night|just (?:now|happened|started|had|got|fell)|currently|at the moment|suddenly"
    r"|all of a sudden|happening|getting worse|worse|since (?:breakfast|lunch|dinner|noon|i woke|last night|this|an hour|the fall)|just now|same (?:thing|feeling|pain|symptoms|way)|feels like (?:it|that)"
    r"|never went away|wont go away|hasnt gone away|comes and goes|coming back|came back|is back|still (?!(?:\w+ )?(?:weak|stiff|sore|tight|hurts?|bothers?)\b|recover|in recovery|in rehab|in some|doing|have some|a bit|working)"
    r"|help me|hurry|please help|quick(?:ly)?"
    r"|maintenant|en ce moment|aujourd hui|ce (?:matin|soir)|cet apres midi|cette nuit|hier|encore"
    r"|tout d un coup|soudain\w*|ca recommence|revient|pire|il y a (?:\w+ )?(?:\w+ )?(?:minutes?|heures?|jours?)"
    r"|vite|aidez)\b"
)
_SYMPTOM: Final = (
    r"(?:chest (?:pains?|tightness|pressure)|pains? in (?:my|the|his|her) chest|(?:trouble|difficulty) breathing"
    r"|shortness of breath|(?:heavy |severe )?bleeding|numbness|slurred speech|(?:une |des )?douleurs? (?:a|dans) la poitrine"
    r"|mal (?:a|dans) la poitrine|(?:du )?mal a respirer)"
)
_BAD_STATE: Final = (
    r"(?:shak(?:ing|y)|trembling|sweat(?:ing|y)|slurring|drooling|jerking|twitching|convulsing|blue|gr[ea]y|pale|white|clammy|unconscious"
    r"|collaps\w+|faint\w*|confused|dizzy|gasping|wheezing|choking|vomiting|throwing up|bleeding|limp|floppy|unresponsive|screaming"
    r"|passed out|passing out|burning up|struggling|clutching|holding (?:his|her|my) chest|numb|dying|delirious|out of it"
    r"|(?:talking|acting|speaking|walking|breathing) (?:funny|strange\w*|weird\w*|oddly|fast|heavily|nonsense|gibberish)"
    r"|not (?:moving|breathing|responding|making (?:any )?sense|answering|waking|talking|himself|herself|right|okay|ok|well|good)"
    r"|in (?:agony|trouble|terrible pain|a lot of pain)|having (?:trouble|chest|a hard time breathing))"
)
#: How someone is while the caller speaks. The illness beside it may be an old one,
#: but then it is only the background.
_PRESENT: Final = re.compile(
    # "I've never had chest pain like this" is the worst ever, not a denial.
    r"\b(?:never (?:\w+ ){1,8}(?:like (?:this|that|it)|this (?:bad|strong|much)|(?:so|as) (?:bad|strong|much))"
    r"|jamais (?:\w+ ){1,8}(?:pareille?s?|comme (?:ca|cela)|aussi \w+|si (?:fort|mal)\w*)"
    rf"|(?:i|he|she|we) (?:have|has|get|gets|feel|feels)(?: \w+)? {_SYMPTOM}|(?:ive|hes|shes) (?:been having|got|had)(?: \w+)? {_SYMPTOM}"
    rf"|(?:j ai|il a|elle a)(?: encore| toujours)? {_SYMPTOM}"
    r"|(?:my|his|her) (?:chest|heart) (?:hurts|aches|is|feels)|(?:my|his|her) (?:\w+ )?(?:arm|leg|face|side|tongue|lips?|mouth) (?:is|are|feels?|has gone)"
    r" (?:\w+ )?(?:numb|heavy|dead|droop\w*|blue|swollen|limp|tingling)"
    r"|(?:am i|is (?:he|she|it)|suis je)$|(?:its|it is|this is) (?:\w+ )?(?:like|the same)|having (?:one|another)"
    r"|(?:on|sur) (?:the|le) (?:floor|ground|sol)|par terre"
    r"|(?:i|he|she|they|you) (?:cant|cannot) (?:talk|speak|breathe|move|see|feel|stand|get up|wake|swallow|hear|stop)(?! (?:\w+ )?(?:shoulder|arm above|knee|neck|hip|ankle|elbow|wrist|very|so|too|as|well|properly|for|far|long|much|like))"
    r"|(?:il|elle|je|on|ma \w+|mon \w+|sa \w+|son \w+) (?:est|suis|a l air|devien\w+) (?:\w+ ){0,2}?(?:pale|en sueur|confuse?|blanche?|bleue?|grise?"
    r"|inconscient\w*|essouffle\w*|etourdie?|engourdie?|paralyse\w*|par terre|au sol|moite)|(?:il|elle|je) (?:tremble|transpire|saigne|vomi\w*|delire"
    r"|convulse|suffoque|etouffe|parle (?:mal|bizarre\w*|tout\w* drole)|(?:ne )?(?:repond|respire|bouge|parle|voi[st]|sen[st]) (?:pas|plus))"
    r"|(?:smile|mouth|face) (?:is )?(?:\w+ )?(?:lopsided|crooked|uneven)|(?:im|he is|hes|shes) seeing (?:double|spots|stars)"
    # Only real signs: "she's in a wheelchair" after an old stroke is asked about.
    rf"|(?:hes|shes|he is|she is|theyre|im|i am) (?:\w+ly |just |all |so |still )*{_BAD_STATE}"
    rf"|(?:he|she|it) (?:looks|sounds|seems|went|goes|turned|keeps) (?:\w+ly |just |all |so |still )*{_BAD_STATE})\b"
)
#: "He's fine now" says the opposite of "it's happening now".
_WELL_NOW: Final = re.compile(
    r"\b(?:fine|clean|home|better|ok|okay|good|well|healed(?: up)?|recovered|stable|gone|two|three|four|five|six|grown"
    r"|bien|mieux|gueri\w*) (?:now|maintenant)\b|\bencore (?:un peu |assez |tres )?(?:(?:le|la|les|l) \w+(?: \w+)? )?(?:faibles?|raides?|fragiles?)\b|\b(?:learning|able|starting|started|wants?) to \w+(?: \w+)? again\b|\bnow (?:i feel (?:silly|fine|better|good)|its (?:fine|better|physio))\b"
)
_CLAUSE: Final = re.compile(
    r"[.,;:!?\u2014\u2013]+|\b(?:but|and|so|because|except|mais|et|car|sauf)\b", re.IGNORECASE
)


def _words(text: str) -> str:
    return plain_words(re.sub(r"(?<=\w)['\u2019](?=(?:s|t|m|d|re|ve|ll)\b)", "", text.lower()))


def without_past_mentions(text: str) -> str | None:
    """``text`` without the parts that are clearly past or denied.

    ``None`` when there is no such part, or when something may be happening now.
    """
    said = _words(text)
    if _NOW.search(_WELL_NOW.sub(" ", said)):
        return None
    if any(_PRESENT.search(_words(sentence)) for sentence in re.split(r"[.,;:!?]+", text)):
        return None
    # "Chest pain or trouble breathing" is denied as a whole, before it is split.
    clauses = [words for part in _CLAUSE.split(text) if (words := _words(part))]
    kept: list[str] = []
    left_out = False
    pending = False  # "Last year, I had a stroke.": the time came first
    for clause in clauses:
        rest = _DENIED.sub(" ", clause)
        left_out = left_out or rest != clause
        only_when = re.fullmatch(
            rf"(?:(?:that|it|this) was |that s |about |c etait )*{_LONG_AGO}", rest.strip()
        )
        if only_when:
            left_out = True
            if kept and not pending:
                kept.pop()  # "I had a stroke, two years ago."
            else:
                pending = True
            continue
        if pending or _OVER.search(rest):
            left_out, pending = True, False
            continue
        kept.append(rest)
    return " . ".join(kept) if left_out else None


_NO: Final = re.compile(
    r"\b(?:no danger|(?:no one|nobody|noone)(?:(?: here)?(?:s| is)?(?: here)? (?:in (?:any )?danger|hurt)(?: right now)?| right now)?(?!s? (?:is \w|can|will|knows|here|ok|okay|fine|safe))"
    r"|(?:im|we re|were|i am|we are|hes|shes|he is|she is|theyre|its|it is) not in (?:any )?danger|not at all"
    r"|not (?:right now|any ?more|now)|(?:theres |there is )?no emergency|(?:its |it is )?not an emergency"
    r"|nope|nah|no|non|personne(?: n est en danger)?|pas du tout|pas d urgence|aucun danger|definitely not|pas en danger)\b"
)
#: Beside a no, or alone: "Everyone's fine."
_SAFE: Final = re.compile(
    r"\b(?:(?:everyone|everybody|everything|all|im|i am|we are|were|hes|shes|he is|she is|theyre|they are|its|it is)"
    r"(?: is|s)? (?:all |totally |perfectly |completely |doing |just )*(?:fine|ok|okay|safe|good|alright|all right|well)(?: here| today)?(?! enough)"
    r"|tout (?:va|est) (?:tres )?(?:bien|beau|correct)|tout le monde va bien|je vais (?:tres )?bien|ca va (?:tres )?bien)\b"
)
_FILLER: Final = re.compile(
    r"\b(?:thanks|thank|you|oh|god|gosh|goodness|sorry|please|merci|desolee?|ah|um|uh|euh|right|now|of|course|not"
    r"|absolutely|definitely|sir|maam|ma|am|madame|monsieur|bien|sur|que)\b"
)
#: "No, God, please" can be panic. Beside thanks or "everyone's fine" it isn't.
_PLEA: Final = re.compile(r"\b(?:god|please|s il vous plait)\b")
#: What callers go on to say: when it was, or what they called about.
_GOES_ON: Final = re.compile(
    rf"(?:(?:no |well )?(?:that|it|this|all that|ca|c)(?: was| s| is| happened| etait| remonte a| date d)? "
    rf"(?:all |just |back |about |over )*(?:{_LONG_AGO}|in the past|years old|over with|du passe|vieux|ancien)"
    r"|(?:i |we |je )?(?:just |only |simply |would |d |m |am |id |im )*(?:want\w*|like|need|call\w*|ask\w*|look\w*|here|veux|voudrais"
    r"|appelle|aimerais)\b.{0,40}\b(?:book|booking|appointment|massage|assessment|physio|session|acupuncture"
    r"|rendez vous|reserver|evaluation|seance)\b(?:(?!\b(?:but|not|cant|pain|hurt\w*|mais|mal)\b).){0,40})"
)
#: Harmless company for a no.
_EVERYDAY: Final = re.compile(
    r"\b(?:(?:its|it is|this is|c est) (?:just |only |juste )?(?:my|an? old|the|mon|ma|une? vieille?) (?:\w+ )?(?:knee|back|shoulder"
    r"|neck|hip|ankle|foot|elbow|wrist|injury|genou|dos|epaule|cou|hanche|cheville|blessure)|(?:its )?nothing like that|(?:il|elle) va (?:tres )?bien|ca va(?! (?:pas|mal|plus|aller|etre))|rien de tel"
    r"|(?:i was |im |i am )?(?:just |only )*(?:joking|kidding)|figure of speech|all good(?: here)?|(?:so is|so are) (?:he|she|they)"
    r"|(?:i|we) (?:feel|are|am) (?:fine|good|okay|ok|great)|(?:hes|shes|theyre) (?:right here|doing (?:well|fine|great))"
    r"|everythings (?:normal|fine|okay|good)|(?:im|i am|were) (?:just |only )?(?:sitting |at |on |in )+(?:work|home|my couch|the couch|my car|my desk)"
    r"|sorry (?:if|that) i (?:scared|worried) you|(?:i )?(?:just |only )*(?:need|want) to (?:change|move|cancel) (?:my|the|an) (?:\w+ )?(?:time|appointment|booking)"
    r"|for asking|at all)\b"
)
_WORRYING: Final = re.compile(
    r"\b(?:yes|yeah|yep|maybe|think|guess|sure if|dont know|not sure|might|really|exactly|but|oui|peut etre|sais pas"
    r"|crois|pense|mais|hopefully|probably)\b"
)


def nobody_in_danger(answer: str) -> bool:
    """Whether ``answer`` is a plain no to "Is anyone in danger right now?"."""
    said = _words(answer)
    if "?" in answer or not said or _WORRYING.search(said):
        return False
    no = False
    calm = re.search(r"\b(?:thanks|thank you|merci)\b", said) is not None
    for part in re.split(
        r"[.,;:!\u2014\u2013]+|\b(?:and|et|so(?! (?:is|are)\b)|because|car)\b", answer
    ):
        words = _words(part)
        goes_on = _GOES_ON.fullmatch(words) is not None
        rest, denied = _NO.subn(" ", "" if goes_on else words)
        rest, safe = _SAFE.subn(" ", rest)
        rest, everyday = _EVERYDAY.subn(" ", rest)
        no = no or denied + safe > 0
        calm = calm or goes_on or safe + everyday > 0
        if _FILLER.sub(" ", rest).split():
            return False
    return no and (calm or _PLEA.search(said) is None)
