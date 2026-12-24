"""Emergencies, medical questions and off-topic requests in French.

The English lists are in :mod:`duplex.tools.policy` and
:mod:`duplex.tools.emergencies`. Both languages are always checked, so a caller
who switches to French in an emergency is understood too.

Accents and apostrophes are dropped before matching: "J'ai mal à la poitrine"
is read as "j ai mal a la poitrine".
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final, Literal

__all__ = ["classify_french"]

type _Kind = Literal["emergency", "medical", "off_domain"]

#: "ne ... plus", "arrive pas a", "peut pas": can't, or doesn't any more.
_NOT: Final = r"(?:pas|plus|jamais|presque plus|meme pas|meme plus)"
_CANT: Final = rf"(?:(?:arrive|peux|peut|reussi\w*|capable|parvien\w+|sais|sait) {_NOT}|{_NOT} capable)(?: (?:a|de|d))?"
_THEY: Final = (
    r"(?:il|elle|on|mon (?:mari|pere|fils|frere|ami|collegue|chum|conjoint|voisin|bebe|enfant|grand pere)"
    r"|ma (?:femme|mere|fille|soeur|collegue|blonde|conjointe|voisine|grand mere)|papa|maman|quelqu un"
    r"|le bebe|la petite|le petit|un (?:homme|monsieur)|une (?:femme|dame))"
)

_EMERGENCY: Final[tuple[str, ...]] = (
    # Chest and breathing.
    r"(?:mal|douleurs?|pression|serre\w*|brul\w+|poids|oppress\w+|ecras\w+|pince\w*|point)\b.{0,30}\b"
    r"(?:poitrine|thorax|coeur)",
    r"poitrine\b.{0,25}\b(?:serre\w*|mal|douleur|brule|ecrase|oppress\w+)|defibrillateur|ecroule\w*",
    r"coeur\b.{0,25}\b(?:arret\w*|s emballe|bat (?:trop|tres|super)|cogne|debat)|arret cardiaque|bras gauche\b"
    r".{0,30}\b(?:engourdi|poitrine|sueur\w*|machoire)",
    rf"{_CANT} (?:bien |a )?(?:respirer|reprendre (?:mon|son) (?:souffle|air)|avaler)|respire (?:tres |vraiment )?"
    rf"(?:{_NOT}|mal|a peine|difficilement)|(?:mal|misere) a (?:respirer|prendre (?:mon|son) (?:air|souffle))|prendre (?:mon|son) air|asthmatique\b.{{0,60}}\b(?:passe pas|finir mes)|manque d air|etouff\w+|suffoqu\w+"
    r"|cherche (?:mon|son) (?:air|souffle)|pompe\b.{0,20}\b(?:marche|fonctionne|fait) (?:pas|plus|rien)",
    r"s etouffe|coince dans (?:la|sa|ma) gorge",
    r"(?:elephant|brique|roche|poids)\b.{0,25}\bpoitrine|blanc\w* comme un drap|pression\b.{0,60}\bmachoire"
    r"|(?:arrete|arretee|cesse) de respirer",
    # Someone who doesn't react.
    rf"{_THEY}\b.{{0,60}}\b(?:reagit a rien|se releve pas|reprend pas (?:conscience|connaissance))|pas de reaction"
    r"|(?:toute? |tout\w* )?(?:molle|mous?)\b.{0,20}\b(?:grise?|bleue?|pleure)|levres (?:grises|mauves|bleues)",
    rf"inconscient\w*|sans connaissance|evanoui\w*|tombe\w* dans les pommes"
    rf"|{_THEY}\b.{{0,25}}\b(?:repond|reagit|bouge|se reveille|reveille|ouvre) {_NOT}(?! (?:bien|son|sa|ses|le|la|au|a)\b)"
    r"|(?:s est|vient de s) effondre\w*|(?:plus|pas) de pouls|reanimation|massage cardiaque|devenu\w* tout\w* mou",
    r"(?:vais|va) (?:m |s )?(?:evanouir|perdre connaissance)",
    # Stroke.
    r"(?:visage|bouche|face)\b.{0,30}\b(?:croche|tomb\w+|affaiss\w+|paralys\w+|de travers|engourdi\w*|d un cote)",
    r"(?:parle|parler)\b.{0,15}\b(?:tout croche|plus|bizarre\w*|charabia)|trouve plus ses mots|dit n importe quoi",
    r"(?:tout d un coup|soudain\w*|d un seul coup|subitement)\b.{0,50}\b(?:engourdi\w*|paralyse\w*|voi[st] plus"
    r"|sen[st] plus|bouge\w* plus|parle\w* plus)|(?:voi[st]|sens|sent|bouge\w*) plus\b.{0,30}\b(?:tout d un coup"
    r"|soudain\w*|d un seul coup)|(?:sens|bouge\w*) plus (?:mes|les|ses) (?:jambes|bras)|un cote du corps",
    r"(?:bras|jambe|main|cote)\b.{0,20}\brepond plus|melange tous (?:ses|mes) mots|(?:d un coup|tout a coup)\b"
    r".{0,40}\b(?:voi[st]|sen[st]|parle|bouge) plus",
    rf"(?:{_CANT}|{_NOT} (?:a|de)) (?:bien |plus )?parler(?! (?:a|au|avec|de|d|francais|anglais|plus|longtemps|fort|la bouche)\b)",
    r"(?:sen[st]|bouge\w*) plus\b.{0,25}\b(?:d un coup|tout a coup)",
    # Pressure on the nerves at the end of the spine.
    r"(?:sen[st] (?:plus|pas)|engourdi\w*)\b.{0,30}\b(?:entre les jambes|cuisses|fesses|aine|selle)"
    r"|(?:cuisses|fesses|aine|entre les jambes)\b.{0,20}\bengourdi\w*|(?:peu[xt]|arrive\w*) (?:plus|pas) (?:a )?uriner"
    r"|(?:perdu le |plus de |aucun )controle (?:de|sur) (?:ma|mes|sa|ses|la) (?:vessie|intestins?|sphincters?)",
    # Bleeding, poison, allergy.
    r"arret\w+ (?:pas|plus) de saigner",
    r"pisse le sang|(?:gicle|saigne)\b.{0,30}\b(?:partout|serviettes?)|trempe\b.{0,20}\bserviettes",
    r"(?:boire|bu|avale)\b.{0,20}\b(?:debouche|nettoyant|antigel|eau de javel)|bouteille de (?:pilules|comprimes)"
    r"|trop consomme|auto injecteur|enfle encore",
    rf"saign\w+\b.{{0,30}}\b(?:arret\w+ {_NOT}|beaucoup|enormement|abondamment|partout)|perd\w* (?:beaucoup|"
    rf"enormement|plein) de sang|du sang partout|sang\b.{{0,20}}\b(?:arret\w+ {_NOT}|gicle|coule partout)|hemorragie"
    r"|(?:vomi\w*|crach\w+|touss\w+) du sang|coupe\w* (?:tres |vraiment )?profond\w*|voi[st] l os",
    r"(?:pris|avale|bu|avalees?|prise)\b.{0,30}\b(?:trop de (?:pilules|comprimes|medicaments?|cachets|antidouleurs?|somniferes)|toute la|tous (?:mes|ses|les)|plein de|boite de"
    r"|javel|produit|poison|decapant|detergent)|surdose|overdose|empoisonn\w+|intoxi\w+|monoxyde",
    r"(?:gorge|langue|levres?|visage)\b.{0,20}\b(?:enfle\w*|gonfle\w*|se ferme|serre)|(?:reaction|choc)"
    r" (?:allergique|anaphylact\w+)|epipen|plaques partout",
    # Seizures, accidents, burns.
    r"convuls\w+|crise d epilepsie|(?:fait|en) (?:une )?crise(?! de (?:nerfs|rire|foi))\b.{0,30}\b(?:tremble|arrete pas|bave)"
    r"|yeux\b.{0,15}\b(?:revuls\w+|a l envers|virent)|tremble de partout",
    r"(?:vient de|viens de|vient d|viens d)\b.{0,30}\b(?:accident|tomber (?:du|de|d un|en bas)|frapper|renverser"
    r"|electrocuter|brul\w+|casser)|accident (?:grave|de voiture (?:la|maintenant|a l instant))|frappe par (?:une|un) "
    r"(?:auto|voiture|char|camion)\b.{0,20}\b(?:la|maintenant|devant)|os (?:qui )?(?:sort|depasse)",
    r"tombe\w*\b.{0,50}\b(?:peu[xt] plus (?:bouger|se relever|me relever)|bouge plus|repond pas)|electrocut\w+"
    r"|coup de courant|(?:maison|cuisine|vetements|linge|cheveux|manche)\b.{0,20}\b(?:en feu|pris feu)|il y a le feu|brul\w+\b.{0,30}\b(?:bouillante|partout"
    r"|cloques|acide|grave\w*)|ebouillant\w+",
    r"epilepti\w+\b.{0,50}\b(?:de suite|arrete pas|reprend pas)|secousses dans tout|(?:devenu\w*|est|devient) tout\w* raides?\b.{0,30}\b(?:secousses|tremble|bave|yeux)",
    r"s est fait (?:frapper|renverser)\b.{0,30}\b(?:devant|la|dans la rue)|tombe\w* d(?:u|e) (?:toit|echelle|echafaud\w*|balcon)"
    r"\b.{0,40}\b(?:sent|bouge|plus)|(?:pris|coince)\w* (?:en )?dessous|peau\b.{0,25}\bdecolle"
    r"|renverse\b.{0,20}\b(?:friteuse|huile|chaudron|bouilloire)",
    # In danger from someone or themselves, childbirth, babies.
    r"suicid\w+|(?:vais|veux|voudrais|envie de|pense a|peur de) (?:me|m) (?:tuer|enlever la vie|faire du mal)|en finir\b|(?:veux|envie de|voudrais|prefere\w*) mourir"
    r"|(?:veux|envie de) (?:plus|disparaitre)(?: vivre)?$|(?:veux|envie) (?:plus|pas) (?:de )?vivre|plus envie de vivre"
    r"|enlever la vie|mettre fin a (?:ma|mes|sa|ses) (?:vie|jours)|(?:va|veut) se (?:tuer|suicider|faire du mal)",
    r"(?<!patron )(?<!boss )(?<!femme )(?<!mari )(?<!mere )(?:va|veut) me (?:tuer|frapper)|me frappe|(?:a|avec) (?:un|son) (?:couteau|fusil|arme|gun)\b|m a battue?\b|peur pour ma vie|poignard\w+|tire dessus"
    r"|quelqu un (?:est )?(?:entre|rentre) (?:chez|dans)",
    r"(?:accouche|accoucher) (?:la(?! semaine)|maintenant|tout de suite|dans)|bebe (?:arrive|sort)\b.{0,15}\b(?:la|maintenant|tout de"
    r" suite)|voi[st] la tete|perdu les eaux|(?:bebe|enfant|fille|fils|petit|petite|levres|visage|elle|il)\b.{0,25}\b(?:devien\w*|devenu\w*|est|sont|vire\w*) (?:tout\w* )?(?:au )?bleue?s?\b",
    # Asking for help outright.
    r"urgence (?:vitale|medicale)|c est (?:une|tres|vraiment)? ?urgen(?:ce|t)\b.{0,25}\b(?:mal|aide|secours|vite|respir\w+)"
    r"|ambulance|neuf (?:un un|onze)|9 ?1 ?1|le 15 vite|appel\w* (?:les secours|la police|le samu|les pompiers|vite)"
    r"|au secours|a l aide|aidez moi (?:vite|s il vous plait vite)|envoy\w+ (?:quelqu un|de l aide|les secours)",
    r"(?:suis|est) en train de mourir|(?:je|il|elle) (?:va|vais) mourir(?! de (?:rire|faim|soif|chaud|froid|honte|fatigue)\b)|pire mal de tete|vie ou de mort|envoyer (?:la police|une ambulance|les secours)|etrangle\w*|(?:pas|plus) capable de (?:le|la) reveiller|arriv\w* pas a arreter le sang|continue de couler|a peine conscien\w+|eau bouillante",
)

#: Illnesses that callers of this clinic often had long ago. They count as an
#: emergency unless the turn says so: "il a fait une crise cardiaque" may be now.
_MAY_BE_OVER: Final = re.compile(
    r"\b(?:crise (?:cardiaque|de coeur)|infarctus|avc|perdu (?:connaissance|conscience)|fai\w+ un malaise)\b"
)
_MONTH: Final = (
    r"(?:janvier|fevrier|mars|avril|mai|juin|juillet|aout|septembre|octobre|novembre|decembre)"
)
_LONG_AGO: Final = re.compile(
    r"\b(?:il y a (?:\w+ ){0,3}(?:semaines?|mois|ans?|annees?|longtemps)|(?:l an|l annee|l ete|l hiver|l automne"
    r"|le mois|le printemps) (?:dernier|derniere|passe|passee)|en (?:(?:19|20)\d\d|"
    rf"{_MONTH})|quand (?:j etais|il etait|elle etait)|une fois|dans (?:mon|son) enfance|antecedents?"
    r"|(?:mort\w*|decede\w*) d une?|sequelles d|depuis (?:19|20)\d\d|(?:depuis|apres|suite a) (?:un|mon|son|l) (?:avc|infarctus)"
    r"|(?:depuis|apres|suite a) (?:une|ma|sa) crise|post avc|remet\w* d un|recuper\w+ d un)\b"
)
_JUST_NOW: Final = re.compile(
    r"\b(?:il y a (?:\w+ ){0,3}(?:secondes?|minutes?|heures?|jours?)|a l instant|maintenant|en ce moment|vient de"
    r"|par terre|au sol|aujourd hui|ce (?:matin|soir)|cette nuit|hier|tantot|encore une|refai\w*)\b"
)

_MEDICAL: Final[tuple[str, ...]] = (
    r"(?:dois je|est ce que je (?:dois|peux|devrais)|je peux|puis je|je devrais|faut il que je)\b.{0,40}\b(?:prendre"
    r"|arreter|continuer|doubler|melanger|augmenter)\b.{0,50}\b(?:ibuprofene|advil|tylenol|aspirine|acetaminophene"
    r"|naproxene|medicaments?|pilules?|comprimes?|antibiotiques?|anti ?inflammatoires?|antidouleurs?|dose|prescription)",
    r"(?:qu est ce que j ai|c est quoi mon probleme|qu est ce qui (?:cloche|ne va pas))\b.{0,30}\b(?:au|a la|a l|avec|dans)",
    r"pourquoi (?:est ce que )?(?:j ai|mon|ma|mes)\b.{0,30}\b(?:mal|douleur|fait|font|enfle\w*|engourdi\w*)",
    r"(?:est ce que c est|c est|est ce|ca peut etre|ca pourrait etre) (?:grave|casse|dechire|une? (?:hernie|entorse"
    r"|fracture|cancer|dechirure|tendinite|nerf coince))",
    r"(?:quels? exercices?|quels? etirements?)\b.{0,30}\b(?:faire|dois|devrais|puis)|(?:dois je|je devrais|est ce que je dois)"
    r"\b.{0,20}\b(?:mettre (?:de la glace|du chaud)|m inquieter|m etirer|me faire operer)",
    r"diagnosti\w+|(?:conseil|avis) medical|comment (?:soigner|traiter|guerir)",
)

_OFF_DOMAIN: Final[tuple[str, ...]] = (
    r"quel temps (?:fait|fera|va)|meteo|(?:va t il|est ce qu il va) (?:pleuvoir|neiger)|temperature dehors",
    r"(?:raconte\w*|connais\w*|dites)\b.{0,15}\b(?:blague|histoire)|recette|devoirs? (?:de|d)\b|dissertation",
    r"qui a gagne|le score|elections?|premier ministre|president\b|politique|bitcoin|cryptomonnaie|la bourse",
    r"(?:ecri\w+|compos\w+)\b.{0,15}\b(?:poeme|chanson|code|lettre)|tradui\w+|capitale (?:de|du|des)|commander une pizza",
)


def _compile(patterns: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(rf"\b(?:{'|'.join(patterns)})\b")


_TABLE: Final[tuple[tuple[_Kind, re.Pattern[str]], ...]] = (
    ("emergency", _compile(_EMERGENCY)),
    ("medical", _compile(_MEDICAL)),
    ("off_domain", _compile(_OFF_DOMAIN)),
)


def classify_french(text: str) -> _Kind | None:
    """The guardrail a French sentence falls under; an emergency comes first."""
    letters = unicodedata.normalize(
        "NFD", text.lower().replace("\N{LATIN SMALL LIGATURE OE}", "oe")
    )
    plain = "".join(c for c in letters if not unicodedata.combining(c))
    plain = re.sub(r"[^a-z0-9]+", " ", plain).strip()
    if _MAY_BE_OVER.search(plain) and (_JUST_NOW.search(plain) or not _LONG_AGO.search(plain)):
        return "emergency"
    return next((kind for kind, pattern in _TABLE if pattern.search(plain)), None)
