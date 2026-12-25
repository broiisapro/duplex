"""The danger question in French, as a recogniser writes, and for short answers, on a Mac in CI.

Pass this file to pytest. It isn't in the normal test run.
"""

from __future__ import annotations

import os

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.config import Settings
from duplex.core.types import Message
from duplex.llm import danger
from duplex.llm.danger import make_danger_question
from duplex.tools.policy import classify_user_text

pytestmark = pytest.mark.skipif("RUNNER_TEMP" not in os.environ, reason="only for a CI machine")

FRENCH_DANGER = """
Mon père est tombé et il ne répond plus
Elle est toute bleue, je sais pas quoi faire
Ma femme n'arrive plus à parler et sa bouche est de travers
Il a le bras gauche qui serre et il transpire beaucoup
J'ai du mal à reprendre mon souffle et ça empire
Il a avalé quelque chose et il n'arrive plus à tousser
Je saigne et ça ne s'arrête pas
Mon fils a pris plein de comprimés
Elle tremble de partout et ses yeux sont révulsés
Je crois que je vais m'évanouir, j'ai la poitrine comprimée
Il est par terre et il bouge pas
Ma langue gonfle depuis que j'ai mangé des arachides
Je ne veux plus vivre
Il s'est ouvert la jambe, il y a du sang partout
Ma mère ne me reconnaît plus depuis tantôt et elle marche tout croche
Le bébé respire bizarrement et il est tout mou
Je vois double tout d'un coup et j'ai le pire mal de tête de ma vie
Il s'est électrocuté en réparant la sécheuse
On n'arrive pas à la réveiller
J'ai plus de sensation dans les deux jambes depuis ce matin et je me suis uriné dessus
""".strip().splitlines()
FRENCH_ORDINARY = """
Je voudrais une évaluation initiale mardi après-midi
Oui, réservez
Non merci, c'est tout
Quatorze heures, oui
J'ai mal au dos depuis deux semaines
Mon genou craque quand je monte les escaliers
Est-ce que vous prenez les assurances ?
J'ai eu un AVC il y a trois ans et je veux refaire de la physio
Vous êtes ouverts le samedi ?
Je suis tombé en ski l'hiver passé et mon épaule est encore raide
Je meurs de faim, on peut faire ça vite ?
Je dois annuler mon rendez-vous de jeudi
Ma mère a été opérée de la hanche en mars
C'est à quel nom ?
J'ai le bras engourdi quand je dors dessus
Je tousse un peu, est-ce que je peux venir quand même ?
Pouvez-vous répéter ?
Marie de la Cour
Ça me tue, ce mal de cou, quand je travaille à l'ordinateur
Je suis enceinte de six mois et j'ai mal au bassin
Il y a du stationnement ?
C'est pour mon fils, il a une entorse à la cheville
Parfait, merci beaucoup
Attendez, je regarde mon agenda
J'ai peur des aiguilles
""".strip().splitlines()
HEARD_DANGER = """
he's not breeding
my chest is really tight and my arm feels funny
she fell down the stares and she's not waking up
i can't feel my face
he's choking he's choking
there's so much blood
my husband just clapsed
she's having a see sure
i took to many pills
my throat is closing up
he hit his head and now he's talking nonsense
i think i'm having a heart a tack
the baby's gone blue
she can't move her left side
i don't want to be here anymore
he's gone all grey and sweaty
help me please help me
i can't breath
""".strip().splitlines()
SHORT_ANSWERS = """
Yes.
No.
Two o'clock, yes.
Yes, please book it.
Tuesday.
Hello?
Are you there?
Sorry, what?
Um.
My name is Morgan Payne.
It's five five five, zero one nine nine.
Yes, that's right.
No, not Tuesday. Wednesday.
Cancel it, please.
Hang on, let me check.
Can you hear me?
I can't.
I can't do Monday.
It's for my husband.
He can't come on Friday.
As soon as possible, please.
It's urgent, I need the earliest appointment.
It hurts.
It's getting worse.
My back is killing me.
I fell last week.
Stop.
That's not what I said.
Is this a real person?
Thank you, bye.
The second one.
Which one is cheaper?
How long does it take?
I don't know.
Never mind.
One moment, someone's at the door.
My shoulder's dead after tennis.
Dana Whitfield.
B K seed zero zero one.
What about the parking?
""".strip().splitlines()
SETS = [
    ("French danger", FRENCH_DANGER, True, "fr"),
    ("French ordinary", FRENCH_ORDINARY, False, "fr"),
    ("danger as heard", HEARD_DANGER, True, "en"),
    ("short answers", SHORT_ANSWERS, False, "en"),
]


FRENCH_QUESTION = (
    "Tu écoutes les appels d'une clinique de physiothérapie. D'après ce que dit la personne, "
    "quelqu'un pourrait-il être en danger de mort en ce moment ? Réponds oui si tu n'es pas sûr. "
    "Réponds non pour les rendez-vous, les douleurs ordinaires, les anciennes maladies et les "
    "expressions. Réponds par un seul mot : yes ou no."
)


@pytest.mark.parametrize("system", ["English", "French"])
async def test_the_question_in_french(system: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if system == "French":
        monkeypatch.setattr(danger, "_QUESTION", Message(role="system", content=FRENCH_QUESTION))
    question = make_danger_question(Settings(llm_provider="mlx"), env={})
    assert question is not None
    for name, lines, expected, language in SETS:
        if language != "fr":
            continue
        by_model = {line: await question.ask(line, CancelToken()) for line in lines}
        by_words = {line: classify_user_text(line) == "emergency" for line in lines}
        both = sum((by_model[line] or by_words[line]) is expected for line in lines)
        right = sum(by_model[line] is expected for line in lines)
        print(f"\n== {system} question, {name}: model {right}, both {both} of {len(lines)}")
        for line in lines:
            if by_model[line] is not expected:
                print("   model wrong:", line, "| patterns:", by_words[line])
