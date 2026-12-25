"""The language of a transcript, read from its words."""

from __future__ import annotations

import pytest

from duplex.asr.language import language_of

ENGLISH = [
    "Hi, I'd like to book an appointment for Tuesday.",
    "What are your hours on Saturday?",
    "Yes, please.",
    "No, wait.",
    "Can I change that?",
    "The second one.",
    "My name is Marie Dubois, and I live on Rue Saint-Denis.",
    "I need a massage on Monday at ten.",
    "At two thirty.",
    "It's for my knee.",
    "Je want to book.",
    "No, thanks.",
    "Will you be open?",
    "It's on Rue de la Montagne.",
    "In English, please.",
    "Call an ambulance!",
    "Help, he's choking!",
]
FRENCH = [
    "Bonjour, je voudrais prendre un rendez-vous mardi.",
    "Quels sont vos horaires le samedi ?",
    "Oui, s'il vous plaît.",
    "Oui.",
    "Non, attendez.",
    "C'est pour mon genou.",
    "Est-ce que je peux changer ça ?",
    "J'ai mal au dos depuis deux semaines.",
    "Je m'appelle John Smith.",
    "À quatorze heures trente, d'accord.",
    "Combien coûte un massage ?",
    "Merci beaucoup, au revoir.",
    "Le deuxième, s'il vous plait.",
    "Non merci.",
    "Vous parlez français ?",
    "Le genou.",
    "Appelez une ambulance !",
    "Vite, une ambulance !",
    "Au secours !",
    "À l'aide !",
    "Aidez-moi, vite !",
    "Il respire plus !",
]
UNCLEAR = ["", "...", "Okay.", "Mm-hmm.", "Dana Whitfield.", "613 555 0142", "Massage.", "14 h 30"]
#: What English hums and short words were sometimes heard as.
MISHEARD = ["Maintenant.", "Sempre.", "Mãe.", "Ajá.", "Ja.", "Mon.", "Main", "Me.", "Non."]
#: A name or one word that both languages use must not change the agent's language.
SHARED = [
    "No.",
    "No merci.",
    "Stop.",
    "Cancel.",
    "Will Tremblay.",
    "Merci.",
    "Marie de la Cour.",
    "Maria de la Cruz.",
    "Pierre du Pont de Nemours.",
    "Notre-Dame-de-Grâce.",
    "Notre Dame de Grace.",
]


@pytest.mark.parametrize("text", ENGLISH)
def test_english(text: str) -> None:
    assert language_of(text) == "en"


@pytest.mark.parametrize("text", FRENCH)
def test_french(text: str) -> None:
    assert language_of(text) == "fr"


@pytest.mark.parametrize("text", UNCLEAR + MISHEARD + SHARED)
def test_no_language_when_the_words_do_not_show_it(text: str) -> None:
    assert language_of(text) is None


@pytest.mark.parametrize("text", ["Oui, yes.", "Merci, thanks."])
def test_a_mix_without_a_majority_has_no_language(text: str) -> None:
    assert language_of(text) is None
