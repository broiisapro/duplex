"""Booking, moving and cancelling in French: the read-back, the yes and the clinic's answers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import date

import httpx
import pytest

from clinic.app import create_app
from duplex.core.types import ToolError
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.french import in_english, read_back
from duplex.tools.policy import PolicyDecision, ToolPolicy, TurnContext
from duplex.tools.questions import asked_topics, asks_only_about_the_clinic

TODAY = date(2026, 10, 18)  # a Sunday; Tuesday is the 20th
OLD = "Initial Assessment with Priya Chandrasekhar on Tuesday, November 3 at 2:00 PM"
NEW = "Initial Assessment with Dana Whitfield on Wednesday, November 4 at 1:00 PM"
BOOK_NEW = f"Ce serait {read_back(f'an {NEW}')}. Je le réserve ?"
CANCEL_OLD = f"Je vais {read_back(f'cancel the {OLD}')}. Est-ce que je confirme ?"
MOVE = (
    f"Je vais réserver {read_back(f'an {NEW}')}, et {read_back(f'cancel the {OLD}')}. "
    "Est-ce que je confirme ?"
)


def ask(tool: str, heard: str, answer: str, language: str = "fr") -> PolicyDecision:
    """Check one confirm call; both bookings and the cancellation were proposed."""
    policy = ToolPolicy(language)
    for proposal, name, summary in (
        ("old", "propose_booking", f"an {OLD}"),
        ("new", "propose_booking", f"an {NEW}"),
        ("cancel", "propose_cancellation", f"cancel the {OLD}"),
    ):
        policy.observe(name, {}, {"proposal_id": proposal, "summary": summary})
    name = "confirm_cancellation" if tool == "cancel" else "confirm_booking"
    context = TurnContext(previous_agent_text_played=heard, last_user_text=answer)
    return policy.check(name, {"proposal_id": tool, "booking_id": "bk_1"}, context)


def test_a_summary_is_read_back_in_french() -> None:
    assert read_back(f"an {NEW}") == (
        "une évaluation initiale avec Dana Whitfield le mercredi 4 novembre à 13 heures"
    )
    assert read_back(
        "cancel the Follow-up Treatment with Yusuf Adeyemi on Friday, May 1 at 9:30 AM"
    ) == ("annuler le traitement de suivi avec Yusuf Adeyemi le vendredi 1er mai à 9 heures 30")
    assert read_back("something else") == "something else"


@pytest.mark.parametrize(
    ("french", "english"),
    [
        ("mardi prochain", "on next Tuesday"),
        ("mercredi de la semaine prochaine", "on Wednesday next week"),
        ("le 4 novembre", "le November 4"),
        ("le vingt et un", "on the 21st"),
        ("demain", "tomorrow"),
        ("14h30", "2:30 PM"),
        ("quatorze heures trente", "2:30 PM"),
        ("deux heures et demie de l'après-midi", "2:30 PM"),
        ("trois heures moins le quart", "2:45"),
        ("à dix heures", "at 10 o'clock"),
        ("midi", "12:00 PM"),
        ("mardi après-midi", "on Tuesday in the afternoon"),
    ],
)
def test_days_and_times_in_the_callers_words(french: str, english: str) -> None:
    assert in_english(french, by_caller=True) == english


YES = [
    "Oui.",
    "Oui, s'il vous plaît.",
    "Oui, d'accord.",
    "D'accord.",
    "Ouais, parfait, merci.",
    "Oui, merci beaucoup.",
    "Oui, je confirme.",
    "Allez-y.",
    "Bien sûr.",
    "Pas de problème.",
    "Avec plaisir.",
    "OK, parfait.",
]
NOT_YES = [
    "Non.",
    "Non merci.",
    "Non, c'est bon.",
    "Oui, mais plus tard.",
    "Oui, enfin non.",
    "Pas vraiment.",
    "D'accord, mais pas celui-là.",
    "Attendez.",
    "Oui, attendez une seconde.",
    "Oui, plutôt jeudi.",
    "Oui, à quinze heures.",
    "Oui, demain.",
    "Oui, la semaine prochaine.",
    "Oui, avec Marcus.",
    "Oui, le 12 novembre.",
    "Oui, un massage sportif.",
    "Oui ?",
    "Est-ce que c'est d'accord ?",
    "Je ne sais pas.",
    "Peut-être.",
    "Merci.",
    "Euh...",
    "",
]


@pytest.mark.parametrize("answer", YES)
@pytest.mark.parametrize(("tool", "heard"), [("new", BOOK_NEW), ("cancel", CANCEL_OLD)])
def test_a_clear_yes_confirms(tool: str, heard: str, answer: str) -> None:
    assert ask(tool, heard, answer).allowed


@pytest.mark.parametrize("answer", YES)
def test_one_yes_covers_both_halves_of_a_move(answer: str) -> None:
    assert ask("new", MOVE, answer).allowed
    assert ask("cancel", MOVE, answer).allowed


@pytest.mark.parametrize("answer", NOT_YES)
@pytest.mark.parametrize(
    ("tool", "heard"), [("new", BOOK_NEW), ("cancel", CANCEL_OLD), ("new", MOVE), ("cancel", MOVE)]
)
def test_anything_but_a_clear_yes_confirms_nothing(tool: str, heard: str, answer: str) -> None:
    assert ask(tool, heard, answer).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer",
    [
        "Oui, mercredi à treize heures.",
        "Oui, réservez-le.",
        "Mercredi à 13 h, ça me va.",
        "Ça marche.",
        "Oui, à une heure, c'est parfait.",
        "Oui, avec Dana.",
    ],
)
def test_a_yes_may_repeat_the_appointment(answer: str) -> None:
    assert ask("new", BOOK_NEW, answer).allowed


@pytest.mark.parametrize("answer", ["C'est bon.", "C'est bon, merci.", "Ça me va.", "Annulez."])
def test_an_answer_that_may_mean_leave_it_cancels_nothing(answer: str) -> None:
    assert ask("cancel", CANCEL_OLD, answer).code == "not_affirmative"


def test_a_yes_may_repeat_the_cancellation_but_not_book() -> None:
    assert ask("cancel", CANCEL_OLD, "Oui, annulez-le.").allowed
    assert ask("cancel", CANCEL_OLD, "Oui, vous pouvez l'annuler.").allowed
    assert not ask("new", BOOK_NEW, "Oui, annulez-le.").allowed


@pytest.mark.parametrize(
    "heard",
    [
        "Je le réserve ?",
        "Une évaluation initiale mercredi à 13 heures, je le réserve ?",  # no practitioner
        BOOK_NEW.replace("13 heures", "14 heures"),
        BOOK_NEW.replace("mercredi 4", "jeudi 5"),
        BOOK_NEW.replace("4 novembre", "11 novembre"),
        CANCEL_OLD,
    ],
)
def test_a_yes_counts_only_after_the_whole_read_back(heard: str) -> None:
    decision = ask("new", heard, "Oui.")
    assert decision.code == "no_readback"
    assert "une évaluation initiale avec Dana Whitfield" in (decision.message or "")


def test_an_emergency_or_a_medical_question_is_no_yes() -> None:
    assert not ask("new", BOOK_NEW, "Oui, et j'ai une douleur dans la poitrine.").allowed
    assert not ask("new", BOOK_NEW, "Oui. Est-ce que c'est grave ?").allowed


def test_french_counts_only_in_a_french_call() -> None:
    assert not ask("new", BOOK_NEW, "Oui.", language="en").allowed


@pytest.fixture
async def clinic() -> AsyncIterator[ClinicClient]:
    app = create_app(seed=1234, today=TODAY, admin=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic.test") as http:
        yield ClinicClient("http://clinic.test", client=http, language="fr-CA")


async def test_a_french_booking_and_its_cancellation(clinic: ClinicClient) -> None:
    policy = ToolPolicy("fr")
    wanted = {"service": "initial_assessment", "day": "mardi prochain", "time": "14 h"}
    found = await clinic.call("find_slots", wanted)
    policy.observe("find_slots", wanted, found)
    assert found["read_out"].startswith("Ce serait une évaluation initiale avec ")
    assert found["read_out"].endswith(" le mardi 20 octobre à 14 heures. Je le réserve ?")
    assert "dure" in found["about_service"]

    confirm = {"proposal_id": found["proposal_id"]}
    no = TurnContext(previous_agent_text_played=found["read_out"], last_user_text="Non, attendez.")
    assert policy.check("confirm_booking", confirm, no).code == "not_affirmative"
    yes = TurnContext(previous_agent_text_played=found["read_out"], last_user_text="Oui, d'accord.")
    assert policy.check("confirm_booking", confirm, yes).allowed
    booked = await clinic.call("confirm_booking", confirm)
    policy.observe("confirm_booking", confirm, booked)
    assert booked["read_out"].startswith("C'est réservé avec ")
    assert booked["read_out"].endswith(" mardi à 14 heures. Puis-je vous aider avec autre chose ?")

    booking = {"booking_id": booked["booking_id"]}
    asked = await clinic.call("propose_cancellation", booking)
    policy.observe("propose_cancellation", booking, asked)
    assert asked["read_out"].startswith("Je vais annuler l'évaluation initiale avec ")
    confirm = {**booking, "proposal_id": asked["proposal_id"]}
    yes = TurnContext(previous_agent_text_played=asked["read_out"], last_user_text="Oui, annulez.")
    assert policy.check("confirm_cancellation", confirm, yes).allowed
    cancelled = await clinic.call("confirm_cancellation", confirm)
    assert " mardi à 14 heures est annulé. " in cancelled["read_out"]


async def test_a_french_move_is_one_question(clinic: ClinicClient) -> None:
    policy = ToolPolicy("fr")
    first = await clinic.call(
        "find_slots", {"service": "initial_assessment", "day": "mardi", "time": "14 h"}
    )
    booked = await clinic.call("confirm_booking", {"proposal_id": first["proposal_id"]})
    wanted = {
        "service": "initial_assessment",
        "day": "mercredi",
        "time": "13 heures",
        "moving_booking_id": booked["booking_id"],
    }
    found = await clinic.call("find_slots", wanted)
    policy.observe("find_slots", wanted, found)
    said = TurnContext(previous_agent_text_played=found["read_out"], last_user_text="Oui, merci.")
    new = {"proposal_id": found["proposal_id"]}
    old = {
        "booking_id": booked["booking_id"],
        "proposal_id": found["cancellation"]["proposal_id"],
    }
    assert policy.check("confirm_booking", new, said).allowed
    assert policy.check("confirm_cancellation", old, said).allowed
    await clinic.call("confirm_booking", new)
    moved = await clinic.call("confirm_cancellation", old)
    assert moved["read_out"].startswith("C'est réservé avec ")
    assert " mercredi à 13 heures. Le rendez-vous avec " in moved["read_out"]


async def test_free_times_are_offered_in_french(clinic: ClinicClient) -> None:
    search = {"service": "initial_assessment", "day": "mardi"}
    found = await clinic.call("find_slots", search)
    assert found["read_out"].startswith("J'ai ")
    assert " heures ou " in found["read_out"]
    assert found["read_out"].endswith("Qu'est-ce qui vous convient ?")
    taken = await clinic.call("find_slots", {**search, "time": "7 heures du matin"})
    assert taken["read_out"].startswith("Cette heure n'est pas libre. J'ai ")
    with pytest.raises(ToolError):
        await clinic.call("find_slots", {**search, "day": "un de ces jours"})


@pytest.mark.parametrize(
    ("asked", "topic"),
    [
        ("Quelles sont vos heures d'ouverture ?", "hours"),
        ("Êtes-vous ouverts le samedi ?", "hours"),
        ("À quelle heure est-ce que vous fermez ?", "hours"),
        ("Où êtes-vous situés ?", "location"),
        ("C'est quoi votre adresse ?", "location"),
        ("Est-ce qu'il y a du stationnement ?", "parking"),
        ("Combien coûte un massage sportif ?", "prices"),
        ("Quels sont vos tarifs ?", "prices"),
        ("Est-ce que vous acceptez les assurances ?", "direct_billing"),
        ("Qu'est-ce que je dois apporter ?", "what_to_bring"),
        ("Quelle est votre politique d'annulation ?", "cancellation_policy"),
        ("Comment se passe la première visite ?", "first_visit"),
        ("Est-ce accessible en fauteuil roulant ?", "accessibility"),
        ("Qui travaille à la clinique ?", "practitioners"),
        ("Quels services offrez-vous ?", "services"),
        ("Est-ce que c'est une vraie clinique ?", "real_clinic"),
        ("Comment est-ce que je peux payer ?", "payment"),
        ("Quel est votre numéro de téléphone ? Votre numéro, s'il vous plaît.", "contact"),
    ],
)
async def test_a_clinic_question_gets_the_clinics_french_answer(
    clinic: ClinicClient, asked: str, topic: str
) -> None:
    assert asked_topics(asked) == (topic,)
    assert asks_only_about_the_clinic(asked)
    said = (await clinic.call("clinic_faq", {"q": asked}))["read_out"]
    assert not {"the", "is", "are", "and", "you"} & set(said.lower().split())


@pytest.mark.parametrize(
    "said",
    [
        "Je voudrais un massage sportif vendredi à dix heures.",
        "Avez-vous une place mardi ?",
        "Avez-vous quelque chose de libre demain matin ?",
        "Oui, s'il vous plaît.",
        "Non, plutôt mercredi.",
        "Je dois annuler mon rendez-vous.",
        "Pouvez-vous déplacer mon rendez-vous à jeudi ?",
        "C'est pour mon épaule.",
    ],
)
def test_a_request_for_an_appointment_is_no_clinic_question(said: str) -> None:
    assert asked_topics(said) == ()
    assert not asks_only_about_the_clinic(said)


async def test_only_the_price_that_was_asked_for(clinic: ClinicClient) -> None:
    one = await clinic.call("clinic_faq", {"q": "Combien coûte un massage sportif ?"})
    assert one["read_out"] == "Massage sportif : 120 dollars, avant taxes."
    both = await clinic.call("clinic_faq", {"q": "Combien coûte un massage ?"})
    assert "120 dollars" in both["read_out"]
    assert "105 dollars" in both["read_out"]
    assert "145" not in both["read_out"]


async def test_the_agent_says_when_the_clinic_has_no_answer(clinic: ClinicClient) -> None:
    assert asks_only_about_the_clinic("Avez-vous une piscine ?")
    found = await clinic.call("clinic_faq", {"q": "Avez-vous une piscine ?"})
    assert found["read_out"] == "Désolée, je n'ai pas d'information à ce sujet."
    assert found["answer"] is None


def test_a_question_with_a_wish_is_left_to_the_model() -> None:
    assert not asks_only_about_the_clinic(
        "Avez-vous du stationnement ? Et je voudrais un rendez-vous mardi."
    )


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(seed=1234, today=TODAY, admin=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic.test") as client:
        yield client


async def test_one_client_speaks_two_languages_at_once(http: httpx.AsyncClient) -> None:
    english = ClinicClient("http://clinic.test", client=http)
    search = {"service": "initial_assessment", "day": "tuesday", "time": "14:00"}
    before = await english.call("find_slots", search)  # its price sentence is kept
    french = english.speaking("fr")
    said = await french.call("find_slots", {**search, "day": "mardi"})
    after = await english.call("find_slots", search)
    assert said["read_out"].startswith("Ce serait une évaluation initiale")
    assert "dure" in said["about_service"]
    assert after["read_out"] == before["read_out"]
    assert after["about_service"] == before["about_service"]
    assert (await english.call("clinic_faq", {"q": "Is there parking?"}))["read_out"][:3] == "Yes"
    assert (await french.speaking("en").call("find_slots", search))["read_out"] == before[
        "read_out"
    ]


async def test_a_proposal_made_in_english_is_confirmed_with_oui(http: httpx.AsyncClient) -> None:
    english, gate = ClinicClient("http://clinic.test", client=http), ToolPolicy()
    search = {"service": "initial_assessment", "day": "tuesday", "time": "14:00"}
    found = await english.call("find_slots", search)
    gate.observe("find_slots", search, found)
    french, french_gate = english.speaking("fr"), gate.speaking("fr")
    confirm = {"proposal_id": found["proposal_id"]}
    heard = found["read_out"]
    yes = TurnContext(previous_agent_text_played=heard, last_user_text="Oui, s'il vous plaît.")
    no = TurnContext(previous_agent_text_played=heard, last_user_text="Oui, mais jeudi.")
    assert french_gate.check("confirm_booking", confirm, yes).allowed
    assert not french_gate.check("confirm_booking", confirm, no).allowed
    assert not gate.check("confirm_booking", confirm, yes).allowed  # the original is unchanged
    booked = await french.call("confirm_booking", confirm)
    french_gate.observe("confirm_booking", confirm, booked)
    assert booked["read_out"].startswith("C'est réservé avec ")
    assert gate.confirmed == french_gate.confirmed != ()

    asked = await french.call("propose_cancellation", {"booking_id": booked["booking_id"]})
    french_gate.observe("propose_cancellation", {}, asked)
    cancelled = await english.call(
        "confirm_cancellation",
        {"booking_id": booked["booking_id"], "proposal_id": asked["proposal_id"]},
    )
    assert "is cancelled." in cancelled["read_out"]


async def test_only_the_original_closes_the_connection() -> None:
    client = ClinicClient("http://clinic.test")
    french = client.speaking("fr")
    assert french._client is client._client is not None
    await french.aclose()
    assert not client._client.is_closed
    await client.aclose()


@pytest.mark.parametrize(
    "answer",
    [
        "Très bien, merci.",
        "Oui, très bien.",
        "Impeccable.",
        "Je le prends.",
        "Va pour mercredi.",
        "Parfait, on fait ça.",
        "Ça me convient parfaitement.",
        "Oui, ça fait mon affaire.",
        "Oui, je confirme le rendez-vous.",
    ],
)
def test_more_ways_to_take_an_appointment(answer: str) -> None:
    assert ask("new", BOOK_NEW, answer).allowed


@pytest.mark.parametrize(
    "answer",
    ["Je confirme l'annulation.", "Oui, supprimez-le.", "Oui, annulez mon rendez-vous de mardi."],
)
def test_more_ways_to_agree_to_a_cancellation(answer: str) -> None:
    assert ask("cancel", CANCEL_OLD, answer).allowed
    assert not ask("new", BOOK_NEW, answer).allowed


@pytest.mark.parametrize(
    "answer",
    [
        "Je confirme le rendez-vous.",
        "Oui, je confirme le rendez-vous.",
        "Très bien, merci.",
        "Je le prends.",
        "Oui, annulez mon rendez-vous de jeudi.",
        "Annulez-le s'il vous plaît.",
        "Oui, gardez-le.",
    ],
)
def test_keeping_the_appointment_is_no_cancellation(answer: str) -> None:
    assert not ask("cancel", CANCEL_OLD, answer).allowed


def test_a_yes_to_a_move_may_name_both_days() -> None:
    for answer in ("Oui, de mardi à mercredi.", "Oui, mercredi au lieu de mardi."):
        assert ask("new", MOVE, answer).allowed, answer
    for answer in ("Oui, de mercredi à mardi.", "Oui, mardi au lieu de mercredi.", "Oui, mardi."):
        assert not ask("new", MOVE, answer).allowed, answer


@pytest.mark.parametrize(
    "answer", ["Va pour jeudi.", "Très bien, mais jeudi.", "Pas très bien.", "Je ne le prends pas."]
)
def test_the_new_yeses_stay_strict(answer: str) -> None:
    assert not ask("new", BOOK_NEW, answer).allowed
