"""Which questions are about the clinic, and what the agent says to them."""

from __future__ import annotations

import pytest

from clinic.faq import FAQ_ENTRIES, top_answer
from duplex.tools.questions import (
    asked_topics,
    asks_about_the_clinic,
    faq_question,
    spoken_answer,
)

ANSWERS = {entry.id: entry.answer for entry in FAQ_ENTRIES}


@pytest.mark.parametrize(
    ("said", "topics"),
    [
        ("What are your opening hours?", ("hours",)),
        ("What time do you close on Saturday?", ("hours",)),
        ("Are you open on Sundays?", ("hours",)),
        ("How late are you open?", ("hours",)),
        ("Where are you located?", ("location",)),
        ("Where are you?", ("location",)),
        ("What's the address?", ("location",)),
        ("How do I get to the clinic?", ("location",)),
        ("Is there parking at the clinic?", ("parking",)),
        ("Where can I park?", ("parking",)),
        ("How much does a massage cost?", ("prices",)),
        ("What does an initial assessment cost?", ("prices",)),
        ("How much is acupuncture?", ("prices",)),
        ("What are your prices?", ("prices",)),
        ("Do you offer direct billing to my insurance?", ("direct_billing",)),
        ("Is that covered by insurance?", ("direct_billing",)),
        ("Can you bill my insurer?", ("direct_billing",)),
        ("What should I bring to my first appointment?", ("what_to_bring",)),
        ("Is there anything I need to bring?", ("what_to_bring",)),
        ("Do I need a referral?", ("what_to_bring",)),
        ("What's your cancellation policy?", ("cancellation_policy",)),
        ("What happens at the first visit?", ("first_visit",)),
        ("Is it wheelchair accessible?", ("accessibility",)),
        ("Who works at the clinic?", ("practitioners",)),
        ("What services do you offer?", ("services",)),
        ("Is this a real clinic?", ("real_clinic",)),
        ("Can I pay by card?", ("payment",)),
        ("What's your phone number?", ("contact",)),
        ("Can you tell me about parking and opening hours?", ("parking", "hours")),
        ("Thanks. And is there direct billing to insurance?", ("direct_billing",)),
    ],
)
def test_a_question_about_the_clinic_is_recognised(said: str, topics: tuple[str, ...]) -> None:
    assert asked_topics(said) == topics
    assert asks_about_the_clinic(said)


@pytest.mark.parametrize(
    "said",
    [
        "Do you have a swimming pool?",
        "Okay, and do you offer discounts for students?",
        "Can I bring my dog?",
        "Is there a waiting room?",
        "Does the clinic treat children?",
        "Do you speak French?",
    ],
)
def test_a_question_without_a_known_topic_is_looked_up_too(said: str) -> None:
    assert asked_topics(said) == ()
    assert asks_about_the_clinic(said)


@pytest.mark.parametrize(
    "said",
    [
        "",
        "Hi, I'd like to book an initial assessment for next Tuesday afternoon.",
        "Could I get a sports massage on Friday at ten?",
        "Do you have anything open on Friday at three?",
        "What time do you have on Wednesday?",
        "Are you free on Monday?",
        "Is Dana there on Thursday?",
        "Two o'clock would be perfect.",
        "Yes, please go ahead and book that.",
        "How much is that?",
        "How much would it be?",
        "How much time does it take?",
        "I need to cancel my appointment.",
        "Could you call an ambulance?",
        "I'll be there in the first half of the day.",
        "Where were we?",
        "My first appointment was last week.",
        "What's the weather like?",
        "Do you have anything later?",
        "Do you have Wednesday at one?",
        "Do you have a slot in the morning?",
        "Do you have another time?",
        "Is there an opening next week?",
        "Is there anything earlier?",
        "Do you offer acupuncture on Mondays?",
        "Do you have my booking?",
        "Do you have two o'clock?",
    ],
)
def test_other_sentences_are_left_to_the_model(said: str) -> None:
    assert asked_topics(said) == ()
    assert not asks_about_the_clinic(said)


def test_every_answer_the_clinic_has_can_be_found() -> None:
    for topic, answer in ANSWERS.items():
        assert top_answer(faq_question(topic))[0] == answer
        said = spoken_answer(topic, answer, faq_question(topic))
        assert said[0].isupper()
        assert "\N{EM DASH}" not in said
        assert topic == "real_clinic" or "invented" not in said


@pytest.mark.parametrize(
    ("asked", "said"),
    [
        (
            "How much does a massage cost?",
            "Sports massage is $120 and therapeutic massage is $105, before tax.",
        ),
        ("How much is a sports massage?", "Sports massage is $120, before tax."),
        ("What does an initial assessment cost?", "Initial assessment is $145, before tax."),
        (
            "How much is a follow up, and a massage?",
            "Follow-up treatment is $85, sports massage is $120 and therapeutic massage is $105, "
            "before tax.",
        ),
        ("What are your prices?", ANSWERS["prices"]),
    ],
)
def test_the_prices_are_the_ones_asked_for(asked: str, said: str) -> None:
    assert spoken_answer("prices", ANSWERS["prices"], asked) == said
