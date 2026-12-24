"""Which answers count as a yes to exactly the change that was read back."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

import pytest

from duplex.tools.answers import spoken_day, spoken_time
from duplex.tools.policy import PolicyDecision, ToolPolicy, TurnContext

SEARCHED_READ_BACK = (
    "That's an Initial Assessment with Dana Whitfield on Wednesday, November 4 at 1:00 PM. "
    "Shall I book it?"
)

OLD = "Initial Assessment with Priya Chandrasekhar on Tuesday, November 3 at 2:00 PM"
NEW = "Initial Assessment with Dana Whitfield on Wednesday, November 4 at 1:00 PM"

BOOK_OLD = f"That's an {OLD}. Shall I book it?"
CANCEL_OLD = f"Shall I cancel the {OLD}?"
MOVE = f"I'd book an {NEW}, and cancel the {OLD}. Shall I go ahead?"


def ask(tool: str, heard: str, answer: str) -> PolicyDecision:
    """Check one confirm call; both bookings and the cancellation were proposed."""
    policy = ToolPolicy()
    for proposal, name, summary in (
        ("old", "propose_booking", f"an {OLD}"),
        ("new", "propose_booking", f"an {NEW}"),
        ("cancel", "propose_cancellation", f"cancel the {OLD}"),
    ):
        policy.observe(name, {}, {"proposal_id": proposal, "summary": summary})
    name = "confirm_cancellation" if tool == "cancel" else "confirm_booking"
    context = TurnContext(previous_agent_text_played=heard, last_user_text=answer)
    return policy.check(name, {"proposal_id": tool, "booking_id": "bk_1"}, context)


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, cancel it please.",
        "Yes, cancel it.",
        "yes cancel it",
        "Yes, that's the one. Please cancel it.",
        "Yes, please go ahead and cancel that.",
        "Yes, please.",
    ],
)
def test_a_yes_may_repeat_the_cancellation(answer: str) -> None:
    assert ask("cancel", CANCEL_OLD, answer).allowed


@pytest.mark.parametrize(
    "answer",
    [
        "Cancel it.",
        "Yes? Cancel it?",
        "Can you cancel it?",
        "Maybe cancel it.",
        "No, don't cancel it.",
        "Yes, but cancel the other one instead.",
        "Yes, cancel the other one.",
        "Cancel that, I'll keep it.",
        "Wait, don't cancel it yet.",
        "Yes, cancel it. Actually, wait.",
        "Yes, move it.",
        "Yes, cancel it on Friday.",
        "Yes, cancel the one on Wednesday.",
    ],
)
def test_other_answers_never_cancel(answer: str) -> None:
    assert ask("cancel", CANCEL_OLD, answer).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, that's right. Please move it.",
        "Yes, that's right. Move it.",
        "Yes, please move it.",
        "Yes, move it to Wednesday at one.",
        "Yes, move it to Wednesday at 1 PM please.",
        "Yes, move it from Tuesday to Wednesday.",
        "Yes, please.",
    ],
)
def test_a_yes_may_repeat_the_move(answer: str) -> None:
    assert ask("new", MOVE, answer).allowed
    assert ask("cancel", MOVE, answer).allowed


@pytest.mark.parametrize(
    "answer",
    [
        "Move it.",
        "Yes, move it to Friday.",
        "Yes, move it to Wednesday at two.",
        "Yes, move it to Tuesday.",
        "Yes, move it to another day.",
        "Yes, cancel it.",
        "Yes, but move it to Friday instead.",
        "Can you move it?",
    ],
)
def test_other_answers_never_move(answer: str) -> None:
    assert ask("new", MOVE, answer).code == "not_affirmative"
    assert ask("cancel", MOVE, answer).code == "not_affirmative"


@pytest.mark.parametrize("answer", ["Yes, move it.", "Yes, cancel it please.", "Yes, change it."])
def test_a_booking_alone_is_never_agreed_to_as_a_move(answer: str) -> None:
    assert ask("old", BOOK_OLD, answer).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer",
    [
        "Four thirty works. Yes, please.",
        "2:30 works, yes.",
        "Yes, at three.",
        "Four works, yes.",
        "Yes, 2 AM.",
        "Yes, book it for Friday.",
        "Half past two, yes.",
        "Yes, with Dana please.",
    ],
)
def test_a_yes_to_something_else_never_books(answer: str) -> None:
    decision = ask("old", BOOK_OLD, answer)
    assert decision.code == "not_affirmative"
    assert "propose" in (decision.message or "")


@pytest.mark.parametrize(
    "answer",
    [
        "Two o'clock works. Yes, please book it.",
        "Two o'clock would be perfect.",
        "Yes, Tuesday at two.",
        "Yes, 2 PM with Priya.",
        "Yes, that's the one. Please book it.",
        "The first one you have is fine. Yes, please.",
        "Yes, that's fine with me.",
    ],
)
def test_a_yes_may_repeat_the_booking(answer: str) -> None:
    assert ask("old", BOOK_OLD, answer).allowed


@pytest.mark.parametrize(
    "answer",
    [
        "Next week would be better. Yes, please.",
        "The week after works. Yes, please.",
        "Yes, tomorrow is fine.",
        "I'd prefer the morning. Yes, please.",
        "Yes, in the evening please.",
        "Yes, something earlier.",
        "The other one works. Yes, please.",
        "Yes, the other day is fine.",
        "Tuesday the tenth works. Yes, please.",
        "Yes, on the 10th.",
        "Yes, November 10th.",
        "Yes, the tenth of November.",
        "Yes, October third.",
        "Yes, November twenty third.",
        "Forget it. Yes, bye.",
    ],
)
def test_a_yes_to_another_date_or_part_of_the_day_never_books(answer: str) -> None:
    assert ask("old", BOOK_OLD, answer).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer",
    [
        "A sports massage, actually. Yes, please.",
        "Yes, for acupuncture.",
        "It's a follow-up. Yes, book it.",
        "Yes, the vestibular assessment.",
    ],
)
def test_a_yes_to_another_service_never_books(answer: str) -> None:
    assert ask("old", BOOK_OLD, answer).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer", ["Yes, the initial assessment please.", "Yes, book the assessment."]
)
def test_a_yes_may_repeat_the_service(answer: str) -> None:
    assert ask("old", BOOK_OLD, answer).allowed


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, Tuesday the third at two.",
        "November third works. Yes, please.",
        "Yes, the 3rd of November is fine.",
        "Yes, Tuesday afternoon is perfect.",
        "Let me check my calendar. Yes, that works.",
        "One second. Yes, please.",
        "The first option is fine. Yes, please.",
    ],
)
def test_a_yes_may_repeat_the_date_or_take_a_moment(answer: str) -> None:
    assert ask("old", BOOK_OLD, answer).allowed


def test_a_move_may_name_the_dates_of_both_appointments_but_no_other() -> None:
    assert ask("new", MOVE, "Yes, move it to November 4th.").allowed
    assert ask("new", MOVE, "Yes, move it from November 3rd to November 4th.").allowed
    for answer in ("Yes, move it to November 11th.", "Yes, move it from the 2nd to the 4th."):
        assert ask("new", MOVE, answer).code == "not_affirmative"
        assert ask("cancel", MOVE, answer).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer", ["My chest hurts. Yes, please.", "What's the weather. Yes, please."]
)
def test_a_yes_with_something_that_needs_its_own_reply_confirms_nothing(answer: str) -> None:
    for tool, heard in (("old", BOOK_OLD), ("cancel", CANCEL_OLD), ("new", MOVE)):
        assert ask(tool, heard, answer).code == "not_affirmative"


def test_each_half_of_a_move_must_be_read_back_as_one() -> None:
    crossed = (
        "I'd book an Initial Assessment with Dana Whitfield on Tuesday, November 3 at 2:00 PM, and "
        "cancel the Initial Assessment with Priya Chandrasekhar on Wednesday, November 4 at 1:00 PM"
        ". Shall I go ahead?"
    )
    assert ask("new", crossed, "Yes, please.").code == "no_readback"
    assert ask("cancel", crossed, "Yes, please.").code == "no_readback"


def test_repeating_the_change_does_not_replace_the_read_back() -> None:
    assert ask("cancel", "Shall I?", "Yes, cancel it please.").code == "no_readback"


def test_hearing_a_cancellation_never_unlocks_a_booking() -> None:
    assert ask("old", CANCEL_OLD, "Yes, please.").code == "no_readback"
    assert ask("old", MOVE, "Yes, please.").code == "no_readback"


def test_hearing_a_booking_never_unlocks_a_cancellation() -> None:
    assert ask("cancel", BOOK_OLD, "Yes, please.").code == "no_readback"


@pytest.mark.parametrize("proposal", ["old", "new"])
def test_a_yes_to_two_bookings_at_once_books_neither(proposal: str) -> None:
    either = f"I have an {OLD}, or an {NEW}. Shall I book it?"
    assert ask(proposal, either, "Yes, please.").code == "not_affirmative"


@pytest.mark.parametrize("answer", ["The first one works. Yes.", "Yes, with pleasure."])
def test_ordinary_words_are_not_times_or_names(answer: str) -> None:
    assert ask("old", BOOK_OLD, answer).allowed


def test_a_cancellation_may_be_read_back_the_other_way_round() -> None:
    heard = f"I have your {OLD}. Shall I cancel it?"
    assert ask("cancel", heard, "Yes, cancel it please.").allowed
    assert ask("old", heard, "Yes, please.").code == "no_readback"


# -- a proposal that came with the slot search ---------------------------------


@pytest.fixture
def searched() -> ToolPolicy:
    policy = ToolPolicy()
    found = {
        "slots": [],
        "proposal_id": "prop_s",
        "summary": "an Initial Assessment with Dana Whitfield on Wednesday, November 4 at 1:00 PM",
    }
    policy.observe("find_slots", {}, found)
    return policy


@pytest.mark.parametrize(
    ("played", "answer", "code"),
    [
        (SEARCHED_READ_BACK, "Yes, please book it.", None),
        ("I found a time on Wednesday. Shall I book it?", "Yes, please.", "no_readback"),
        ("", "Yes, please.", "no_readback"),
        (SEARCHED_READ_BACK, "Hmm, let me think.", "not_affirmative"),
        (SEARCHED_READ_BACK, "Yes, but make it Friday.", "not_affirmative"),
        (SEARCHED_READ_BACK, "Two o'clock works. Yes.", "not_affirmative"),
    ],
)
def test_a_searched_proposal_needs_the_same_read_back_and_yes(
    searched: ToolPolicy, played: str, answer: str, code: str | None
) -> None:
    decision = searched.check(
        "confirm_booking", {"proposal_id": "prop_s"}, TurnContext(played, answer)
    )
    assert (decision.allowed, decision.code) == (code is None, code)


def test_a_search_without_a_proposal_teaches_the_policy_nothing() -> None:
    policy = ToolPolicy()
    policy.observe("find_slots", {}, {"slots": [{"id": "slot_1"}]})
    decision = policy.check(
        "confirm_booking", {"proposal_id": "slot_1"}, TurnContext(SEARCHED_READ_BACK, "Yes.")
    )
    assert decision.code == "no_proposal"


def test_a_refusal_says_which_proposal_is_open(searched: ToolPolicy) -> None:
    """The local model sometimes confirms with an id it made up."""
    context = TurnContext(SEARCHED_READ_BACK, "Yes, please.")
    refused = searched.check("confirm_booking", {"proposal_id": "prop_madeup"}, context)
    assert (refused.allowed, refused.code) == (False, "no_proposal")
    assert "'prop_s'" in (refused.message or "")
    other_kind = searched.check("confirm_cancellation", {"proposal_id": "prop_madeup"}, context)
    assert "prop_s" not in (other_kind.message or "")


def test_a_refusal_without_a_read_back_says_what_to_read(searched: ToolPolicy) -> None:
    refused = searched.check(
        "confirm_booking", {"proposal_id": "prop_s"}, TurnContext("Shall I go ahead?", "Yes.")
    )
    assert (refused.allowed, refused.code) == (False, "no_readback")
    assert "an Initial Assessment with Dana Whitfield on Wednesday" in (refused.message or "")


# -- a proposal the caller never heard -----------------------------------------


def propose(policy: ToolPolicy, tool: str, number: int, when: str) -> None:
    summary = f"an Initial Assessment with Priya Chandrasekhar on {when}"
    policy.observe(tool, {}, {"proposal_id": f"prop_{number}", "summary": summary})


def ask_to_confirm(policy: ToolPolicy, number: int, played: str, answer: str) -> str | None:
    context = TurnContext(played, answer)
    decision = policy.check("confirm_booking", {"proposal_id": f"prop_{number}"}, context)
    return None if decision.allowed else decision.code


READ_THE_THIRD = (
    "That's an Initial Assessment with Priya Chandrasekhar on Tuesday, November 3 at 2:00 PM. "
    "Shall I book it?"
)


@pytest.mark.parametrize("tool", ["find_slots", "propose_booking"])
@pytest.mark.parametrize(
    "unspoken",
    [
        "Wednesday, November 4 at 2:00 PM",
        "Tuesday, November 3 at 4:30 PM",
        "Tuesday, November 10 at 2:00 PM",
    ],
)
def test_a_yes_to_one_proposal_never_confirms_an_unspoken_one(tool: str, unspoken: str) -> None:
    policy = ToolPolicy()
    propose(policy, tool, 1, "Tuesday, November 3 at 2:00 PM")
    propose(policy, tool, 2, unspoken)
    assert ask_to_confirm(policy, 2, READ_THE_THIRD, "Yes, please.") == "no_readback"
    assert ask_to_confirm(policy, 1, READ_THE_THIRD, "Yes, please.") is None


@pytest.mark.parametrize(
    "played",
    [
        "Shall I look at another day?",
        "We're open until six on Tuesday. Is that all right?",
        "An initial assessment takes an hour. Would you like to book one?",
        "That isn't free. I have half past ten or two o'clock. Shall I book two o'clock?",
    ],
)
def test_a_yes_to_another_question_confirms_nothing(played: str) -> None:
    policy = ToolPolicy()
    propose(policy, "find_slots", 1, "Tuesday, November 3 at 2:00 PM")
    assert ask_to_confirm(policy, 1, played, "Yes, please.") == "no_readback"


def test_a_read_back_without_a_date_is_not_enough_for_two_dates() -> None:
    policy = ToolPolicy()
    played = (
        "An Initial Assessment with Priya Chandrasekhar on Tuesday at 2:00 PM. Shall I book it?"
    )
    propose(policy, "find_slots", 1, "Tuesday, November 3 at 2:00 PM")
    assert ask_to_confirm(policy, 1, played, "Yes, please.") is None
    propose(policy, "find_slots", 2, "Tuesday, November 10 at 2:00 PM")
    assert ask_to_confirm(policy, 1, played, "Yes, please.") == "no_readback"
    assert ask_to_confirm(policy, 2, played, "Yes, please.") == "no_readback"


def test_may_i_is_not_the_month_of_may() -> None:
    policy = ToolPolicy()
    propose(policy, "find_slots", 1, "Tuesday, November 3 at 2:00 PM")
    read = "An Initial Assessment with Priya Chandrasekhar on Tuesday at 2:00 PM. May I book it?"
    assert ask_to_confirm(policy, 1, read, "Yes, please.") is None
    other = read.replace("Tuesday at", "Tuesday, May 4 at")
    assert ask_to_confirm(policy, 1, other, "Yes, please.") == "no_readback"


def moving(tool: str, played: str, answer: str) -> str | None:
    """Check one half of a move that a single slot search proposed."""
    policy = ToolPolicy()
    policy.observe(
        "find_slots",
        {},
        {
            "proposal_id": "prop_new",
            "summary": f"an {NEW}",
            "cancellation": {"proposal_id": "prop_old", "summary": f"cancel the {OLD}"},
        },
    )
    proposal = "prop_new" if tool == "confirm_booking" else "prop_old"
    return policy.check(tool, {"proposal_id": proposal}, TurnContext(played, answer)).code


@pytest.mark.parametrize("tool", ["confirm_booking", "confirm_cancellation"])
def test_a_searched_move_needs_both_halves_read_back_and_a_yes(tool: str) -> None:
    assert moving(tool, MOVE, "Yes, that's right. Please move it.") is None
    assert moving(tool, MOVE, "Is that with Dana?") == "not_affirmative"
    assert moving(tool, "Shall I go ahead?", "Yes, please.") == "no_readback"


def test_only_the_half_that_was_heard_can_be_confirmed() -> None:
    new_only = f"I'd book an {NEW}. Shall I go ahead?"
    assert moving("confirm_booking", new_only, "Yes, please.") is None
    assert moving("confirm_cancellation", new_only, "Yes, please.") == "no_readback"


@pytest.mark.parametrize(
    ("said", "clock"),
    [
        ("half past ten", "10:30"),
        ("a quarter to two", "13:45"),
        ("quarter past eight", "08:15"),
        ("two o'clock", "14:00"),
        ("at ten", "10:00"),
        ("ten", "10:00"),
        ("ten thirty", "10:30"),
        ("one forty-five", "13:45"),
        ("nine oh five", "09:05"),
        ("3:30 p.m.", "15:30"),
        ("eight in the morning", "08:00"),
        ("four in the afternoon", "16:00"),
        ("eight in the evening", "20:00"),
        ("quarter to one", "12:45"),
        ("twelve", "12:00"),
        ("twelve fifteen", "12:15"),
        ("noon", "12:00"),
        ("midday", "12:00"),
        ("twelve am", "00:00"),
    ],
)
def test_a_spoken_time_is_read_as_a_clock_time(said: str, clock: str) -> None:
    assert spoken_time(said) == clock


@pytest.mark.parametrize("said", ["", "soon", "the afternoon", "ten or eleven o'clock", "Friday"])
def test_what_is_not_one_time_is_none(said: str) -> None:
    assert spoken_time(said) is None


# -- "Wednesday at one works." --------------------------------------------------

BOOK_NEW = f"That's an {NEW}. Shall I book it?"


@pytest.mark.parametrize(
    "answer",
    [
        "Wednesday at one works.",
        "Wednesday works.",
        "One o'clock works.",
        "One works.",
        "1 PM works.",
        "Wednesday afternoon at one works.",
        "Wednesday the fourth works.",
        "November 4th at one works.",
        "At one on Wednesday works.",
    ],
)
def test_naming_the_slot_that_was_read_back_and_works_is_a_yes(answer: str) -> None:
    assert ask("new", BOOK_NEW, answer).allowed


@pytest.mark.parametrize(
    "answer",
    [
        "Tuesday at one works.",
        "Wednesday at two works.",
        "Wednesday the eleventh works.",
        "Wednesday morning works.",
        "Next Wednesday works.",  # may be the week after
        "Tuesday or Wednesday works.",
        "Wednesday at one or two works.",
        "Does Wednesday at one work?",
        "Wednesday at one works?",
        "Wednesday at one works, but only with Priya.",
        "Wednesday at one works if I can park.",
        "Maybe Wednesday at one works.",
        "I think Wednesday at one works.",
        "Wednesday at one works better.",
        "Wednesday at one works for my husband.",
        "Wednesday at one never works.",
        "Wednesday at one no longer works.",
        "Wednesday at one works. Do I need a referral?",
        "Wednesday at one works. My knee hurts.",
        "Hold on. Wednesday at one works.",
        "The afternoon works.",
        "Something on Wednesday works.",
        "Wednesday at one.",
        "Dana works.",
        "Works.",
    ],
)
def test_works_with_anything_else_in_the_answer_is_no_yes(answer: str) -> None:
    assert ask("new", BOOK_NEW, answer).code == "not_affirmative"


def test_works_needs_the_time_that_was_read_back() -> None:
    half_past = (
        "That's an Initial Assessment with Dana Whitfield on Wednesday, November 4 at 1:30 PM."
    )
    policy = ToolPolicy()
    propose_text = half_past.removeprefix("That's ").removesuffix(".")
    policy.observe("find_slots", {}, {"proposal_id": "prop_1", "summary": propose_text})
    heard = f"{half_past} Shall I book it?"
    assert ask_to_confirm(policy, 1, heard, "One works.") == "not_affirmative"
    assert ask_to_confirm(policy, 1, heard, "Wednesday at one works.") == "not_affirmative"
    assert ask_to_confirm(policy, 1, heard, "One thirty works.") is None


@pytest.mark.parametrize(
    "heard",
    [
        f"That's an {NEW}.",  # nothing was asked
        f"That's an {NEW}. Shall I",  # cut off before the question was out
        f"Shall I book it? That's an {NEW}.",
    ],
)
def test_works_only_answers_a_question(heard: str) -> None:
    assert ask("new", heard, "Wednesday at one works.").code == "not_affirmative"
    assert ask("new", heard, "Yes, please.").allowed  # as before


def test_works_answers_nothing_without_the_read_back_right_before_it() -> None:
    for heard in ("One moment, let me check.", "", "Shall I book it?"):
        assert ask("new", heard, "Wednesday at one works.").code == "no_readback"


@pytest.mark.parametrize("answer", ["Wednesday at one works.", "Wednesday works.", "One works."])
def test_works_never_agrees_to_a_move_or_a_cancellation(answer: str) -> None:
    assert ask("new", MOVE, answer).code == "not_affirmative"
    assert ask("cancel", MOVE, answer).code == "not_affirmative"
    policy = ToolPolicy()
    policy.observe(
        "propose_cancellation", {}, {"proposal_id": "prop_c", "summary": f"cancel the {NEW}"}
    )
    context = TurnContext(f"Shall I cancel the {NEW}?", answer)
    args = {"proposal_id": "prop_c", "booking_id": "bk_1"}
    assert policy.check("confirm_cancellation", args, context).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer",
    [
        "Leave it, that's fine.",
        "Okay, leave it as it is.",
        "Okay, keep it.",
        "I'll keep it, that's fine.",
        "Sure, keep the appointment.",
        "It's fine as it is.",
        "Okay, I'll come then.",
        "Right, I'm still coming.",
        "Okay, let it stand.",
    ],
)
def test_wanting_to_keep_an_appointment_never_cancels_or_moves_it(answer: str) -> None:
    assert ask("cancel", CANCEL_OLD, answer).code == "not_affirmative"
    assert ask("new", MOVE, answer).code == "not_affirmative"
    assert ask("cancel", MOVE, answer).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer",
    [
        "That's fine the way it is.",
        "It's fine, I can come.",
        "Sure, I'll attend.",
        "Okay, it's good like that.",
        "Sure, I still want it.",
        "Yes, I can make it.",
        "Yes, I need that appointment.",
        "Okay, see you then.",
    ],
)
def test_a_yes_with_anything_else_in_it_never_cancels_or_moves(answer: str) -> None:
    assert ask("cancel", CANCEL_OLD, answer).code == "not_affirmative"
    assert ask("new", MOVE, answer).code == "not_affirmative"
    assert ask("cancel", MOVE, answer).code == "not_affirmative"


@pytest.mark.parametrize(
    "answer",
    [
        "Yes.",
        "Yeah, sure.",
        "Yes, that's right, thank you.",
        "Okay, go ahead.",
        "That's fine, thanks.",
        "Yes, please do.",
        "That would be great, thank you very much.",
        "Of course, please.",
    ],
)
def test_a_plain_yes_cancels_and_moves(answer: str) -> None:
    assert ask("cancel", CANCEL_OLD, answer).allowed
    assert ask("new", MOVE, answer).allowed
    assert ask("cancel", MOVE, answer).allowed


@pytest.mark.parametrize(
    "answer", ["Yes, Wednesday at one is perfect.", "Yes, one o'clock with Dana works for me."]
)
def test_a_yes_to_a_move_may_name_the_new_appointment(answer: str) -> None:
    assert ask("new", MOVE, answer).allowed
    assert ask("cancel", MOVE, answer).allowed


def test_keeping_a_slot_is_fine_when_a_booking_was_read_back() -> None:
    assert ask("old", BOOK_OLD, "Yes, I'll keep that one.").allowed


MONDAY = date(2026, 11, 2)


@pytest.mark.parametrize(
    ("said", "day"),
    [
        ("Wednesday", "2026-11-04"),
        ("next Wednesday", "2026-11-04"),  # the next one there is; the read-back says the date
        ("this Wednesday", "2026-11-04"),
        ("this coming Friday", "2026-11-06"),
        ("on Friday morning", "2026-11-06"),
        ("Monday", "2026-11-02"),
        ("tue", "2026-11-03"),
        ("Thurs", "2026-11-05"),
        ("next wed.", "2026-11-04"),
        ("next Monday", "2026-11-09"),  # said on a Monday
        ("Wednesday next week", "2026-11-11"),
        ("next week Wednesday", "2026-11-11"),
        ("next week on Wednesday", "2026-11-11"),
        ("a week from Friday", "2026-11-13"),
        ("today", "2026-11-02"),
        ("tomorrow", "2026-11-03"),
        ("tomorrow afternoon", "2026-11-03"),
        ("the day after tomorrow", "2026-11-04"),
        ("November 4th", "2026-11-04"),
        ("Wednesday, November 4", "2026-11-04"),
        ("Wednesday the fourth", "2026-11-04"),
        ("the 4th of November", "2026-11-04"),
        ("the 20th", "2026-11-20"),
        ("the first", "2026-12-01"),
        ("the thirty first", "2026-12-31"),  # November has no 31st
        ("January 5th", "2027-01-05"),
        ("2026-11-04", "2026-11-04"),
    ],
)
def test_a_spoken_day_is_a_date(said: str, day: str) -> None:
    assert spoken_day(said, today=MONDAY) == date.fromisoformat(day)


@pytest.mark.parametrize(
    "said",
    [
        "",
        "soon",
        "next week",
        "Tuesday or Wednesday",
        "Thursday the fourth",
        "February 30th",
        "one",
    ],
)
def test_what_is_not_one_day_is_none(said: str) -> None:
    assert spoken_day(said, today=MONDAY) is None


# -- telling the model that the caller agreed ----------------------------------


def told(
    tool_results: Sequence[tuple[str, Mapping[str, object]]], heard: str, answer: str
) -> str | None:
    policy = ToolPolicy()
    for tool, result in tool_results:
        policy.observe(tool, {"proposal_id": result.get("confirms", "")}, result)
    return policy.agreed(TurnContext(heard, answer))


FOUND_NEW: tuple[str, dict[str, object]] = (
    "find_slots",
    {"proposal_id": "prop_new", "summary": f"an {NEW}"},
)
FOUND_MOVE: tuple[str, dict[str, object]] = (
    "find_slots",
    {
        "proposal_id": "prop_new",
        "summary": f"an {NEW}",
        "cancellation": {"proposal_id": "prop_old", "summary": f"cancel the {OLD}"},
    },
)


def test_a_clear_yes_names_the_confirm_call() -> None:
    hint = told([FOUND_NEW], BOOK_NEW, "One o'clock would be perfect.")
    assert hint is not None
    assert "confirm_booking with proposal_id prop_new" in hint
    assert "confirm_cancellation" not in hint


def test_a_clear_yes_to_a_move_names_both_calls_in_order() -> None:
    hint = told([FOUND_MOVE], MOVE, "Yes, please.")
    assert hint is not None
    booking = hint.index("confirm_booking with proposal_id prop_new")
    assert booking < hint.index("confirm_cancellation with proposal_id prop_old")


@pytest.mark.parametrize(
    ("heard", "answer"),
    [
        (BOOK_NEW, "Hmm, let me think."),
        (BOOK_NEW, "No, thanks."),
        (BOOK_NEW, "Two o'clock would be perfect."),
        (BOOK_NEW, "Is that with Dana?"),
        (BOOK_NEW, "Yes, please. My chest hurts."),
        ("One moment, let me check.", "Yes, please."),
        ("", "Yes, please."),
        (f"That's an {OLD}. Shall I book it?", "Yes, please."),
    ],
)
def test_the_model_is_told_nothing_that_the_check_would_refuse(heard: str, answer: str) -> None:
    assert told([FOUND_NEW], heard, answer) is None


def test_the_model_is_told_only_about_the_newest_of_two_equal_proposals() -> None:
    again = ("find_slots", {"proposal_id": "prop_again", "summary": f"an {NEW}"})
    hint = told([FOUND_NEW, again], BOOK_NEW, "Yes, please.")
    assert hint is not None
    assert "prop_again" in hint
    assert "prop_new" not in hint


def test_what_is_confirmed_is_not_named_again() -> None:
    booked = ("confirm_booking", {"booking_id": "bk_1", "confirms": "prop_new"})
    assert told([FOUND_NEW, booked], BOOK_NEW, "Yes, please.") is None
    hint = told([FOUND_MOVE, booked], MOVE, "Yes, please.")  # the second half is still open
    assert hint is not None
    assert "confirm_booking" not in hint
    assert "confirm_cancellation with proposal_id prop_old" in hint
