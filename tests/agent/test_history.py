"""History tests: played-text truncation, tool messages, prompt-cache version.

The PRD section 12 named test lives here:
``test_interrupted_turn_history_truncated_to_played_text``.
"""

from __future__ import annotations

import pytest

from duplex.agent.history import INTERRUPTED_SUFFIX, History
from duplex.core.types import Message, ToolCall

SYSTEM = "You are the Harbourview Physio demo line assistant."
CHUNK_ONE = "One moment please."
CHUNK_TWO = "I can book that for you."
CHUNK_THREE = "Anything else?"


def call(name: str = "propose_booking", call_id: str = "call_1") -> ToolCall:
    return ToolCall(id=call_id, name=name, args_json='{"service": "initial_assessment"}')


def new_history() -> History:
    return History(SYSTEM)


def assistant(history: History, pieces: list[str], played: str, interrupted: bool) -> None:
    history.begin_assistant_turn(1)
    for piece in pieces:
        history.append_assistant_text(piece)
    history.commit_assistant_turn(played, interrupted=interrupted)


def test_system_prompt_is_always_first() -> None:
    history = new_history()
    history.append_user_turn("Hi there.")
    assistant(history, [CHUNK_ONE], CHUNK_ONE, interrupted=False)
    messages = history.messages_for_llm()
    assert messages[0] == Message(role="system", content=SYSTEM)
    assert messages[1] == Message(role="user", content="Hi there.")
    assert messages[2] == Message(role="assistant", content=CHUNK_ONE)


def test_version_increases_on_every_mutation() -> None:
    history = new_history()
    seen = [history.version]
    history.append_user_turn("Hello.")
    seen.append(history.version)
    history.begin_assistant_turn(1)
    seen.append(history.version)
    history.append_assistant_text(CHUNK_ONE)
    seen.append(history.version)
    history.record_tool_call(call())
    seen.append(history.version)
    history.record_tool_result("call_1", "ok")
    seen.append(history.version)
    history.commit_assistant_turn("", interrupted=True)
    seen.append(history.version)
    assert seen == sorted(seen)
    assert len(set(seen)) == len(seen)  # strictly increasing


def test_messages_for_llm_includes_the_open_turn_so_far() -> None:
    history = new_history()
    history.append_user_turn("Book me Tuesday.")
    history.begin_assistant_turn(1)
    history.append_assistant_text("Let me check.")
    history.record_tool_call(call())
    mid_turn = history.messages_for_llm()
    assert mid_turn[-1].role == "assistant"
    assert mid_turn[-1].tool_calls == (call(),)
    history.record_tool_result("call_1", '{"proposal_id": "prop_1"}')
    after_result = history.messages_for_llm()
    assert after_result[-2].tool_calls == (call(),)
    assert after_result[-1] == Message(
        role="tool", content='{"proposal_id": "prop_1"}', tool_call_id="call_1"
    )


def test_tool_calls_and_results_are_recorded_in_order() -> None:
    history = new_history()
    history.append_user_turn("Book me Tuesday.")
    history.begin_assistant_turn(4)
    history.append_assistant_text("Let me check.")
    history.record_tool_call(call())
    history.record_tool_result("call_1", '{"proposal_id": "prop_1"}')
    history.append_assistant_text("Shall I book it?")
    history.commit_assistant_turn("Let me check. Shall I book it?", interrupted=False)
    messages = history.messages_for_llm()
    assert messages[1:] == [
        Message(role="user", content="Book me Tuesday."),
        Message(role="assistant", content="Let me check.", tool_calls=(call(),)),
        Message(role="tool", content='{"proposal_id": "prop_1"}', tool_call_id="call_1"),
        Message(role="assistant", content="Shall I book it?"),
    ]
    assert history.version > 0


def test_interrupted_turn_history_truncated_to_played_text() -> None:
    """The LLM never remembers saying words the caller never heard (PRD §12)."""
    # 1. Interrupted before the first chunk finished: only its played prefix.
    history = new_history()
    history.append_user_turn("Hello.")
    history.begin_assistant_turn(1)
    history.append_assistant_text("one moment")
    history.append_assistant_text("please.")
    history.commit_assistant_turn("one", interrupted=True)
    assert history.messages_for_llm()[2] == Message(
        role="assistant", content=f"one {INTERRUPTED_SUFFIX}", interrupted=True
    )

    # 2. Interrupted between chunks: the whole first chunk, nothing of the second.
    history = new_history()
    history.append_user_turn("Hello.")
    assistant(history, [CHUNK_ONE, CHUNK_TWO], CHUNK_ONE, interrupted=True)
    content = history.messages_for_llm()[2].content
    assert content == f"{CHUNK_ONE} {INTERRUPTED_SUFFIX}"
    assert "book" not in content
    assert history.messages_for_llm()[2].interrupted is True

    # 3. Interrupted mid-second chunk: proportional words of the partial chunk.
    history = new_history()
    history.append_user_turn("Hello.")
    history.begin_assistant_turn(1)
    history.append_assistant_text(CHUNK_ONE)
    history.append_assistant_text("I can book that for you")
    history.commit_assistant_turn(f"{CHUNK_ONE} I can book", interrupted=True)
    content = history.messages_for_llm()[2].content
    assert content == f"{CHUNK_ONE} I can book {INTERRUPTED_SUFFIX}"
    assert "for you" not in content


def test_interrupted_turn_drops_every_never_produced_word() -> None:
    history = new_history()
    history.begin_assistant_turn(1)
    history.append_assistant_text(CHUNK_ONE)
    history.append_assistant_text(CHUNK_TWO)
    history.append_assistant_text(CHUNK_THREE)
    history.commit_assistant_turn(CHUNK_ONE, interrupted=True)
    content = history.messages_for_llm()[1].content
    for unheard in ("book", "Anything", "else"):
        assert unheard not in content


def test_interrupted_turn_keeps_tool_calls_with_synthetic_results() -> None:
    history = new_history()
    history.append_user_turn("Book it.")
    history.begin_assistant_turn(2)
    history.append_assistant_text("Let me check.")
    history.record_tool_call(call("confirm_booking"))
    history.commit_assistant_turn("Let me check.", interrupted=True)
    messages = history.messages_for_llm()
    assert messages[1] == Message(role="user", content="Book it.")
    assert messages[2].tool_calls == (call("confirm_booking"),)
    assert messages[3].role == "tool"
    assert messages[3].tool_call_id == "call_1"
    assert "interrupted" in messages[3].content
    assert messages[2].interrupted is True


def test_interrupted_turn_keeps_recorded_tool_results() -> None:
    history = new_history()
    history.begin_assistant_turn(2)
    history.append_assistant_text("Checking.")
    history.record_tool_call(call())
    history.record_tool_result("call_1", '{"ok": true}')
    history.commit_assistant_turn("Checking.", interrupted=True)
    messages = history.messages_for_llm()
    roles = [message.role for message in messages]
    assert roles == ["system", "assistant", "tool"]
    assert messages[2] == Message(role="tool", content='{"ok": true}', tool_call_id="call_1")


def test_an_interrupted_turn_with_no_played_text_adds_nothing() -> None:
    history = new_history()
    history.begin_assistant_turn(1)
    history.append_assistant_text(CHUNK_ONE)
    history.commit_assistant_turn("", interrupted=True)
    assert history.messages_for_llm() == [Message(role="system", content=SYSTEM)]


def test_multiple_interrupted_turns_stay_in_order() -> None:
    history = new_history()
    history.append_user_turn("First.")
    assistant(history, [CHUNK_ONE, CHUNK_TWO], CHUNK_ONE, interrupted=True)
    history.append_user_turn("Second.")
    assistant(history, [CHUNK_THREE], "Anything", interrupted=True)
    contents = [message.content for message in history.messages_for_llm()]
    assert contents == [
        SYSTEM,
        "First.",
        f"{CHUNK_ONE} {INTERRUPTED_SUFFIX}",
        "Second.",
        f"Anything {INTERRUPTED_SUFFIX}",
    ]
    assert all(
        message.interrupted for message in history.messages_for_llm() if message.role == "assistant"
    )


def test_previous_agent_text_played_comes_from_the_last_commit() -> None:
    history = new_history()
    assert history.previous_agent_text_played() == ""
    history.begin_assistant_turn(1)
    history.append_assistant_text(CHUNK_ONE)
    history.commit_assistant_turn(CHUNK_ONE, interrupted=False)
    assert history.previous_agent_text_played() == CHUNK_ONE
    history.begin_assistant_turn(2)
    history.append_assistant_text(f"{CHUNK_TWO} {CHUNK_THREE}")
    history.commit_assistant_turn("I can book that", interrupted=True)
    assert history.previous_agent_text_played() == "I can book that"


def test_last_user_text_is_the_latest_user_turn() -> None:
    history = new_history()
    assert history.last_user_text() == ""
    history.append_user_turn("One.")
    history.append_user_turn("Two.")
    assert history.last_user_text() == "Two."


def test_current_text_is_the_open_turns_full_text() -> None:
    history = new_history()
    history.begin_assistant_turn(1)
    assert history.current_text() == ""
    history.append_assistant_text(CHUNK_ONE)
    history.append_assistant_text(CHUNK_TWO)
    assert history.current_text() == f"{CHUNK_ONE} {CHUNK_TWO}"
    history.commit_assistant_turn(history.current_text(), interrupted=False)


def test_out_of_order_use_is_rejected() -> None:
    history = new_history()
    with pytest.raises(RuntimeError, match="no assistant turn is open"):
        history.append_assistant_text("hello")
    history.begin_assistant_turn(1)
    with pytest.raises(RuntimeError, match="already open"):
        history.begin_assistant_turn(2)
    with pytest.raises(RuntimeError, match="assistant turn is open"):
        history.append_user_turn("hi")
    history.commit_assistant_turn("", interrupted=True)
    with pytest.raises(RuntimeError, match="no assistant turn is open"):
        history.commit_assistant_turn("", interrupted=True)


def test_turn_id_tracks_the_open_turn() -> None:
    history = new_history()
    initial = history.turn_id
    assert initial is None
    history.begin_assistant_turn(7)
    opened = history.turn_id
    assert opened == 7
    history.commit_assistant_turn("", interrupted=True)
    committed = history.turn_id
    assert committed == 7  # the id of the last committed turn


def test_committed_messages_are_not_mutated_by_later_turns() -> None:
    history = new_history()
    assistant(history, [CHUNK_ONE], CHUNK_ONE, interrupted=False)
    assistant(history, [CHUNK_TWO], CHUNK_TWO, interrupted=False)
    messages = history.messages_for_llm()
    assert [message.content for message in messages] == [SYSTEM, CHUNK_ONE, CHUNK_TWO]
    assert history.version > 0


# -- an agent turn nobody heard ----------------------------------------------


def read_back_then(line: str) -> History:
    """The caller heard a read-back, said ``line``, and an agent turn is open."""
    history = History("sys")
    history.append_user_turn("Tuesday at two.", turn_id=1)
    history.begin_assistant_turn(1)
    history.append_assistant_text("Shall I book it?")
    history.commit_assistant_turn("Shall I book it?", interrupted=False)
    history.append_user_turn(line, turn_id=2)
    history.begin_assistant_turn(2)
    return history


def test_a_silent_interrupted_turn_keeps_the_question_open() -> None:
    history = read_back_then("Two works")
    history.append_assistant_text("Great, I'll")
    history.commit_assistant_turn("", interrupted=True, silent=True)
    history.append_user_turn("Yes, please.", turn_id=3)
    assert history.previous_agent_text_played() == "Shall I book it?"
    assert history.last_user_text() == "Two works. Yes, please."

    history.begin_assistant_turn(3)
    history.append_assistant_text("Booked.")
    history.commit_assistant_turn("Booked.", interrupted=False)
    history.append_user_turn("Thanks.", turn_id=4)
    assert history.previous_agent_text_played() == "Booked."
    assert history.last_user_text() == "Thanks."


@pytest.mark.parametrize(
    ("line", "interrupted", "silent"),
    [
        ("Two works.", True, False),  # a first sound was heard, though no whole word
        ("Two works.", False, True),  # the agent finished without a word
        ("No, wait.", True, True),
        ("With Dana?", True, True),
    ],
)
def test_otherwise_the_question_is_closed(line: str, interrupted: bool, silent: bool) -> None:
    history = read_back_then(line)
    history.commit_assistant_turn("", interrupted=interrupted, silent=silent)
    history.append_user_turn("Yes, please.", turn_id=3)
    assert history.previous_agent_text_played() == ""
    assert history.last_user_text() == "Yes, please."


@pytest.mark.parametrize("name", ["propose_booking", "find_slots", "find_my_bookings"])
@pytest.mark.parametrize("answered", [True, False])
def test_a_tool_call_in_between_closes_the_question(name: str, answered: bool) -> None:
    """Its result can hold a newer proposal, which the caller hasn't heard."""
    history = read_back_then("Two works.")
    history.record_tool_call(ToolCall(id="c1", name=name, args_json="{}"))
    if answered:
        history.record_tool_result("c1", "{}")
    history.commit_assistant_turn("", interrupted=True, silent=True)
    history.append_user_turn("Yes, please.", turn_id=3)
    assert history.previous_agent_text_played() == ""
    assert history.last_user_text() == "Yes, please."


def test_a_refused_confirm_in_between_leaves_the_question_open() -> None:
    history = read_back_then("Two o'clock.")
    history.record_tool_call(ToolCall(id="c1", name="confirm_booking", args_json="{}"))
    history.commit_assistant_turn("", interrupted=True, silent=True)
    history.append_user_turn("Yes, please.", turn_id=3)
    assert history.previous_agent_text_played() == "Shall I book it?"


# -- the filler: heard by the caller, not shown to the model ------------------

FILLER = "One moment, let me check."
READ_BACK = "That's Tuesday at two. Shall I book it?"


def turn_with_filler() -> History:
    history = History("sys")
    history.append_user_turn("Tuesday at two.", turn_id=1)
    history.begin_assistant_turn(1)
    history.record_tool_call(CALL)
    history.append_assistant_text(FILLER, for_model=False)
    history.record_tool_result(CALL.id, "{}")
    history.append_assistant_text(READ_BACK)
    return history


CALL = ToolCall(id="c1", name="find_slots", args_json="{}")


def after_the_user(history: History) -> list[Message]:
    return history.messages_for_llm()[2:]


def test_the_model_never_sees_the_filler() -> None:
    expected = [
        Message(role="assistant", content="", tool_calls=(CALL,)),
        Message(role="tool", content="{}", tool_call_id="c1"),
        Message(role="assistant", content=READ_BACK),
    ]
    history = turn_with_filler()
    assert after_the_user(history) == expected  # the next round of the same turn

    heard = f"{FILLER} {READ_BACK}"
    assert history.current_text() == heard
    history.commit_assistant_turn(heard, interrupted=False)
    assert after_the_user(history) == expected  # and every later turn
    assert history.previous_agent_text_played() == heard  # what the policy checks


@pytest.mark.parametrize(
    ("heard", "kept"),
    [
        ("", None),
        ("One moment,", None),
        (FILLER, None),
        (f"{FILLER} That's Tuesday", f"That's Tuesday {INTERRUPTED_SUFFIX}"),
    ],
    ids=["nothing", "inside the filler", "the filler", "inside the next sentence"],
)
def test_an_interruption_around_the_filler_keeps_the_right_words(
    heard: str, kept: str | None
) -> None:
    history = turn_with_filler()
    history.commit_assistant_turn(heard, interrupted=True)
    messages = after_the_user(history)
    assert [m.role for m in messages] == ["assistant", "tool"] + ["assistant"] * (kept is not None)
    spoken = [m for m in messages if m.role == "assistant"]
    assert spoken[-1].content == (kept or "")
    assert spoken[-1].interrupted is True
    assert history.previous_agent_text_played() == heard
