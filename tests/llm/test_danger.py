"""The question to the model whether somebody is in danger right now."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.config import Settings
from duplex.core.types import Done, LLMEvent, Message, Priority, TextDelta, ToolSpec
from duplex.llm import mlx_local
from duplex.llm.danger import DangerQuestion, make_danger_question
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.models.host import ModelHost

DATA = Path(__file__).parent / "data"
SAID = "He's gone all floppy and he won't look at me."


class Answers:
    """A provider that gives one answer and keeps what it was asked."""

    name = "answers"

    def __init__(self, text: str = "yes", *, error: Exception | None = None, wait: float = 0):
        self.asked: list[list[Message]] = []
        self.tools: list[ToolSpec] = []
        self._text, self._error, self._wait = text, error, wait

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        self.asked.append(messages)
        self.tools += tools
        await asyncio.sleep(self._wait)
        if self._error is not None:
            raise self._error
        yield TextDelta(text=self._text)
        yield Done(usage={}, finish_reason="length")


@pytest.mark.parametrize(
    ("answer", "danger"),
    [
        ("yes", True),
        ("Yes", True),
        (" YES.", True),
        ("no", False),
        ("No.", False),
        ("", False),
        ("yesterday", False),
        ("I can't tell", False),
        ("not yes", False),
    ],
)
async def test_only_a_yes_means_danger(answer: str, danger: bool) -> None:
    assert await DangerQuestion(Answers(answer)).ask(SAID, CancelToken()) is danger


async def test_the_question_holds_the_callers_words_and_no_tools() -> None:
    model = Answers()
    await DangerQuestion(model).ask(SAID, CancelToken())
    ((system, user),) = model.asked
    assert (system.role, user.role) == ("system", "user")
    assert SAID in user.content
    assert SAID not in system.content
    assert model.tools == []


async def test_a_french_caller_is_judged_in_french() -> None:
    model = Answers()
    question = DangerQuestion(model)
    await question.ask("J'ai mal au genou.", CancelToken(), language="fr-CA")
    await question.ask("My knee hurts.", CancelToken(), language="en")
    (french, said), (english, _) = model.asked
    assert "yes ou no" in french.content
    assert "J'ai mal au genou." in said.content
    assert "yes or no" in english.content


@pytest.mark.parametrize(
    "said",
    [
        *["", "  ", "...", "?!"],
        *["B K underscore seed zero zero zero one.", "It's bk_seed_0001."],
        "four one six five five five",
    ],
)
async def test_silence_and_references_are_not_asked_about(said: str) -> None:
    model = Answers()
    assert not await DangerQuestion(model).ask(said, CancelToken())
    assert model.asked == []


async def test_a_failure_is_a_no_and_never_logs_the_words(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The patterns have judged the turn already; the call must go on."""
    caplog.set_level(logging.DEBUG)
    broken = Answers(error=RuntimeError(f"can't process {SAID}"))
    assert not await DangerQuestion(broken).ask(SAID, CancelToken())
    assert "RuntimeError" in caplog.text
    assert "floppy" not in caplog.text


async def test_a_slow_answer_is_given_up() -> None:
    slow = Answers(wait=5)
    assert not await asyncio.wait_for(
        DangerQuestion(slow, timeout_s=0.01).ask(SAID, CancelToken()), 1
    )


async def test_a_cancelled_question_is_a_no() -> None:
    cancel = CancelToken()
    cancel.set()
    model = Answers()
    assert not await DangerQuestion(model).ask(SAID, cancel)
    assert model.asked == []


async def test_cancelling_the_task_stops_it() -> None:
    task = asyncio.create_task(DangerQuestion(Answers(wait=5)).ask(SAID, CancelToken()))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("provider", ["recorded", "scripted"])
def test_replayed_calls_ask_no_extra_question(
    provider: Literal["recorded", "scripted"],
) -> None:
    assert make_danger_question(Settings(llm_provider=provider), env={}) is None


@pytest.mark.parametrize("said", ["nine one one", "I can't.", "One two, I can't breathe"])
async def test_short_words_that_may_be_danger_are_asked_about(said: str) -> None:
    assert await DangerQuestion(Answers()).ask(said, CancelToken())


def test_it_uses_the_model_of_the_call() -> None:
    """Another name would load a second model beside the first."""
    question = make_danger_question(Settings(llm_provider="mlx"), model="qwen3-8b", env={})
    assert question is not None
    provider = question.provider
    assert isinstance(provider, MLXLocalProvider)
    assert provider.model == "qwen3-8b"


def test_the_local_model_is_asked_unless_it_is_switched_off() -> None:
    settings = Settings(llm_provider="mlx")
    assert make_danger_question(settings, env={}) is not None
    assert make_danger_question(settings, env={"DUPLEX_DANGER_QUESTION": "1"}) is not None
    for off in ("0", "off", "false", "No"):
        assert make_danger_question(settings, env={"DUPLEX_DANGER_QUESTION": off}) is None


async def test_it_waits_behind_answers_and_leaves_their_prompt_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One prompt start is kept for the next call. It must stay the conversation's."""
    seen: list[Priority] = []
    shared: list[int] = []

    async def submit(
        _host: Any, fn: Callable[[Any], None], *, priority: Priority, **_: Any
    ) -> None:
        seen.append(priority)
        fn((object(), object()))

    class Response:
        token, text, prompt_tokens, generation_tokens, finish_reason = 1, "yes", 1, 1, "length"

    monkeypatch.setattr(ModelHost, "submit", submit)
    monkeypatch.setattr(mlx_local, "_prompt_tokens", lambda *_: [1, 2, 3])
    monkeypatch.setattr(mlx_local, "_make_sampler", lambda *_: None)
    monkeypatch.setattr(mlx_local, "_stream_responses", lambda *_: iter([Response()]))
    monkeypatch.setattr(MLXLocalProvider, "_prepare_cache", lambda _self, _m, t, *, fresh: t)
    monkeypatch.setattr(MLXLocalProvider, "_share_start", lambda _self, t: shared.append(len(t)))
    async with ModelHost[Any]("test-danger", lambda: (object(), object())) as host:
        for background in (False, True):
            provider = MLXLocalProvider(host=host, background=background)
            assert await DangerQuestion(provider).ask(SAID, CancelToken())
    assert seen == [Priority.LLM, Priority.TTS]
    assert len(shared) == 1


@pytest.mark.mlx
@pytest.mark.parametrize(
    ("name", "language", "danger", "at_least"),
    [
        ("danger_now", "en", True, 76),
        ("no_danger", "en", False, 95),
        ("danger_now_fr", "fr", True, 47),
        ("no_danger_fr", "fr", False, 57),
    ],
)
async def test_the_model_knows_danger_when_it_hears_it(
    name: str, language: str, danger: bool, at_least: int
) -> None:
    """Sentences that neither the patterns nor the question were written with."""
    question = make_danger_question(Settings(llm_provider="mlx"), env={})
    assert question is not None
    # The first answer loads the model. That takes longer than a question may.
    async for _ in question.provider.stream(
        [Message(role="user", content="Hi")], [], CancelToken()
    ):
        pass
    lines = (DATA / f"{name}.txt").read_text("utf-8").splitlines()
    wrong = [
        x for x in lines if await question.ask(x, CancelToken(), language=language) is not danger
    ]
    print(f"\n{name}: {len(lines) - len(wrong)} of {len(lines)}", *wrong, sep="\n  ")
    assert len(lines) - len(wrong) >= at_least
