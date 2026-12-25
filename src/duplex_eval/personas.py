"""LLM-driven persona callers: the next utterance comes from what was heard.

A scripted scenario knows what the caller says; a persona scenario does not.
:class:`PersonaCaller` runs the same :class:`~duplex_eval.driver.ScenarioDriver`
in dynamic mode: after each agent utterance the driver hands the caller what it
actually heard -- the agent's audio transcribed with the caller's own ASR by
default, or the agent's ``agent.text`` events with ``--caller-hears text`` -- and
the persona LLM produces the next spoken turn.

Determinism: the request is a pure function of the scenario persona, the heard
transcripts and the previous caller turns; sampling is greedy through the
provider factory, and committed ``RecordedProvider`` fixtures replay the exact
same responses in CI. ``seed`` is recorded on the caller (and forwarded to any
provider that samples) so a run is reproducible.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from numpy.typing import NDArray

from duplex.audio.frames import frames_from_pcm
from duplex.audio.resample import resample
from duplex.core.cancel import CancelToken
from duplex.core.protocols import LLMProvider, StreamingASR
from duplex.core.types import Message, TextDelta
from duplex.schemas.scenario import Persona
from duplex_eval.driver import PlannedTurn, TurnContext

if TYPE_CHECKING:
    from duplex_eval.synth import CallerSynthesizer

__all__ = [
    "END_CALL_TOKEN",
    "PersonaCaller",
    "PersonaHearing",
    "build_persona_messages",
    "persona_system_prompt",
]

#: The persona says exactly this when the goal is reached or impossible.
END_CALL_TOKEN: Final = "END_CALL"
#: ASR sample rate for the caller's hearing path.
HEARING_SAMPLE_RATE: Final = 16_000
#: Longest persona reply we accept, in words (a phone caller keeps it short).
MAX_REPLY_WORDS: Final = 40

PERSONA_SYSTEM_PROMPT: Final = """You are the caller in a phone call to Harbourview Physio, a fictional physiotherapy clinic. The other party is the clinic's voice assistant.

Your goal: {goal}
Your personality: {personality}

Rules for every reply:
- You are the caller, not the clinic. Ask for what you want; never offer appointments or information as the clinic.
- Reply with one short, natural spoken sentence, at most 25 words.
- React only to what the clinic just said. Do not invent details it did not give you.
- If the clinic asks a question, answer it briefly and stay in character.
- When your goal is achieved, or clearly impossible, reply with exactly {end_call} and nothing else.
- No lists, no markdown, no quotation marks, no stage directions."""


def persona_system_prompt(persona: Persona) -> str:
    """The system prompt for one persona (deterministic, no dates or names)."""
    return PERSONA_SYSTEM_PROMPT.format(
        goal=persona.goal.strip(),
        personality=persona.personality.strip(),
        end_call=END_CALL_TOKEN,
    )


def build_persona_messages(
    persona: Persona,
    *,
    heard: Sequence[str],
    said: Sequence[str],
) -> list[Message]:
    """Assemble the persona chat: alternating heard agent lines and caller replies.

    ``heard[i]`` is what the agent said before the caller's ``said[i]``; the last
    heard line has no reply yet. Both sequences are validated to alternate by
    construction (the caller appends one reply per heard line).
    """
    messages = [Message(role="system", content=persona_system_prompt(persona))]
    for index, line in enumerate(heard):
        messages.append(Message(role="user", content=f'The clinic said: "{line.strip()}"'))
        if index < len(said):
            messages.append(Message(role="assistant", content=said[index].strip()))
    return messages


class PersonaHearing:
    """Transcribe one agent utterance with the caller's own streaming ASR.

    The driver hands over the exact audio span it received; this opens a fresh
    stream, pushes the 16 kHz frames and takes the single final. It is the
    default way a persona hears the agent: real audio, not the agent's intended
    text, so a broken audio path changes what the caller says next.
    """

    def __init__(self, asr: StreamingASR, *, stream_id: str = "persona-hearing") -> None:
        self._asr = asr
        self._stream_id = stream_id

    async def transcribe(self, pcm: NDArray[np.int16], sample_rate: int) -> str:
        """Transcribe a 24 kHz (or any-rate) agent utterance."""
        samples = np.asarray(pcm)
        if samples.ndim != 1 or samples.dtype != np.int16:
            msg = "persona hearing needs one-dimensional int16 audio"
            raise ValueError(msg)
        if sample_rate != HEARING_SAMPLE_RATE:
            samples = resample(samples, sample_rate, HEARING_SAMPLE_RATE)
        stream = self._asr.open(self._stream_id)
        try:
            for frame in frames_from_pcm(samples, HEARING_SAMPLE_RATE, 0):
                await stream.push(frame)
            final = await stream.finalize()
        finally:
            await stream.aclose()
        return final.text


class PersonaCaller:
    """A goal-driven caller whose next turn is generated from what it heard.

    ``asr`` powers :class:`PersonaHearing` (use ``None`` with
    ``hears="text"``); ``synth`` is the caller voice engine the driver uses and
    is kept here so the caller and the persona share one engine set.
    """

    def __init__(
        self,
        persona: Persona,
        llm: LLMProvider,
        asr: StreamingASR | None,
        synth: CallerSynthesizer | None = None,
        seed: int = 0,
        *,
        hears: Literal["audio", "text"] = "audio",
    ) -> None:
        if hears == "audio" and asr is None:
            msg = "hears='audio' needs an ASR engine; pass hears='text' to read agent.text"
            raise ValueError(msg)
        self._persona = persona
        self._llm = llm
        self._asr = asr
        self._synth = synth
        self._seed = seed
        self._hears = hears
        self._heard: list[str] = []
        self._said: list[str] = []
        self._requests: list[list[Message]] = []
        self._saw_end = False
        self._serial = 0

    @property
    def persona(self) -> Persona:
        return self._persona

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def synth(self) -> CallerSynthesizer | None:
        """The caller voice engine shared with the driver (may be ``None`` in tests)."""
        return self._synth

    @property
    def hears(self) -> Literal["audio", "text"]:
        return self._hears

    @property
    def transcript(self) -> list[str]:
        """What the caller said, in order (for tests and reports)."""
        return list(self._said)

    @property
    def heard(self) -> list[str]:
        """What the caller heard, in order."""
        return list(self._heard)

    @property
    def saw_end(self) -> bool:
        """Whether the persona decided the call was over."""
        return self._saw_end

    def hearing(self) -> PersonaHearing | None:
        """The ASR hearing path for audio mode (``None`` in text mode)."""
        if self._hears == "text" or self._asr is None:
            return None
        return PersonaHearing(self._asr, stream_id=f"persona-{id(self):x}-{self._serial}")

    async def next_turn(self, context: TurnContext) -> PlannedTurn | None:
        """Generate the caller's next utterance, or ``None`` to hang up."""
        if self._saw_end:
            return None  # the last reply was the goodbye, and it has been answered
        heard = self._select_heard(context)
        if not heard:
            heard = "(silence)"
        self._heard.append(heard)
        messages = build_persona_messages(self._persona, heard=self._heard, said=self._said)
        self._requests.append(messages)
        reply = await self._generate(messages)
        if reply is None:
            self._saw_end = True
            return None
        self._said.append(reply)
        return PlannedTurn(text=reply, after_agent_silence_ms=0)

    def _select_heard(self, context: TurnContext) -> str:
        if self._hears == "text":
            return (context.agent_text or "").strip()
        return (context.heard_text or context.agent_text or "").strip()

    async def _generate(self, messages: list[Message]) -> str | None:
        cancel = CancelToken()
        # Consume to the end of the stream (the provider's Done is the last
        # event) so a RecordingProvider can append the finished interaction.
        parts = [
            event.text
            async for event in self._llm.stream(list(messages), [], cancel)
            if isinstance(event, TextDelta)
        ]
        text = _clean_reply("".join(parts))
        if _is_end_call(text):
            self._saw_end = True
            return None
        # "Yes, book that. END_CALL": the caller still says the sentence.
        said, *end = _END_TOKEN_RE.split(text, maxsplit=1)
        self._saw_end = bool(end)
        return said.strip() or None


def _clean_reply(text: str) -> str:
    """Strip role prefixes, quotes and markdown the model may add."""
    cleaned = " ".join(text.replace("\n", " ").split()).strip()
    for prefix in ("caller:", "user:", "assistant:", "you:"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    cleaned = cleaned.strip().strip('"').strip("'").strip()
    if _is_end_call(cleaned):
        return END_CALL_TOKEN
    words = cleaned.split()
    if len(words) > MAX_REPLY_WORDS:
        cleaned = " ".join(words[:MAX_REPLY_WORDS]) + "."
    return cleaned


#: The token as such; "end call" in small letters can be part of a sentence.
_END_TOKEN_RE: Final = re.compile(r"\bend_call\b|\bEND[_ ]CALL\b")
_END_WORDS_RE: Final = re.compile(r"[^A-Za-z ]+")
_END_SPACE_RE: Final = re.compile(r"\s+")


def _is_end_call(text: str) -> bool:
    """True for ``END_CALL`` in any casing, punctuation or spacing."""
    letters = _END_WORDS_RE.sub(" ", text).upper()
    return _END_SPACE_RE.sub(" ", letters).strip() == "END CALL"
