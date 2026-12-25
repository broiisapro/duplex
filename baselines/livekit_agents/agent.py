"""The clinic agent on LiveKit Agents, behind Duplex's own API and events.

The framework does voice detection, turns, interruptions, sentences and playback. The prompt, the
tools, the check before a booking and the emergency sentence are Duplex's.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    AgentStateChangedEvent,
    CloseEvent,
    ConversationItemAddedEvent,
    RunContext,
    StopResponse,
    function_tool,
    inference,
    llm,
    room_io,
)
from plugins import HEARD_RATE, DuplexLLM, DuplexSTT, DuplexTTS

from duplex.agent.config import resolve_today_iso
from duplex.agent.prompts import DISCLOSURE_TEXT, EMERGENCY_TEXT, system_prompt
from duplex.agent.session import CALLER_JOIN_TIMEOUT_MS, MAX_TOOL_ROUNDS
from duplex.agent.tools_loop import (
    mask_args,
    summarize_error,
    summarize_result,
    tool_error_content,
    tool_result_content,
)
from duplex.core.events import (
    AgentStateEvent,
    AgentTextEvent,
    EventBase,
    GuardrailEvent,
    ServerEvent,
    SessionEndEvent,
    SessionReadyEvent,
    ToolCallMadeEvent,
    ToolResultEvent,
    TranscriptFinalEvent,
)
from duplex.core.protocols import LLMProvider, StreamingASR, ToolBackend, TTSEngine
from duplex.core.types import ToolError, ToolSpec
from duplex.server.session_manager import RoomAssignment
from duplex.tools.policy import ToolPolicy, TurnContext, classify_user_text
from duplex.tools.registry import LOCAL_TOOLS, tool_specs
from duplex.transport.livekit_rt import EVENTS_TOPIC

__all__ = ["CallRoom", "Engines", "FrameworkCall", "LiveKitRoom", "turn_context"]

logger = logging.getLogger(__name__)


class Engines(Protocol):
    """What a call uses of Duplex's ``EngineSet``."""

    @property
    def asr(self) -> StreamingASR: ...
    @property
    def tts(self) -> TTSEngine: ...
    @property
    def llm_factory(self) -> Callable[[], LLMProvider]: ...
    @property
    def tools(self) -> ToolBackend: ...


class CallRoom(Protocol):
    """Where the call takes place."""

    #: The caller is in the room.
    joined: asyncio.Event
    #: The caller's microphone is on, so the caller also gets our events.
    talking: asyncio.Event

    async def begin(self, session: AgentSession, agent: Agent) -> None: ...
    async def send_event(self, event: ServerEvent) -> None: ...
    async def close(self) -> None: ...


class LiveKitRoom:
    """The agent's seat in one room. The framework publishes and plays the sound."""

    def __init__(self, assignment: RoomAssignment) -> None:
        self._assignment = assignment
        self._room = rtc.Room()
        self.joined = asyncio.Event()
        self.talking = asyncio.Event()
        self.caller_left = asyncio.Event()
        self._room.on("participant_connected", lambda _caller: self.joined.set())
        self._room.on("track_subscribed", lambda *_: self.talking.set())
        self._room.on("participant_disconnected", lambda _caller: self.caller_left.set())
        self._room.on("disconnected", lambda *_: self.caller_left.set())

    async def start(self) -> None:
        await self._room.connect(self._assignment.url, self._assignment.token)
        if self._room.remote_participants:
            self.joined.set()

    async def begin(self, session: AgentSession, agent: Agent) -> None:
        await session.start(
            agent,
            room=self._room,
            record=False,
            room_options=room_io.RoomOptions(
                audio_input=room_io.AudioInputOptions(sample_rate=HEARD_RATE), text_input=False
            ),
        )

    async def send_event(self, event: ServerEvent) -> None:
        if self._room.isconnected():
            await self._room.local_participant.publish_data(
                event.model_dump_json(), reliable=True, topic=EVENTS_TOPIC
            )

    async def close(self) -> None:
        await self._room.disconnect()


class FrameworkCall:
    """One call, in place of ``duplex.agent.session.AgentSession``."""

    def __init__(
        self,
        engines: Engines,
        room: CallRoom,
        *,
        session_id: str,
        voice: str,
        today_iso: str | None,
    ) -> None:
        self._room = room
        self._tools = engines.tools
        self._policy = ToolPolicy()
        self._session_id = session_id
        self._outbox: asyncio.Queue[Any] = asyncio.Queue()
        self._seq = 0
        self._turn = 0
        self._chunk = 0
        self._ready = False
        self._reason = ""
        self._ended = asyncio.Event()
        self._agent = _ClinicAgent(
            self,
            instructions=system_prompt(resolve_today_iso(today_iso)),
            tools=[self._tool(spec) for spec in tool_specs()],
        )
        # The framework's defaults, except that nothing may use LiveKit's cloud.
        self.session: AgentSession = AgentSession(
            stt=DuplexSTT(engines.asr, session_id),
            llm=DuplexLLM(engines.llm_factory()),
            tts=DuplexTTS(engines.tts, voice),
            vad=inference.VAD(),
            turn_handling={
                "turn_detection": inference.TurnDetector(version="v1-mini"),
                "interruption": {"mode": "vad"},
            },
            max_tool_steps=MAX_TOOL_ROUNDS,
            session_close_transcript_timeout=0.5,  # 2 s holds the place of a caller who left
        )
        self.session.on("agent_state_changed", self._on_state)
        self.session.on("conversation_item_added", self._on_item)
        self.session.on("close", self._on_close)

    async def run(self) -> None:
        """Talk until the call ends."""
        sender = asyncio.create_task(self._send_events())
        try:
            if await self._comes(self._room.joined):
                await self._room.begin(self.session, self._agent)
                if await self._comes(self._room.talking):
                    self._ready = True
                    self._emit(SessionReadyEvent, disclosure_text=DISCLOSURE_TEXT, recording=False)
                    self.session.say(DISCLOSURE_TEXT)
                    await self._ended.wait()
        finally:
            try:
                await self.session.aclose()
                self._emit(SessionEndEvent, reason=self._reason or "ended")
                self._outbox.put_nowait(None)
                await sender
            finally:
                sender.cancel()
                await self._room.close()

    async def close(self, reason: str) -> None:
        """End the call; :meth:`run` returns soon after."""
        self._reason = self._reason or reason
        self._ended.set()

    async def _comes(self, event: asyncio.Event) -> bool:
        """Wait for the caller, but not for ever."""
        waits = [asyncio.create_task(event.wait()), asyncio.create_task(self._ended.wait())]
        try:
            await asyncio.wait(
                waits,
                timeout=CALLER_JOIN_TIMEOUT_MS / 1000,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for wait in waits:
                wait.cancel()
        if not event.is_set():
            self._reason = self._reason or "caller_never_joined"
        return event.is_set() and not self._ended.is_set()

    # -- what the caller says -------------------------------------------------

    def heard(self, text: str) -> None:
        """A turn of the caller is over. Raises ``StopResponse`` if the model may not answer."""
        self._turn += 1
        self._chunk = 0
        self._emit(TranscriptFinalEvent, turn_id=self._turn, text=text)
        kind = classify_user_text(text)
        if kind is None:
            return
        self._emit(GuardrailEvent, kind=kind)
        if kind == "emergency":
            speech = self.session.say(EMERGENCY_TEXT, allow_interruptions=False)
            speech.add_done_callback(lambda _: self._hang_up())
            raise StopResponse

    def _hang_up(self) -> None:
        self._reason = self._reason or "agent_end_call"
        self.session.shutdown()

    # -- tools ----------------------------------------------------------------

    def _tool(self, spec: ToolSpec) -> llm.RawFunctionTool:
        async def run(raw_arguments: dict[str, object], ctx: RunContext) -> str:
            return await self._run_tool(spec.name, raw_arguments, ctx)

        return function_tool(
            run,
            raw_schema={
                "name": spec.name,
                "description": spec.description,
                "parameters": dict(spec.parameters),
            },
        )

    async def _run_tool(self, name: str, args: dict[str, object], ctx: RunContext) -> str:
        decision = self._policy.check(name, args, turn_context(ctx.session.history))
        if not decision.allowed:
            self._emit(GuardrailEvent, kind="blocked")
            return tool_error_content(
                ToolError(decision.code or "blocked", decision.message or "not allowed")
            )
        turn = self._turn
        self._emit(ToolCallMadeEvent, turn_id=turn, name=name, args_masked=mask_args(args))
        result: Mapping[str, Any]
        try:
            local = name in LOCAL_TOOLS or name == "end_call"
            result = {"ok": True} if local else await self._tools.call(name, args)
        except ToolError as error:
            self._emit(
                ToolResultEvent, turn_id=turn, name=name, ok=False, summary=summarize_error(error)
            )
            return tool_error_content(error)
        self._policy.observe(name, args, result)
        self._emit(
            ToolResultEvent,
            turn_id=turn,
            name=name,
            ok=True,
            summary=summarize_result(name, result),
        )
        if name == "end_call":  # after the goodbye, which is part of the same speech
            ctx.speech_handle.add_done_callback(lambda _: self._hang_up())
        return tool_result_content(result)

    # -- events ---------------------------------------------------------------

    def _on_state(self, event: AgentStateChangedEvent) -> None:
        if self._ready and event.new_state in ("listening", "thinking", "speaking"):
            self._emit(AgentStateEvent, state=event.new_state)

    def _on_item(self, event: ConversationItemAddedEvent) -> None:
        item = event.item
        if isinstance(item, llm.ChatMessage) and item.role == "assistant" and item.text_content:
            # Added after it was played, and without what an interruption cut off.
            self._emit(
                AgentTextEvent,
                turn_id=self._turn,
                chunk_index=self._chunk,
                text=item.text_content,
                played=True,
            )
            self._chunk += 1

    def _on_close(self, event: CloseEvent) -> None:
        if event.error is not None:
            logger.error("session %s: %s", self._session_id, event.error)
        self._reason = self._reason or event.reason.value
        self._ended.set()

    def _emit(self, event: type[EventBase], /, **fields: Any) -> None:
        self._outbox.put_nowait(event(session_id=self._session_id, seq=self._seq, **fields))
        self._seq += 1

    async def _send_events(self) -> None:
        while (event := await self._outbox.get()) is not None:
            await self._room.send_event(event)


class _ClinicAgent(Agent):
    def __init__(
        self, call: FrameworkCall, *, instructions: str, tools: list[llm.Tool | llm.Toolset]
    ) -> None:
        super().__init__(instructions=instructions, tools=tools)
        self._call = call

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        self._call.heard(new_message.text_content or "")


def turn_context(history: llm.ChatContext) -> TurnContext:
    """The caller's last words and what the caller had heard from the agent just before them."""
    messages = [item for item in history.items if isinstance(item, llm.ChatMessage)]
    while messages and messages[-1].role != "user":
        messages.pop()
    said = messages.pop().text_content if messages else None
    played: list[str] = []
    while messages and messages[-1].role == "assistant":
        played.insert(0, messages.pop().text_content or "")
    return TurnContext(previous_agent_text_played=" ".join(played), last_user_text=said or "")
