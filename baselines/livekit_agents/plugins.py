"""Duplex's speech recognition, language model and voice as LiveKit Agents plugins."""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from typing import Any, cast

import numpy as np
from livekit import rtc
from livekit.agents import APIConnectOptions, LanguageCode, llm, stt, tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr

from duplex.audio import frames_from_pcm
from duplex.core.cancel import CancelToken
from duplex.core.protocols import LLMProvider, StreamingASR, TTSEngine
from duplex.core.types import (
    AudioFrame,
    LLMEvent,
    Message,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    ToolSpec,
)

__all__ = ["HEARD_RATE", "SPOKEN_RATE", "DuplexLLM", "DuplexSTT", "DuplexTTS", "messages_from"]

HEARD_RATE = 16_000
SPOKEN_RATE = 24_000


class DuplexSTT(stt.STT):
    """Transcribes one piece of speech at a time; the framework's voice detection cuts them."""

    def __init__(self, asr: StreamingASR, session_id: str) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._asr = asr
        self._session_id = session_id

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        heard = rtc.combine_audio_frames(buffer)
        if heard.sample_rate != HEARD_RATE:
            raise ValueError(f"expected {HEARD_RATE} Hz, got {heard.sample_rate}")
        stream = self._asr.open(self._session_id)
        try:
            for frame in frames_from_pcm(np.frombuffer(heard.data, np.int16), HEARD_RATE, 0):
                await stream.push(frame)
            final = await stream.finalize()
        finally:
            await stream.aclose()
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt.SpeechData(language=LanguageCode(final.language or "en"), text=final.text)
            ],
        )


class DuplexTTS(tts.TTS):
    """Speaks one sentence at a time; the framework cuts the reply into sentences."""

    def __init__(self, engine: TTSEngine, voice: str) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=SPOKEN_RATE,
            num_channels=1,
        )
        self.engine = engine
        self.voice = voice

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return _Sentence(self, text, conn_options)


class _Sentence(tts.ChunkedStream):
    def __init__(self, plugin: DuplexTTS, text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=plugin, input_text=text, conn_options=conn_options)
        self._plugin = plugin

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=uuid.uuid4().hex,
            sample_rate=SPOKEN_RATE,
            num_channels=1,
            mime_type="audio/pcm",
        )
        cancel = CancelToken()
        frames = cast(
            AsyncGenerator[AudioFrame, None],
            self._plugin.engine.synthesize(self.input_text, self._plugin.voice, cancel),
        )
        silent = True
        try:
            async for frame in frames:
                output_emitter.push(frame.pcm.tobytes())
                silent = False
        finally:
            cancel.set()
            await frames.aclose()
        if silent:  # text without a word; the framework would try again and then give up
            output_emitter.push(bytes(SPOKEN_RATE // 50 * 2))


class DuplexLLM(llm.LLM):
    """One language model provider, with its tool calls."""

    def __init__(self, provider: LLMProvider) -> None:
        super().__init__()
        self.duplex = provider

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> llm.LLMStream:
        # "none" comes after the last allowed round of tools: now it has to answer.
        usable = [] if tool_choice == "none" else tools or []
        return _Reply(self, chat_ctx=chat_ctx, tools=usable, conn_options=conn_options)


class _Reply(llm.LLMStream):
    def __init__(
        self,
        plugin: DuplexLLM,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(plugin, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._plugin = plugin

    async def _run(self) -> None:
        specs = [
            ToolSpec(**tool.info.raw_schema)
            for tool in self._tools
            if isinstance(tool, llm.RawFunctionTool)
        ]
        reply_id = uuid.uuid4().hex
        cancel = CancelToken()
        events = cast(
            AsyncGenerator[LLMEvent, None],
            self._plugin.duplex.stream(messages_from(self._chat_ctx), specs, cancel),
        )
        try:
            async for event in events:
                if isinstance(event, TextDelta):
                    delta = llm.ChoiceDelta(role="assistant", content=event.text)
                elif isinstance(event, ToolCallEvent):
                    call = llm.FunctionToolCall(
                        name=event.name, arguments=event.args_json, call_id=event.id
                    )
                    delta = llm.ChoiceDelta(role="assistant", tool_calls=[call])
                else:
                    continue
                self._event_ch.send_nowait(llm.ChatChunk(id=reply_id, delta=delta))
        finally:  # also when the caller interrupts: the model must stop
            cancel.set()
            await events.aclose()


def messages_from(chat_ctx: llm.ChatContext) -> list[Message]:
    """The conversation as Duplex's messages, with tool calls on the message that made them."""
    messages: list[Message] = []
    for item in chat_ctx.items:
        if isinstance(item, llm.ChatMessage):
            role = "system" if item.role == "developer" else item.role
            messages.append(Message(role, item.text_content or "", interrupted=item.interrupted))
        elif isinstance(item, llm.FunctionCall):
            call = ToolCall(id=item.call_id, name=item.name, args_json=item.arguments)
            if not messages or messages[-1].role != "assistant":
                messages.append(Message("assistant", ""))
            last = messages[-1]
            messages[-1] = Message(
                "assistant", last.content, (*last.tool_calls, call), interrupted=last.interrupted
            )
        elif isinstance(item, llm.FunctionCallOutput):
            messages.append(Message("tool", item.output, tool_call_id=item.call_id))
    return messages
