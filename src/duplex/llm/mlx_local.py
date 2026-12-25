"""Local Qwen3-4B on MLX — the default ``LLMProvider`` (PRD FR-1.7).

All MLX work runs inside a :class:`~duplex.models.host.ModelHost` thread at
priority :attr:`~duplex.core.types.Priority.LLM`; the event loop only parses
tokens and yields events. Tokens cross from the worker to the loop through a
bounded, thread-safe bridge, so a slow consumer applies backpressure instead
of growing memory.

The chat template is applied with the OpenAI-style function schemas built
from the session's :class:`ToolSpec`s, and Qwen3's ``<tool_call>`` blocks are
parsed by :mod:`duplex.llm.toolcall_parse` — malformed calls are repaired
once, never spoken, and never yielded as invalid JSON.

Prompt cache: one cache per provider instance (one provider per session) is
carried across turns. Every request tokenises the full conversation and cuts
the cache back to the longest common token prefix before prefilling the new
suffix — an interrupted turn's truncated history or a changed system prompt
re-prefills only what actually changed. The worker thread owns the cache; an
``asyncio.Lock`` per provider plus the model host's single worker serialize
access.

The system prompt and the tool list are the same for every call, and they are
most of a first request. The first provider that processes them leaves a copy
with the model host, and every later provider starts from that copy, so a new
call only prefills what the caller said.

A question about the clinic itself ("Where are you?") isn't put to the model:
the answer is a ``clinic_faq`` call, and then the clinic's own words (see
:mod:`duplex.llm.lookup`).

Decoding is deterministic (greedy, ``temperature=0.0``). If a tool-call
payload is still unparseable after the parser's one repair attempt and
nothing has been yielded yet, the generation is retried once with
``temperature=0.3`` / ``top_p=0.95`` and a rebuilt cache; a second failure
ends the stream with ``Done(finish_reason="error")``.

MLX is imported lazily, so this module imports (and is type-checked) on Linux.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import re
import threading
import weakref
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from duplex.core.cancel import CancelToken
from duplex.core.types import (
    Done,
    LLMEvent,
    Message,
    Priority,
    TextDelta,
    ToolCallEvent,
    ToolCallStarted,
    ToolSpec,
)
from duplex.llm.lookup import clinic_answer, clinic_lookup
from duplex.llm.toolcall_parse import ToolCallParseError, ToolCallParser
from duplex.models.host import ModelHost
from duplex.models.registry import Registry, registry_from_env

__all__ = ["MLXLocalProvider", "shared_model_host"]

_logger = logging.getLogger("duplex.llm.mlx_local")

type _ModelPair = tuple[Any, Any]

#: End-of-stream marker appended by the driver after the worker returns.
_END = object()


@dataclass(frozen=True, slots=True)
class _PromptStart:
    """The processed system prompt and tool list, ready for the next provider."""

    tokens: tuple[int, ...]
    layers: tuple[tuple[Any, Any], ...]  # keys and values, one pair per layer


#: The newest prompt start per host. Only the host's own thread touches an entry.
_PROMPT_STARTS: weakref.WeakKeyDictionary[ModelHost[_ModelPair], _PromptStart] = (
    weakref.WeakKeyDictionary()
)
_SHARED_HOSTS: dict[str, ModelHost[_ModelPair]] = {}
_SHARED_HOSTS_LOCK = threading.Lock()


def _is_cancelled(cancel: CancelToken) -> bool:
    """Read the token through a call so static analysis never elides the check."""
    return cancel.is_set


def _load_pair(path: Path) -> _ModelPair:
    """Load ``(model, tokenizer)`` on the host thread (lazy MLX import)."""
    from mlx_lm import load

    loaded = load(str(path))
    return loaded[0], loaded[1]


def shared_model_host(path: Path) -> ModelHost[_ModelPair]:
    """One host per model path per process, so sessions share one model load."""
    key = str(path)
    with _SHARED_HOSTS_LOCK:
        host = _SHARED_HOSTS.get(key)
        if host is None:
            host = ModelHost(f"mlx-lm:{path.name}", functools.partial(_load_pair, path))
            _SHARED_HOSTS[key] = host
        return host


@dataclass(frozen=True, slots=True)
class _Finished:
    """The worker's terminal metadata for one completed generation."""

    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


class _TokenBridge:
    """Bounded worker-thread to event-loop queue with blocking backpressure.

    ``put`` (worker thread) blocks while the queue is full; the consumer
    releases capacity as it pops items. ``close`` (loop thread, on cancellation
    or generator close) makes every blocked ``put`` return ``False`` and every
    waiting ``get`` return ``None``, so the worker can never outlive its
    stream. ``fail`` inserts a terminal exception at the front, bypassing the
    capacity, for failures that happen before the worker produces anything.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, capacity: int) -> None:
        self._loop = loop
        self._capacity = capacity
        self._items: deque[object] = deque()
        self._cond = threading.Condition()
        self._signal = asyncio.Event()
        self._closed = False

    def put(self, item: object) -> bool:
        """Append one item, blocking while full; ``False`` when closed."""
        with self._cond:
            while len(self._items) >= self._capacity and not self._closed:
                self._cond.wait(timeout=0.1)
            if self._closed:
                return False
            self._items.append(item)
            self._notify()
        return True

    def fail(self, exception: BaseException) -> None:
        """Insert a terminal exception at the front, whatever the queue holds."""
        with self._cond:
            if self._closed:
                return
            self._items.appendleft(exception)
            self._notify()

    def finish(self) -> None:
        """Append the end marker, bypassing the capacity; idempotent."""
        with self._cond:
            if self._closed or (self._items and self._items[-1] is _END):
                return
            self._items.append(_END)
            self._notify()

    async def get(self) -> object | None:
        """Pop the next item, waiting until one arrives or the bridge closes."""
        while True:
            with self._cond:
                if self._items:
                    item = self._items.popleft()
                    self._cond.notify_all()
                    return item
                if self._closed:
                    return None
                self._signal.clear()
            await self._signal.wait()

    def close(self) -> None:
        """Mark the bridge closed, waking the worker and any waiter."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._notify()

    def _notify(self) -> None:
        with contextlib.suppress(RuntimeError):  # loop closed: nobody is waiting
            self._loop.call_soon_threadsafe(self._signal.set)


class MLXLocalProvider:
    """The local streaming Qwen3 provider.

    ``model`` is the registry name (default ``qwen3-4b``). ``host`` injects a
    :class:`ModelHost` (tests); otherwise the module-level shared host for the
    resolved model path is used, so every session in a process shares one
    model load. ``background`` is for questions beside a conversation: every
    waiting answer goes first, and the prompt start that new calls begin with
    stays the conversation's. Decoding defaults to greedy sampling (``temperature=0.0``),
    i.e. deterministic output for a given prompt and history.
    """

    name = "mlx"

    def __init__(
        self,
        model: str = "qwen3-4b",
        *,
        host: ModelHost[_ModelPair] | None = None,
        registry: Registry | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.0,
        retry_temperature: float = 0.3,
        retry_top_p: float = 0.95,
        queue_capacity: int = 64,
        background: bool = False,
    ) -> None:
        if max_tokens < 1:
            msg = f"max_tokens must be >= 1 (got {max_tokens})"
            raise ValueError(msg)
        if queue_capacity < 1:
            msg = f"queue_capacity must be >= 1 (got {queue_capacity})"
            raise ValueError(msg)
        self.model = model
        self._host = host
        self._registry = registry
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._retry_temperature = retry_temperature
        self._retry_top_p = retry_top_p
        self._queue_capacity = queue_capacity
        self._background = background
        self._prompt_cache: Any = None
        self._cache_tokens: list[int] = []
        self._last_prefill_tokens = 0
        self._last_common_prefix = 0
        self._stream_lock = asyncio.Lock()

    @property
    def last_prefill_tokens(self) -> int:
        """Prompt tokens prefilled by the most recent attempt (0 = fully cached)."""
        return self._last_prefill_tokens

    @property
    def last_common_prefix(self) -> int:
        """Tokens the most recent request reused from the session's prompt cache."""
        return self._last_common_prefix

    @property
    def cached_prompt_tokens(self) -> int:
        """Tokens the session's prompt cache currently holds."""
        return len(self._cache_tokens)

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        """Stream one assistant turn for ``messages`` and ``tools``."""
        return self._stream(messages, tools, cancel)

    async def _stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        if _is_cancelled(cancel):
            return
        async with self._stream_lock:
            if _is_cancelled(cancel):
                return
            call_id = f"call_{_next_call_number(messages)}"
            if (lookup := clinic_lookup(messages, tools, call_id=call_id)) is not None:
                yield lookup
                if not _is_cancelled(cancel):
                    yield Done(usage={}, finish_reason="tool_calls")
                return
            if (answer := clinic_answer(messages)) is not None:
                yield TextDelta(text=answer)
                if not _is_cancelled(cancel):
                    yield Done(usage={}, finish_reason="stop")
                return
            async for event in self._generate_events(messages, tools, cancel):
                yield event

    def _resolve_host(self) -> ModelHost[_ModelPair]:
        if self._host is None:
            registry = self._registry if self._registry is not None else registry_from_env()
            self._host = shared_model_host(registry.model_path(self.model))
        return self._host

    async def _generate_events(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        host = self._resolve_host()
        loop = asyncio.get_running_loop()
        first_id = _next_call_number(messages)
        attempt = 0
        yielded = 0
        emitted_tool_call = False
        emitted_text = False
        announced = False
        while True:
            attempt += 1
            parser = ToolCallParser(
                first_id=first_id,
                tool_names=[tool.name for tool in tools],
                announce=not announced,
            )
            bridge = _TokenBridge(loop, self._queue_capacity)
            started = threading.Event()
            runner = functools.partial(
                self._generate,
                messages=list(messages),
                tools=list(tools),
                cancel=cancel,
                bridge=bridge,
                started=started,
                temperature=self._temperature if attempt == 1 else self._retry_temperature,
                top_p=self._top_p if attempt == 1 else self._retry_top_p,
                fresh_cache=attempt > 1,
            )
            driver = asyncio.create_task(self._drive(host, runner, bridge, cancel))
            parse_error: ToolCallParseError | None = None
            finished: _Finished | None = None
            try:
                while True:
                    item = await bridge.get()
                    if item is None or item is _END:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    if isinstance(item, _Finished):
                        finished = item
                        continue
                    assert isinstance(item, str)
                    if _is_cancelled(cancel):
                        return
                    try:
                        events = parser.feed(item)
                    except ToolCallParseError as exc:
                        parse_error = exc
                        break
                    for event in events:
                        if _is_cancelled(cancel):
                            return
                        if isinstance(event, ToolCallStarted):
                            # Changes nothing, so an unreadable call can be tried again.
                            announced = True
                            yield event
                            continue
                        if isinstance(event, ToolCallEvent):
                            emitted_tool_call = True
                        elif isinstance(event, TextDelta):
                            emitted_text = True
                        yielded += 1
                        yield event
                if parse_error is None:
                    try:
                        tail = parser.flush()
                    except ToolCallParseError as exc:
                        parse_error = exc
                    else:
                        for event in tail:
                            if _is_cancelled(cancel):
                                return
                            if isinstance(event, ToolCallEvent):
                                emitted_tool_call = True
                            elif isinstance(event, TextDelta):
                                emitted_text = True
                            yielded += 1
                            yield event
            finally:
                bridge.close()
                if not started.is_set():
                    # Still behind another call's work: leave the queue now.
                    driver.cancel()
                # The driver reports its errors through the bridge. Waiting this way
                # doesn't swallow a second cancellation of the reply.
                await asyncio.wait({driver})
            if parse_error is None:
                if finished is not None and not _is_cancelled(cancel):
                    finish_reason = finished.finish_reason
                    if emitted_tool_call and not emitted_text:
                        finish_reason = "tool_calls"
                    yield Done(
                        usage={
                            "prompt_tokens": finished.prompt_tokens,
                            "completion_tokens": finished.completion_tokens,
                        },
                        finish_reason=finish_reason,
                    )
                return
            if attempt == 1 and yielded == 0 and not _is_cancelled(cancel):
                _logger.warning(
                    "tool-call payload was not repairable; retrying the generation once"
                )
                continue
            _logger.warning("tool-call payload was not repairable after one retry")
            if not _is_cancelled(cancel):
                yield Done(usage={}, finish_reason="error")
            return

    async def _drive(
        self,
        host: ModelHost[_ModelPair],
        runner: Callable[[_ModelPair], None],
        bridge: _TokenBridge,
        cancel: CancelToken,
    ) -> None:
        """Run the worker and keep the consumer informed of early failures."""
        try:
            priority = Priority.TTS if self._background else Priority.LLM  # TTS is the lowest
            await host.submit(runner, priority=priority, cancel=cancel)
        except asyncio.CancelledError:
            # Cancelled before the worker started: an empty stream, not an error.
            bridge.close()
        except BaseException as exc:
            bridge.fail(exc)
        finally:
            bridge.finish()

    def _generate(
        self,
        pair: _ModelPair,
        *,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
        bridge: _TokenBridge,
        started: threading.Event,
        temperature: float,
        top_p: float,
        fresh_cache: bool,
    ) -> None:
        """Runs on the model-host thread: prefill, generate, push tokens."""
        started.set()
        model, tokenizer = pair
        generated: list[int] = []
        try:
            tokens = _prompt_tokens(tokenizer, messages, tools)
            suffix = self._prepare_cache(model, tokens, fresh=fresh_cache)
            start = _start_length(tokenizer, messages, tools, tokens)
            self._last_prefill_tokens = len(suffix)
            sampler = _make_sampler(temperature, top_p)
            last: Any = None
            responses = _stream_responses(
                model, tokenizer, suffix, self._max_tokens, sampler, self._prompt_cache
            )
            for response in responses:
                last = response
                generated.append(int(response.token))
                if _is_cancelled(cancel):
                    break
                if response.text and not bridge.put(response.text):
                    break
            self._cache_tokens = [*tokens, *generated]
            if last is not None and not _is_cancelled(cancel):
                bridge.put(
                    _Finished(
                        prompt_tokens=int(last.prompt_tokens),
                        completion_tokens=int(last.generation_tokens),
                        finish_reason=str(last.finish_reason or "stop"),
                    )
                )
            if last is not None and not self._background:
                self._share_start(tokens[:start])
        except BaseException as exc:
            self._invalidate_cache()
            bridge.fail(exc)

    def _prepare_cache(self, model: Any, tokens: list[int], *, fresh: bool) -> list[int]:
        """Trim the session cache to the common prefix; return the new suffix.

        Runs on the worker thread. The cache holds the previous request's
        prompt plus its generated tokens; the new prompt usually extends that
        sequence, and an interrupted turn usually diverges inside it.
        """
        from mlx_lm.models.cache import (
            can_trim_prompt_cache,
            make_prompt_cache,
            trim_prompt_cache,
        )

        first = self._prompt_cache is None
        if fresh or first:
            self._prompt_cache = make_prompt_cache(model)
            self._cache_tokens = []
            if first and not fresh:
                self._take_start(tokens)
        common = _common_prefix_len(tokens, self._cache_tokens)
        if common < len(self._cache_tokens):
            if can_trim_prompt_cache(self._prompt_cache):
                trim_prompt_cache(self._prompt_cache, len(self._cache_tokens) - common)
            else:
                self._prompt_cache = make_prompt_cache(model)
                common = 0
        suffix = list(tokens[common:])
        if not suffix:
            # An identical prompt: only a fresh cache generates a correct reply.
            self._prompt_cache = make_prompt_cache(model)
            self._cache_tokens = []
            suffix = list(tokens)
            common = 0
        else:
            self._cache_tokens = list(tokens[:common])
        self._last_common_prefix = common
        return suffix

    def _take_start(self, tokens: list[int]) -> None:
        """Begin the empty cache with the shared start, if this prompt has the same one."""
        start = _PROMPT_STARTS.get(self._resolve_host())
        if start is None or not _begins_with(tokens, start.tokens):
            return
        for layer, (keys, values) in zip(self._prompt_cache, start.layers, strict=True):
            # A slice is an array of its own: writing to it leaves the shared one alone.
            layer.state = (keys[...], values[...], len(start.tokens))
        self._cache_tokens = list(start.tokens)

    def _share_start(self, tokens: list[int]) -> None:
        """Leave the processed ``tokens`` with the host for the next provider."""
        from mlx_lm.models.cache import KVCache

        host = self._resolve_host()
        known = _PROMPT_STARTS.get(host)
        if not tokens or (known is not None and known.tokens == tuple(tokens)):
            return
        if not all(type(layer) is KVCache for layer in self._prompt_cache):
            return
        import mlx.core as mx

        size = len(tokens)
        layers = tuple(
            (mx.contiguous(layer.keys[..., :size, :]), mx.contiguous(layer.values[..., :size, :]))
            for layer in self._prompt_cache
        )
        mx.eval(layers)
        _PROMPT_STARTS[host] = _PromptStart(tuple(tokens), layers)

    def _invalidate_cache(self) -> None:
        self._prompt_cache = None
        self._cache_tokens = []


def _common_prefix_len(left: Sequence[int], right: Sequence[int]) -> int:
    common = 0
    for a, b in zip(left, right, strict=False):
        if a != b:
            break
        common += 1
    return common


def _begins_with(tokens: Sequence[int], start: Sequence[int]) -> bool:
    """Whether ``tokens`` begins with ``start`` and has something left after it."""
    return len(tokens) > len(start) and _common_prefix_len(tokens, start) == len(start)


def _start_length(
    tokenizer: Any, messages: list[Message], tools: list[ToolSpec], tokens: list[int]
) -> int:
    """How many of the prompt's ``tokens`` are the system prompt and the tool list."""
    if len(messages) < 2 or messages[0].role != "system":
        return 0
    # Two prompts that differ in the first caller line only share the start.
    other = [messages[0], Message(role="user", content="\N{BLACK SQUARE}")]
    return _common_prefix_len(tokens, _prompt_tokens(tokenizer, other, tools))


def _next_call_number(messages: list[Message]) -> int:
    """One more than the highest ``call_<n>`` in the conversation so far.

    Counting from the request, and not in the provider, gives the same request
    the same ids whatever ran before it. Recordings depend on that.
    """
    numbers = (
        int(call.id.removeprefix("call_"))
        for message in messages
        for call in message.tool_calls
        if re.fullmatch(r"call_[0-9]+", call.id)
    )
    return max(numbers, default=0) + 1


def _to_chat_message(message: Message) -> dict[str, Any]:
    """Convert one history entry to the OpenAI-style shape the template wants."""
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.loads(call.args_json),
                },
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    return payload


def _to_chat_tool(tool: ToolSpec) -> dict[str, Any]:
    """Convert one :class:`ToolSpec` to the OpenAI-style function schema."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": dict(tool.parameters),
        },
    }


def _prompt_tokens(
    tokenizer: Any,
    messages: list[Message],
    tools: list[ToolSpec],
) -> list[int]:
    """Apply the model's chat template and return the prompt's token ids."""
    chat_messages = [_to_chat_message(message) for message in messages]
    chat_tools = [_to_chat_tool(tool) for tool in tools]
    encoded = tokenizer.apply_chat_template(
        chat_messages,
        tools=chat_tools or None,
        add_generation_prompt=True,
        tokenize=True,
    )
    return [int(token) for token in encoded]


def _make_sampler(temperature: float, top_p: float) -> Any:
    from mlx_lm.sample_utils import make_sampler

    return make_sampler(temp=temperature, top_p=top_p)


def _stream_responses(
    model: Any,
    tokenizer: Any,
    prompt: list[int],
    max_tokens: int,
    sampler: Any,
    prompt_cache: Any,
) -> Iterator[Any]:
    from mlx_lm import stream_generate

    responses: Iterator[Any] = stream_generate(
        model,
        tokenizer,
        prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        prompt_cache=prompt_cache,
    )
    return responses
