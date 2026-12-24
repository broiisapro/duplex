"""Session configuration: the PRD's turn-taking and latency defaults (K26).

Decision K26 defers ``config/agent.toml`` to the wave-04 integration; until
then components take typed dataclasses with the PRD defaults. Everything the
session times is here so tests can pin it and the eval harness can sweep it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

__all__ = ["DEFAULT_VOICE", "SessionConfig", "resolve_today_iso"]

#: The agent voice every session uses unless overridden (Kokoro preset).
DEFAULT_VOICE = "af_heart"

#: The fictional clinic's timezone, exactly as the clinic backend uses it.
CLINIC_TZ = ZoneInfo("America/Toronto")


def _new_session_id() -> str:
    return uuid4().hex


@dataclass(frozen=True, slots=True)
class SessionConfig:
    """Turn-taking, playback and cancellation budgets of one session (PRD §5).

    Defaults are the PRD's pass thresholds, not stretch goals: pause within
    50 ms, barge-in decided within 600 ms, LLM/TTS cancellation within 100 ms,
    teardown within 2 s, playback lookahead 200 ms, four chunks in flight.
    """

    #: How long caller speech must continue before a barge-in is confirmed.
    bargein_decide_ms: int = 600
    #: Words don't confirm a barge-in before they cover this much caller speech.
    bargein_words_after_ms: int = 400
    #: Longest classified backchannel that never cancels the agent turn.
    backchannel_max_s: float = 1.2
    #: A tool may exceed this latency, so the session speaks ``FILLER_TEXT``.
    filler_threshold_ms: int = 300
    #: The first spoken chunk needs at least this many words (PRD FR-1.8).
    clause_min_words: int = 4
    #: The first chunk is cut after this many words at most (PRD FR-1.8).
    first_chunk_max_words: int = 12
    #: Budget for the LLM stream and TTS producers to stop after ``cancel.set()``.
    cancel_budget_ms: int = 100
    #: Target for pause (VAD start -> clear_playback); recorded, not enforced.
    pause_budget_ms: int = 50
    #: Budget for the whole session teardown on the session clock.
    teardown_budget_ms: int = 2000
    #: Playback lookahead (PRD §5).
    playback_lookahead_ms: int = 200
    #: LLM-to-TTS chunk queue bound (PRD §5).
    chunk_queue_max: int = 4
    #: Caller audio kept from before a turn opens and sent to the ASR first.
    preroll_ms: int = 300
    #: Cancel the agent's echo here for callers whose device doesn't do it.
    server_aec: bool = False
    #: TTS voice id for the agent.
    voice: str = DEFAULT_VOICE
    #: Session identity used in events and the ASR stream.
    session_id: str = field(default_factory=_new_session_id)
    #: ISO date the system prompt pins; ``None`` reads ``CLINIC_TODAY`` or today.
    today_iso: str | None = None


def resolve_today_iso(configured: str | None) -> str:
    """Resolve the prompt's "today": explicit value, ``CLINIC_TODAY``, else today."""
    if configured:
        return configured
    from_env = os.environ.get("CLINIC_TODAY", "").strip()
    if from_env:
        return from_env
    return datetime.now(CLINIC_TZ).date().isoformat()
