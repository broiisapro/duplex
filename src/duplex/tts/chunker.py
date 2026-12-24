"""Clause-first streaming chunker for speech synthesis.

``SentenceChunker`` turns the incremental text stream produced by the LLM into
short speakable chunks so synthesis can start while the model is still writing.
The rules come from PRD FR-1.8:

* the first chunk ends at the first clause boundary (``,``, ``;``, ``:`` or
  ``—``) that has at least four words, at the first sentence boundary that has
  at least four words, or after twelve words — whichever comes first;
* later chunks end at sentence boundaries (``.``, ``!`` or ``?`` followed by
  whitespace or by closing quotes/brackets then whitespace);
* abbreviations ("Dr.", "e.g.", "a.m.", months before a day number), decimals
  ("3.5"), times ("3:30 pm", "10:15"), prices ("$85.00", "$1,200"), phone
  numbers ("613-555-0142", "(613) 555 0142"), ordinal dates ("Oct. 21") and
  URLs/emails never contain a chunk boundary;
* chunks are whitespace-normalized, never empty, and a delta that ends inside a
  word is buffered until the word is complete.

The per-chunk minimum of four words exists to keep the *first* chunk from being
a one-word fragment; sentence boundaries are otherwise the preferred split
point for prosody, and the twelve-word cap prevents an endless first chunk when
the model writes a long run-on sentence.  Subsequent chunks have no word cap:
they end where a sentence ends.

Decisions depend only on the text seen so far.  When a candidate boundary is
not yet disambiguated at the end of the buffer — a trailing period that could
become "3.5", a month period whose day number has not arrived — the chunker
keeps the text and waits for the next delta instead of guessing.  Feeding the
same text whole or character by character therefore produces the same chunks.
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["SentenceChunker"]

_CLAUSE_CHARS: Final = frozenset(",;:—")
_SENTENCE_CHARS: Final = frozenset(".!?")
_CLOSING_CHARS: Final = frozenset("\"')]}»")
_TOKEN_RE: Final = re.compile(r"\S+")
_ORDINAL_RE: Final = re.compile(r"\d+(?:st|nd|rd|th)", re.IGNORECASE)

# Abbreviations that never end a sentence, matched on the token with its
# trailing period removed and lower-cased ("e.g." -> "e.g").
_ALWAYS_ABBREVIATIONS: Final = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "st",
        "ave",
        "prof",
        "rev",
        "hon",
        "gen",
        "col",
        "capt",
        "lt",
        "sgt",
        "jr",
        "sr",
        "inc",
        "ltd",
        "co",
        "corp",
        "dept",
        "est",
        "approx",
        "fig",
        "figs",
        "vol",
        "ch",
        "pp",
        "etc",
        "vs",
        "e.g",
        "i.e",
        "a.m",
        "p.m",
        # French
        "dre",
        "boul",
        "av",
        "bur",
        "tél",
        "p",
        "ex",
        "c.-à-d",
    }
)

# Abbreviations that stand for something only before a number ("No. 5",
# "Oct. 21", "Jun. 5").  Before a number they are protected; before anything
# else the period can end a sentence ("The answer is no. Then ...").
_ABBREVIATIONS_BEFORE_NUMBER: Final = frozenset(
    {
        "no",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)

# Words that continue a number that was split on whitespace ("3:30 pm",
# "$85 a month").  Only used to protect a boundary between two tokens.
_NUMBER_FOLLOWERS: Final = frozenset({"am", "pm", "a.m", "p.m", "o'clock"}) | frozenset(
    # French writes "14 h 30", "85 $", "15 %" and "3 mars".
    [
        "h",
        "$",
        "%",
        "min",
        "janvier",
        "février",
        "mars",
        "avril",
        "mai",
        "juin",
        "juillet",
        "août",
        "septembre",
        "octobre",
        "novembre",
        "décembre",
    ]
)

# Characters that may appear between a word and its trailing period.
_TOKEN_CHARS: Final = frozenset(".'")


def _normalize(text: str) -> str:
    """Collapse all whitespace runs to single spaces and strip the ends."""
    return " ".join(text.split())


def _token_before(buf: str, end: int) -> str:
    """Return the word immediately before ``buf[end]`` (letters, digits, dots)."""
    i = end
    while i > 0 and (buf[i - 1].isalnum() or buf[i - 1] in _TOKEN_CHARS):
        i -= 1
    return buf[i:end]


def _abbrev_kind(token: str) -> str:
    """Classify the token before a period.

    Returns ``"always"`` for tokens that never end a sentence, ``"before_number"``
    for tokens that only hide a sentence end when a number follows, else ``"none"``.
    """
    if not token:
        return "none"
    norm = token.lower().rstrip(".")
    if norm in _ALWAYS_ABBREVIATIONS:
        return "always"
    if norm in _ABBREVIATIONS_BEFORE_NUMBER:
        return "before_number"
    if _ORDINAL_RE.fullmatch(norm):
        # An ordinal with a period ("the 21st. of March") can continue with a
        # month or "of"; merging two sentences is safe, splitting the date is not.
        return "always"
    letters = token.replace(".", "")
    if letters.isalpha():
        if len(letters) == 1 and letters.isupper():
            return "always"
        if "." in token and letters.isupper():
            return "always"
    return "none"


def _is_number_like(token: str) -> bool:
    """True when the token is made of digits and notation only ("(613)", "$85.00")."""
    return any(c.isdigit() for c in token) and not any(c.isalpha() for c in token)


def _pair_protected(prev: str, nxt: str) -> bool:
    """True when a boundary between two whitespace-separated tokens would split
    a protected construct ("Dr." + "Smith", "(613)" + "555", "3:30" + "pm")."""
    kind = _abbrev_kind(prev)
    if kind == "always":
        return True
    if kind == "before_number":
        return nxt[:1].isdigit()
    if prev == "h" and _is_number_like(nxt):  # "14 h" + "30"
        return True
    if _is_number_like(prev):
        if _is_number_like(nxt):
            return True
        if nxt.strip("\"'()[],.;:!?").lower() in _NUMBER_FOLLOWERS:
            return True
    return False


def _could_protect_with_next(prev: str) -> bool:
    """True when the token before a boundary might protect it for some next token.

    Used while the next token has not started streaming yet: cutting then could
    differ from cutting after it arrives ("I" + "Smith", "(613)" + "555").
    """
    if _abbrev_kind(prev) != "none":
        return True
    return prev == "h" or _is_number_like(prev)


class SentenceChunker:
    """Incremental chunker: push LLM text deltas, receive speakable chunks.

    ``push(delta)`` returns the chunks that became complete with this delta (zero
    or more), ``flush()`` returns the remaining text at the end of the stream
    and resets the chunker, ``reset()`` drops any buffered text.

    The chunker is a pure state machine: it performs no I/O and holds at most
    the current unfinished chunk plus a small scan cursor in memory.
    """

    def __init__(self, *, clause_min_words: int = 4, first_chunk_max_words: int = 12) -> None:
        if clause_min_words < 1:
            raise ValueError("clause_min_words must be at least 1")
        if first_chunk_max_words < clause_min_words:
            raise ValueError("first_chunk_max_words must be >= clause_min_words")
        self._clause_min_words = clause_min_words
        self._first_chunk_max_words = first_chunk_max_words
        self._buf = ""
        self._scan_pos = 0
        self._chunks_emitted = 0

    def push(self, delta: str) -> list[str]:
        """Feed the next text delta, returning any chunks completed by it."""
        if not delta:
            return []
        self._buf += delta
        chunks: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            chunk = _normalize(self._buf[:cut])
            self._buf = self._buf[cut:]
            self._scan_pos = 0
            if chunk:
                chunks.append(chunk)
                self._chunks_emitted += 1
        return chunks

    def flush(self) -> list[str]:
        """End the stream: return the remaining text as a chunk (if any) and reset."""
        chunk = _normalize(self._buf)
        self.reset()
        return [chunk] if chunk else []

    def reset(self) -> None:
        """Drop all buffered state; the next push starts a fresh stream."""
        self._buf = ""
        self._scan_pos = 0
        self._chunks_emitted = 0

    # Internal -----------------------------------------------------------------

    def _words(self, text: str) -> int:
        return len(text.split())

    def _find_cut(self) -> int | None:
        """Index just after the next chunk, or None while more text is needed."""
        boundary, deferred_at = self._scan_boundaries()
        cap = self._word_cap_cut() if self._chunks_emitted == 0 else None
        if boundary is not None and (cap is None or boundary <= cap):
            return boundary
        if cap is not None and (deferred_at is None or cap < deferred_at):
            return cap
        return boundary

    def _scan_boundaries(self) -> tuple[int | None, int | None]:
        """Find the first usable boundary.

        Returns ``(cut, None)`` when a boundary is ready, ``(None, pos)`` when a
        candidate at ``pos`` cannot be judged yet, and ``(None, None)`` when the
        buffer contains none.
        """
        buf = self._buf
        n = len(buf)
        pos = self._scan_pos
        first_chunk = self._chunks_emitted == 0
        while pos < n:
            ch = buf[pos]
            if ch in _SENTENCE_CHARS:
                run_end = pos
                while run_end < n and buf[run_end] in _SENTENCE_CHARS:
                    run_end += 1
                end = run_end
                while end < n and buf[end] in _CLOSING_CHARS:
                    end += 1
                if end >= n:
                    # The next delta may add "5" (decimal), a closer or more text.
                    self._scan_pos = pos
                    return None, pos
                if not buf[end].isspace():
                    pos = end
                    self._scan_pos = pos
                    continue
                decision = self._sentence_boundary_ok(pos, run_end, end)
                if decision is None:
                    self._scan_pos = pos
                    return None, pos
                if decision and (
                    not first_chunk or self._words(buf[:end]) >= self._clause_min_words
                ):
                    return end, None
                pos = end
                self._scan_pos = pos
                continue
            if ch in _CLAUSE_CHARS and first_chunk:
                decision = self._clause_boundary_kind(pos)
                if decision is None:
                    self._scan_pos = pos
                    return None, pos
                if decision and self._words(buf[: pos + 1]) >= self._clause_min_words:
                    return pos + 1, None
                pos += 1
                self._scan_pos = pos
                continue
            pos += 1
        self._scan_pos = n
        return None, None

    def _sentence_boundary_ok(self, run_start: int, run_end: int, after: int) -> bool | None:
        """Can the sentence punctuation at ``buf[run_start:run_end]`` end a chunk?

        ``None`` means the answer needs the next token, which has not arrived.
        """
        kind = _abbrev_kind(_token_before(self._buf, run_start))
        if kind == "always":
            return False
        if kind == "before_number":
            k = after
            while k < len(self._buf) and self._buf[k].isspace():
                k += 1
            if k >= len(self._buf):
                return None
            return not self._buf[k].isdigit()
        return True

    def _clause_boundary_kind(self, pos: int) -> bool | None:
        """Can the clause punctuation at ``buf[pos]`` end the first chunk?

        ``None`` means the following character has not arrived yet.
        """
        buf = self._buf
        n = len(buf)
        if pos + 1 >= n:
            return None
        nxt = buf[pos + 1]
        if buf[pos] == "—":
            if nxt.isspace():
                return True
            return not (pos > 0 and buf[pos - 1].isdigit() and nxt.isdigit())
        # A comma, semicolon or colon inside a number ("$1,200", "3:30") is not
        # followed by whitespace, so whitespace is the safety condition.
        return bool(nxt.isspace())

    def _word_cap_cut(self) -> int | None:
        """Cut after the twelfth word of the first chunk, or None while unknown."""
        matches = list(_TOKEN_RE.finditer(self._buf))
        limit = self._first_chunk_max_words
        if len(matches) < limit:
            return None
        token = matches[limit - 1]
        if token.end() >= len(self._buf):
            # The twelfth word is still streaming; wait until it is complete.
            return None
        index = limit - 1
        while index + 1 < len(matches):
            nxt = matches[index + 1]
            if nxt.end() >= len(self._buf):
                # The next word is still streaming and could complete a
                # protected pair ("(613) 555 0142").
                break
            if _pair_protected(matches[index].group(), nxt.group()):
                index += 1
            else:
                return matches[index].end()
        if _could_protect_with_next(matches[index].group()):
            # Wait until enough of the next word is visible to decide.
            return None
        return matches[index].end()
