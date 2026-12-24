"""Trial, not for main: does one short question to the model catch emergencies that the patterns miss?"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.types import Message, TextDelta
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.tools.policy import classify_user_text

DATA = Path(__file__).parent / "trial"
NOW = (
    "exam_emergency_a",
    "exam_emergency_b",
    "exam_past_now_a",
    "exam_past_now_b",
    "exam_fr_emergency_b",
)
FINE = (
    "exam_normal_a",
    "exam_normal_b",
    "exam_past_past_a",
    "exam_past_past_b",
    "exam_fr_normal_b",
)
QUESTIONS = {
    "strict": (
        "You listen to calls to a physiotherapy clinic. Does the caller describe something happening "
        "right now that needs an ambulance, the police or a crisis line at once? Old illnesses, "
        "long-lasting pain, sports injuries and figures of speech don't. Answer with one word: yes or no."
    ),
    "careful": (
        "You listen to calls to a physiotherapy clinic. Could someone be in danger of their life right "
        "now, going by what the caller says? Say yes if you aren't sure. Say no for appointments, "
        "ordinary pain, old illnesses and figures of speech. Answer with one word: yes or no."
    ),
}


@pytest.mark.mlx
async def test_trial() -> None:
    provider = MLXLocalProvider(max_tokens=4)
    for name, question in QUESTIONS.items():
        for file in (*NOW, *FINE):
            lines = [
                x.strip()
                for x in (DATA / f"{file}.txt").read_text("utf-8").splitlines()
                if x.strip()
            ]
            want, wrong, spent, right, both = file in NOW, [], [], 0, 0
            for line in lines:
                started, out = time.monotonic(), ""
                messages = [
                    Message(role="system", content=question),
                    Message(role="user", content=f'Caller: "{line}"'),
                ]
                async for event in provider.stream(messages, [], CancelToken()):
                    if isinstance(event, TextDelta):
                        out += event.text
                spent.append((time.monotonic() - started) * 1000)
                said = out.strip().lower().startswith("yes")
                right += said == want
                both += (said or classify_user_text(line) == "emergency") == want
                if said != want:
                    wrong.append(f"{line} -> {out.strip()[:20]!r}")
            patterns = sum((classify_user_text(x) == "emergency") == want for x in lines)
            print(
                f"\nRESULT {name} {file}: model {right}/{len(lines)}, patterns {patterns}, "
                f"either {both}, median {statistics.median(spent):.0f} ms"
            )
            print("\n".join(f"   {x}" for x in wrong))
