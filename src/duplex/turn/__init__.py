"""Turn-taking helpers.

Classifiers that keep backchannels from cancelling a turn and gate
irreversible tool calls on a clear "yes", plus the end-of-turn components:
the numpy Whisper features and Smart Turn detector, and the endpointer that
combines VAD silence with the detector.
"""

from duplex.turn.affirm import Affirmation, classify_affirmation
from duplex.turn.backchannel import BackchannelClassifier
from duplex.turn.endpointer import EndOfTurn, Endpointer, EndpointerConfig

__all__ = [
    "Affirmation",
    "BackchannelClassifier",
    "EndOfTurn",
    "Endpointer",
    "EndpointerConfig",
    "classify_affirmation",
]
