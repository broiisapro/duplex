"""Turn-taking helpers.

Wave 02 ships the deterministic classifiers that keep backchannels from
cancelling a turn and that gate irreversible tool calls on a clear "yes".
"""

from duplex.turn.affirm import Affirmation, classify_affirmation
from duplex.turn.backchannel import BackchannelClassifier

__all__ = ["Affirmation", "BackchannelClassifier", "classify_affirmation"]
