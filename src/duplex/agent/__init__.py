"""The agent's session core and its prompt constants.

``prompts.py`` holds the spoken constants every surface shares; ``state.py``
holds the turn state machine; playback, history and the session loop land in
later issues and other workstreams.
"""

from duplex.agent.state import (
    LEGAL_TRANSITIONS,
    StateChange,
    TurnInput,
    TurnStateMachine,
)

__all__ = [
    "LEGAL_TRANSITIONS",
    "StateChange",
    "TurnInput",
    "TurnStateMachine",
]
