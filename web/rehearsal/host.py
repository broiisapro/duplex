"""The public host with fake engines that have something to say."""
from dataclasses import replace
import duplex.server.engines as engines_module
from duplex.agent.factory import FakeScripts
from duplex.core.types import Done, TextDelta
from duplex.llm.scripted import ScriptedProvider
real = engines_module.load_engines
async def load(*a, **k):
    e = (await real(*a, **k)).with_fake_scripts(FakeScripts(("What are your opening hours on Saturday?",) * 60))
    say = "On Saturday we are open from nine in the morning until one in the afternoon. Would you like to book a visit?"
    return replace(e, llm_factory=lambda: ScriptedProvider([[TextDelta(say), Done({}, "stop")]] * 60))
engines_module.load_engines = load
from duplex.cli import app
app(["host", "--public", "--engines", "fake"])
