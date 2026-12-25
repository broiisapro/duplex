"""Temporary: the phone suite at 0, 2 and 5 % loss, keeping the sound the agent hears."""
import asyncio, contextlib, json, os, statistics
from dataclasses import replace
from pathlib import Path
import numpy as np, soundfile as sf, yaml
import sys; sys.path.insert(0, str(Path(__file__).parent))
from test_phone_call import *  # noqa: F403
from test_phone_call import containers  # noqa: F401
OUT = Path(os.environ.get("RUNNER_TEMP", "/nowhere")) / "on-demand" / "heard"
class Stream:
    def __init__(s, inner, keep): s.i, s.k, s.now = inner, keep, []
    async def push(s, f): s.now.append(f.pcm.copy()); await s.i.push(f)
    def events(s): return s.i.events()
    async def finalize(s, *a, **k):
        if s.now: s.k.append(np.concatenate(s.now))
        s.now = []
        return await s.i.finalize(*a, **k)
    async def aclose(s): await s.i.aclose()
    def __getattr__(s, n): return getattr(s.i, n)
class Ears:
    def __init__(s, inner): s.i, s.k = inner, []
    def open(s, sid): return Stream(s.i.open(sid), s.k)
    def __getattr__(s, n): return getattr(s.i, n)
from duplex_eval.noise import noise_from_spec
from duplex_eval.synth import EXPORT_DIRS
SPEECH_DBFS = -23.2
#: name: (loss, in a row, noise, dB below the speech)
SETS = {
    "loss": {"clean": (0, None, None, 0), "row5": (0.05, 5, None, 0), "row10": (0.10, 5, None, 0)},
    "noise": {"pink10": (0, None, "pink", 10), "crowd10": (0, None, "babble", 10), "crowd5": (0, None, "babble", 5), "crowd10row5": (0.05, 5, "babble", 10)},
}
async def one(name, cond, how, seed, credentials, settings, clock):
    loss, row, kind, snr = how
    sc = load_scenario_file(str(INFRA.parent / f"evals/scenarios/{name}.yaml"))
    says = tuple(t.say for t in sc.turns if t.say.strip())
    e = (await load_engines(settings, "fake")).with_fake_scripts(FakeScripts(says)); ears = Ears(e.asr)
    e = replace(e, asr=ears, llm_factory=lambda: ScriptedProvider([[TextDelta("All right, I have noted that down for you now."), Done({}, "stop")]] * 20))
    m = SessionManager(e, settings, clock=clock, credentials=credentials, recording_root=None)
    from duplex_eval import sip_caller
    made = []; real = sip_caller.PhoneChannel
    bed = noise_from_spec(f"{kind}@{SPEECH_DBFS - snr}dB", 16000 * 130, seed=seed) if kind else None
    class Seen(real):
        def __init__(s, *a, **k): super().__init__(*a, **k); made.append(s); s.at = 0
        async def send_audio(s, f):
            if bed is not None:
                f = replace(f, pcm=np.clip(f.pcm.astype(np.int32) + bed[s.at:s.at + 320], -32768, 32767).astype(np.int16)); s.at = (s.at + 320) % (len(bed) - 320)
            await super().send_audio(f)
    sip_caller.PhoneChannel = Seen
    async with LiveKitRooms(credentials) as rooms:
        h = asyncio.create_task(phone_host(m, rooms, clock, say=lambda _: None).run())
        try: r = await SipCaller(credentials, port=SIP_PORT, loss=loss, in_a_row=row, seed=seed).run(sc, CallerSynth(None, DEFAULT_CACHE_DIR, export_dir=EXPORT_DIRS), timeout_s=110)
        finally:
            sip_caller.PhoneChannel = real; h.cancel()
            with contextlib.suppress(asyncio.CancelledError): await h
            await m.aclose()
    c = measure_call(r, sc); ch = made[0]
    for i, pcm in enumerate(ears.k): sf.write(OUT / f"{name}__{cond}__{seed}__{i}.flac", pcm, 16000)
    return {"scenario": name, "cond": cond, "seed": seed, "said": says, "ended": r.ended_reason, "errors": r.errors, "leak": c.session_leak, "disclosure": c.disclosure_seen, "v2v": c.v2v_ms, "heard_s": [round(len(p)/16000, 2) for p in ears.k], "sent": ch._sent, "withheld": ch.withheld}
@pytest.mark.parametrize("which", list(SETS))
async def test_line(containers, which):  # noqa: F811
    OUT.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env({"DUPLEX_PORT_BASE": ENV["DUPLEX_PORT_BASE"]}); credentials = LiveKitCredentials.from_settings(settings, env={}); clock = MonotonicClock()
    await set_up_phone(credentials); rows = []
    names = sorted(f.stem for g in ("booking_*", "cancel_*", "faq_*", "guardrail_*", "reschedule_*") for f in (INFRA.parent / "evals/scenarios").glob(g + ".yaml"))
    clips = {(c["voice"], c["text"]) for d in EXPORT_DIRS for c in json.loads((d / "manifest.json").read_text())["clips"].values()}
    use = []
    for n in names:
        sc = load_scenario_file(str(INFRA.parent / f"evals/scenarios/{n}.yaml"))
        if sc.turns and all(t.say.strip() and t.noise is None and (sc.caller_voice, t.say) in clips for t in sc.turns): use.append(n)
    print("SCENARIOS", len(use), use)
    for name in use:
        for cond, how in SETS[which].items():
            try: row = await one(name, cond, how, 1, credentials, settings, clock)
            except BaseException as x: row = {"scenario": name, "cond": cond, "seed": 1, "broke": repr(x)[:400]}
            rows.append(row); print("ROW", json.dumps(row), flush=True); (OUT / "rows.json").write_text(json.dumps(rows))
