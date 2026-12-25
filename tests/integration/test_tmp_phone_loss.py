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
async def one(name, loss, seed, credentials, settings, clock):
    sc = load_scenario_file(str(INFRA.parent / f"evals/scenarios/{name}.yaml"))
    says = tuple(t.say for t in sc.turns if t.say.strip())
    e = (await load_engines(settings, "fake")).with_fake_scripts(FakeScripts(says)); ears = Ears(e.asr)
    e = replace(e, asr=ears, llm_factory=lambda: ScriptedProvider([[TextDelta("All right, I have noted that down for you now."), Done({}, "stop")]] * 12))
    m = SessionManager(e, settings, clock=clock, credentials=credentials, recording_root=None)
    from duplex_eval import sip_caller
    made = []; real = sip_caller.PhoneChannel
    class Seen(real):
        def __init__(s, *a, **k): super().__init__(*a, **k); made.append(s)
    sip_caller.PhoneChannel = Seen
    async with LiveKitRooms(credentials) as rooms:
        h = asyncio.create_task(phone_host(m, rooms, clock, say=lambda _: None).run())
        try: r = await SipCaller(credentials, port=SIP_PORT, loss=loss, seed=seed).run(sc, CallerSynth(None, DEFAULT_CACHE_DIR, export_dir=DEFAULT_EXPORT_DIR), timeout_s=110)
        finally:
            sip_caller.PhoneChannel = real; h.cancel()
            with contextlib.suppress(asyncio.CancelledError): await h
            await m.aclose()
    c = measure_call(r, sc); ch = made[0]
    for i, pcm in enumerate(ears.k): sf.write(OUT / f"{name}__{int(loss*100)}__{seed}__{i}.flac", pcm, 16000)
    return {"scenario": name, "loss": loss, "seed": seed, "said": says, "ended": r.ended_reason, "errors": r.errors, "leak": c.session_leak, "disclosure": c.disclosure_seen, "v2v": c.v2v_ms, "heard_s": [round(len(p)/16000, 2) for p in ears.k], "sent": ch._sent, "withheld": ch.withheld, "missing_in": ch.lost_packets, "false_pause": getattr(c, "false_pause_rate", None)}
async def test_loss(containers):  # noqa: F811
    OUT.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env({"DUPLEX_PORT_BASE": ENV["DUPLEX_PORT_BASE"]}); credentials = LiveKitCredentials.from_settings(settings, env={}); clock = MonotonicClock()
    await set_up_phone(credentials); rows = []
    for name in yaml.safe_load((INFRA.parent / "evals/suites/sip-core.yaml").read_text())["scenarios"]:
        for loss in (0.0, 0.02, 0.05):
            for seed in (1, 2, 3):
                try: row = await one(name, loss, seed, credentials, settings, clock)
                except BaseException as x: row = {"scenario": name, "loss": loss, "seed": seed, "broke": repr(x)[:400]}
                rows.append(row); print("ROW", json.dumps(row), flush=True)
    (OUT / "rows.json").write_text(json.dumps(rows))
    for loss in (0.0, 0.02, 0.05):
        g = [r for r in rows if r["loss"] == loss and "broke" not in r]; v = [x for r in g for x in r["v2v"]]
        print("SUM", loss, "calls", len(g), "broke", sum(r["loss"] == loss and "broke" in r for r in rows), "disclosure", sum(bool(r["disclosure"]) for r in g), "leaks", sum(r["leak"] for r in g), "errors", sum(bool(r["errors"]) for r in g), "turns said", sum(len(r["said"]) for r in g), "heard", sum(len(r["heard_s"]) for r in g), "withheld %", round(100*sum(sum(r["withheld"]) for r in g)/max(1, sum(r["sent"]+r["withheld"][1]+1 for r in g)), 2), "v2v p50", round(statistics.median(v)) if v else None, "max", round(max(v)) if v else None, "n", len(v))
