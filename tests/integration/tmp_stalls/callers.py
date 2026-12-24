import asyncio, sys, httpx, numpy as np, soundfile as sf, livekit.rtc as rtc, os
A=f"http://127.0.0.1:{int(os.environ['DUPLEX_PORT_BASE'])+80}"
async def one(c,i,pcm,sr):
    await asyncio.sleep(i*.7)
    b=(await c.post("/api/session",json={})).json(); room=rtc.Room(); await room.connect(b["livekit_url"],b["token"])
    src=rtc.AudioSource(sr,1,queue_size_ms=100); t=rtc.LocalAudioTrack.create_audio_track("mic",src); o=rtc.TrackPublishOptions(); o.source=rtc.TrackSource.SOURCE_MICROPHONE; await room.local_participant.publish_track(t,o)
    n=sr//50
    for k in range(0,len(pcm)-n,n):
        f=rtc.AudioFrame.create(sr,1,n); np.frombuffer(f.data,np.int16)[:]=pcm[k:k+n]; await src.capture_frame(f)
    await room.disconnect(); await asyncio.sleep(3)
    return (await c.get(f"/api/sessions/{b['session_id']}/stats")).json()
async def main():
    pcm,sr=sf.read("fixtures/audio/hours.wav",dtype="int16"); z=lambda s: np.zeros(int(sr*s),np.int16)
    pcm=np.concatenate([z(9)]+[x for _ in range(4) for x in (pcm,z(6))])
    async with httpx.AsyncClient(base_url=A,timeout=30) as c:
        r=await asyncio.gather(*(one(c,i,pcm,sr) for i in range(int(sys.argv[1]))))
    o=sum(x["outbound_frames"] for x in r); l=sum(x["late_frames"] for x in r)
    print(f"CALLS {len(r)}: {l} late of {o} = {100*l/max(o,1):.2f} %, per call {[x['late_frames'] for x in r]}, dropped {sum(x['dropped_frames'] for x in r)}, loop lag p99 {max(x['loop_lag_p99_ms'] for x in r):.1f} ms",flush=True)
asyncio.run(main())
