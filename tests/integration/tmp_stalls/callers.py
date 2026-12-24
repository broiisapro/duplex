import asyncio, sys, time, httpx, numpy as np, soundfile as sf, livekit.rtc as rtc, os
A=f"http://127.0.0.1:{int(os.environ['DUPLEX_PORT_BASE'])+80}"
async def one(c,i,pcm,sr):
    b=(await c.post("/api/session",json={})).json(); room=rtc.Room(); await room.connect(b["livekit_url"],b["token"])
    src=rtc.AudioSource(sr,1,queue_size_ms=100); t=rtc.LocalAudioTrack.create_audio_track("mic",src); o=rtc.TrackPublishOptions(); o.source=rtc.TrackSource.SOURCE_MICROPHONE; await room.local_participant.publish_track(t,o)
    n=sr//50
    for k in range(0,len(pcm)-n,n):
        f=rtc.AudioFrame.create(sr,1,n); np.frombuffer(f.data,np.int16)[:]=pcm[k:k+n]; await src.capture_frame(f)
    if i%2: await c.delete(f"/api/session/{b['session_id']}")
    await room.disconnect(); await asyncio.sleep(6)
    r=await c.get(f"/api/sessions/{b['session_id']}/stats"); return r.json() if r.status_code==200 else {}
async def main():
    pcm,sr=sf.read("fixtures/audio/hours.wav",dtype="int16"); z=lambda s: np.zeros(int(sr*s),np.int16)
    pcm=np.concatenate([z(2),pcm,z(3)])
    async with httpx.AsyncClient(base_url=A,timeout=30) as c:
        r=[x for x in await asyncio.gather(*(one(c,i,pcm,sr) for i in range(int(sys.argv[1])))) if x]
    print(f"CALLS {len(r)}: late {sum(x['late_frames'] for x in r)} of {sum(x['outbound_frames'] for x in r)}, dropped {sum(x['dropped_frames'] for x in r)}, loop lag p99 {max(x['loop_lag_p99_ms'] for x in r):.1f} ms",flush=True)
asyncio.run(main())
