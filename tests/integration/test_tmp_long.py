import asyncio, http.server, importlib.util, json, os, pathlib, re, secrets, signal, subprocess, sys, threading, time
import httpx, numpy as np, pytest, soundfile as sf
from livekit import api, rtc
R=pathlib.Path(__file__).parents[2]; MIN=float(os.environ.get("LONG_MINUTES","30"))
def verdict(rows,limits):
    """rows: (minute, calls, files, tasks, rss, ...). Same idea as the soak tool: lowest reading per third."""
    for r in rows: print("SAMPLE",*r,flush=True)
    rows=rows[1:]; n=len(rows); bad=[]
    for i,(name,limit) in enumerate(limits,2):
        v=[r[i] for r in rows]; lo=[min(v[:n//3]),min(v[n//3:2*n//3]),min(v[2*n//3:])]; rise=3*min(lo[1]-lo[0],lo[2]-lo[1]); print("TREND",name,"first",v[0],"last",v[-1],"max",max(v),"lows",lo,"rise",rise,"limit",limit); bad+= [name] if rise>limit else []
    assert not bad,bad
def test_host(tmp_path):
    port=int(os.environ["DUPLEX_PORT_BASE"])+880; beats=[]
    class W(http.server.BaseHTTPRequestHandler):
        def do_POST(self): beats.append((self.path,self.headers.get("authorization"),time.monotonic())); self.send_response(204); self.end_headers()
        def log_message(self,*a): pass
    w=http.server.ThreadingHTTPServer(("127.0.0.1",0),W); threading.Thread(target=w.serve_forever,daemon=True).start()
    env={**os.environ,"LIVEKIT_URL":f"ws://127.0.0.1:{port}","LIVEKIT_API_KEY":"devkey","LIVEKIT_API_SECRET":"secret","DUPLEX_WORKER_URL":f"http://127.0.0.1:{w.server_port}","HEARTBEAT_SECRET":"x"*20}
    log=tmp_path/"host.log"; p=subprocess.Popen([sys.executable,"-u",str(R/"tests/integration/tmp_long/host.py")],env=env,stdout=log.open("w"),stderr=subprocess.STDOUT)
    def stat():
        n=log.read_text().count("STAT "); p.send_signal(signal.SIGUSR1)
        for _ in range(50):
            time.sleep(.1); t=re.findall(r"STAT (\d+) (\d+) (\d+) (\d+)",log.read_text())
            if len(t)>n: return tuple(map(int,t[-1]))
        raise AssertionError("no answer from the host")
    pcm,sr=sf.read(R/"fixtures/audio/hours.wav",dtype="int16"); pcm=np.concatenate([np.zeros(sr*3,np.int16),pcm,np.zeros(sr*4,np.int16)])
    async def call(stay):
        name="pub-"+secrets.token_hex(6); room=rtc.Room(); heard=asyncio.Event(); gone=asyncio.Event(); loud=[0]; tasks=[]
        async def listen(t):
            s=rtc.AudioStream(t)
            async for e in s:
                if np.abs(np.frombuffer(e.frame.data,np.int16).astype(int)).max()>300: loud[0]+=1; heard.set()
            await s.aclose()
        room.on("track_subscribed",lambda t,*_: tasks.append(asyncio.create_task(listen(t)))); room.on("disconnected",lambda *_: gone.set())
        tok=api.AccessToken("devkey","secret").with_identity("caller").with_grants(api.VideoGrants(room_join=True,room=name)).to_jwt(); t0=time.monotonic()
        await room.connect(env["LIVEKIT_URL"],tok); src=rtc.AudioSource(sr,1,queue_size_ms=100); o=rtc.TrackPublishOptions(); o.source=rtc.TrackSource.SOURCE_MICROPHONE
        await room.local_participant.publish_track(rtc.LocalAudioTrack.create_audio_track("mic",src),o); n=sr//50; k=0
        while k<len(pcm)-n and not gone.is_set():
            f=rtc.AudioFrame.create(sr,1,n); np.frombuffer(f.data,np.int16)[:]=pcm[k:k+n]; await src.capture_frame(f); k+=n
        cut=None
        if stay: await asyncio.wait_for(gone.wait(),200); cut=time.monotonic()-t0
        await room.disconnect()
        for t in tasks: t.cancel()
        await src.aclose(); return bool(loud[0]),cut
    async def main():
        rows=[]; calls=silent=0; cuts=[]; t0=time.monotonic(); r=0
        while time.monotonic()-t0<MIN*60:
            r+=1; res=await asyncio.gather(call(r%20==0),call(False)); calls+=2; silent+=sum(not h for h,_ in res); cuts+=[c for _,c in res if c]
            for _ in range(60):
                if log.read_text().count(" ended")>=calls: break
                await asyncio.sleep(.5)
            if r%4==0 or not rows: rows.append((round((time.monotonic()-t0)/60,1),calls,*await asyncio.to_thread(stat)))
        return rows,calls,silent,cuts
    try:
        for _ in range(60):
            if "heartbeat OK" in log.read_text(): break
            time.sleep(1)
        rows,calls,silent,cuts=asyncio.run(main()); t=log.read_text()
        gaps=[b[2]-a[2] for a,b in zip(beats,beats[1:])]
        print("HOST calls",calls,"silent",silent,"started",t.count(" started"),"ended",t.count(" ended"),"cuts",[round(c,1) for c in cuts],"beats",len(beats),"longest gap",round(max(gaps),1),"load",os.getloadavg())
        print("OTHER LINES",[l for l in t.splitlines() if not re.search(r"STAT|started$|ended$",l)][:20])
        verdict(rows,[("files",3),("tasks",3),("memory MB",20),("threads",3)]); assert silent==0 and p.poll() is None
    finally: p.send_signal(signal.SIGINT); print("exit",p.wait(30)); w.shutdown()
spec=importlib.util.spec_from_file_location("phone_call",R/"tests/integration/test_phone_call.py"); pc=importlib.util.module_from_spec(spec); sys.modules["phone_call"]=pc; spec.loader.exec_module(pc)
agent=pc.agent
def test_phone(agent):
    rows=[]; calls=silent=0; t0=time.monotonic(); box=lambda: subprocess.run(["docker","stats","--no-stream","--format","{{.Name}} {{.MemUsage}} pids {{.PIDs}}"],capture_output=True,text=True).stdout.replace("\n"," | ")
    print("BOXES start",box())
    while time.monotonic()-t0<MIN*60:
        p=pc.Phone(); p.call(); loud=p.listen(10); p.hang_up(); calls+=1; silent+=loud<=25
        pc._wait_for(lambda: pc._active()==0,15); p.signal.close(); p.sound.close()
        if calls%8==0 or calls==3:
            h=httpx.get(f"http://127.0.0.1:{pc.PORTS.agent}/api/health").json()["runtime"]; rows.append((round((time.monotonic()-t0)/60,1),calls,h["open_files"],h["tasks"],round(h["rss_mb"],1)))
    t=agent.read_text(); print("PHONE calls",calls,"silent",silent,"started",len(re.findall(r"phone: call \S+ started",t)),"ended",len(re.findall(r"phone: call \S+ ended",t)),"load",os.getloadavg()); print("BOXES end",box())
    print("OTHER LINES",[l for l in t.splitlines() if re.search("WARN|ERROR|Traceback|could not",l)][:15])
    verdict(rows,[("files",3),("tasks",3),("memory MB",20)]); assert silent==0
