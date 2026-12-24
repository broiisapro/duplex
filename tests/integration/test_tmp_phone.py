import asyncio, os, pathlib, re, socket, struct, subprocess, time, uuid
from livekit import api, rtc
R=pathlib.Path(__file__).parents[2]
E={**os.environ,"COMPOSE_PROJECT_NAME":"duplex-phone","LIVEKIT_SIGNAL_PORT":"21880","LIVEKIT_TCP_PORT":"21881","LIVEKIT_UDP_PORT":"21882","OTLP_GRPC_PORT":"21317","JAEGER_UI_PORT":"21686","SIP_PORT":"21060","SIP_RTP_PORTS":"21100-21119"}
F=["docker","compose","-f",str(R/"infra/compose.yml"),"-f",str(R/"infra/compose.sip.yml")]
IMG=re.search(r"livekit/sip:\S+",(R/"infra/compose.sip.yml").read_text()).group()
def sh(*c,**k):
    p=subprocess.run(c,env=E,capture_output=True,text=True,**k); print("$",*c[-6:],"->",p.returncode,"\n",(p.stdout+p.stderr)[-6000:],flush=True); return p
def test_phone():
    sh("docker","run","--rm","--entrypoint","sh",IMG,"-c","command -v wget curl nc bash; head -3 /etc/os-release; id; ls /")
    try:
        up=sh(*F,"up","-d","--wait","--wait-timeout","90"); sh(*F,"ps","-a"); sh("sh","-c","docker inspect duplex-phone-sip-1 --format '{{json .State.Health}}'")
        sh("docker","exec","duplex-phone-livekit-1","sh","-c","wget -S -O - http://127.0.0.1:8085/; netstat -lnup")
        asyncio.run(call())
        assert up.returncode==0
    finally: sh(*F,"logs","--no-color","sip"); sh(*F,"logs","--no-color","--tail","40","livekit"); sh(*F,"down","--volumes")
async def call():
    async with api.LiveKitAPI("http://127.0.0.1:21880","devkey","secret") as lk:
        t=await lk.sip.create_inbound_trunk(api.CreateSIPInboundTrunkRequest(trunk=api.SIPInboundTrunkInfo(name="clinic",numbers=["clinic"]))); print(t)
        d=await lk.sip.create_dispatch_rule(api.CreateSIPDispatchRuleRequest(dispatch_rule=api.SIPDispatchRuleInfo(name="clinic",trunk_ids=[t.sip_trunk_id],hide_phone_number=True,rule=api.SIPDispatchRule(dispatch_rule_callee=api.SIPDispatchRuleCallee(room_prefix="sip-",randomize=True))))); print(d)
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.bind(("127.0.0.1",0)); s.setblocking(False); me=s.getsockname()[1]
        m=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); m.bind(("127.0.0.1",0)); m.setblocking(False); mp=m.getsockname()[1]
        loop=asyncio.get_running_loop(); cid=uuid.uuid4().hex; tag=uuid.uuid4().hex[:8]
        sdp=f"v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\nm=audio {mp} RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\na=ptime:20\r\na=sendrecv\r\n"
        def msg(meth,cseq,to="",body="",uri="sip:clinic@127.0.0.1:21060"):
            return (f"{meth} {uri} SIP/2.0\r\nVia: SIP/2.0/UDP 127.0.0.1:{me};rport;branch=z9hG4bK{uuid.uuid4().hex[:10]}\r\nMax-Forwards: 70\r\nFrom: <sip:+15145550123@127.0.0.1>;tag={tag}\r\nTo: <sip:clinic@127.0.0.1>{to}\r\nCall-ID: {cid}\r\nCSeq: {cseq} {meth}\r\nContact: <sip:+15145550123@127.0.0.1:{me}>\r\n"+("Content-Type: application/sdp\r\n" if body else "")+f"Content-Length: {len(body)}\r\n\r\n{body}").encode()
        sip=("127.0.0.1",21060); s.sendto(msg("INVITE",1,body=sdp),sip); ok=None; end=time.monotonic()+20
        room=None
        async def agent():
            for _ in range(60):
                rs=(await lk.room.list_rooms(api.ListRoomsRequest())).rooms
                if rs:
                    print("ROOMS",[r.name for r in rs]); name=rs[0].name; r=rtc.Room()
                    r.on("track_subscribed",lambda t,p,q: print("AGENT hears a track from",q.identity,q.name,dict(q.attributes)))
                    await r.connect("ws://127.0.0.1:21880",api.AccessToken("devkey","secret").with_identity("agent").with_grants(api.VideoGrants(room_join=True,room=name)).to_jwt())
                    src=rtc.AudioSource(24000,1); await r.local_participant.publish_track(rtc.LocalAudioTrack.create_audio_track("a",src))
                    import numpy as np
                    for k in range(250):
                        f=rtc.AudioFrame.create(24000,1,480); np.frombuffer(f.data,np.int16)[:]=(9000*np.sin(2*np.pi*440*(np.arange(480)+480*k)/24000)).astype(np.int16); await src.capture_frame(f)
                    print("PARTICIPANTS",[(p.identity,p.name,p.metadata) for p in r.remote_participants.values()]); return r
                await asyncio.sleep(.25)
            print("no room")
        ag=asyncio.create_task(agent())
        while time.monotonic()<end:
            try: data=await asyncio.wait_for(loop.sock_recv(s,65535),end-time.monotonic())
            except TimeoutError: print("no final answer"); break
            text=data.decode(); print("SIP <",text.split("\r\n")[0])
            if text.startswith("SIP/2.0 2"): ok=text; break
            if re.match(r"SIP/2.0 [3-6]",text): print(text); break
        if ok:
            print(ok); to=";tag="+re.search(r"(?im)^To:.*tag=([^;\s]+)",ok)[1]; s.sendto(msg("ACK",1,to),sip)
            host=re.search(r"c=IN IP4 (\S+)",ok)[1]; port=int(re.search(r"m=audio (\d+)",ok)[1]); got=0; loud=0
            for k in range(300):
                m.sendto(struct.pack("!BBHII",0x80,0,k,k*160,7)+bytes([0xff if (k//10)%2 else 0x20])*160,(host,port)); await asyncio.sleep(.02)
                try:
                    while True: d=m.recv(2048); got+=1; loud+=len(set(d[12:]))>8
                except BlockingIOError: pass
            print(f"RTP got {got} packets, {loud} with sound"); s.sendto(msg("BYE",2,to),sip); await asyncio.sleep(2)
        await asyncio.wait_for(ag,20); print("rooms after",[r.name for r in (await lk.room.list_rooms(api.ListRoomsRequest())).rooms])
        assert ok and loud>50
