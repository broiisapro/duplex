import signal, asyncio, collections, sys, threading, time, traceback
beat=[time.monotonic()]; hits=collections.Counter(); worst=collections.defaultdict(float); main_id=threading.main_thread().ident; stop=[False]; spans=[]
def name(fr):
    st=traceback.extract_stack(fr); own=[f for f in st if "/src/" in f.filename or "livekit/rtc" in f.filename or "onnx" in f.filename]
    return " < ".join(f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}" for f in reversed((own or st)[-3:]))
def watcher():
    cur=None
    while not stop[0]:
        time.sleep(.004); late=time.monotonic()-beat[0]
        if late>.020:
            n=name(sys._current_frames()[main_id]); hits[n]+=1; worst[n]=max(worst[n],late*1000); cur=max(cur or 0,late)
        elif cur: spans.append(cur*1000); cur=None
async def pulse():
    while True: beat[0]=time.monotonic(); await asyncio.sleep(.005)
def report(tag=''):
    s=sorted(spans,reverse=True); print(f"\n{tag} STALLS >20 ms: {len(s)}, worst {[round(x) for x in s[:8]]}")
    for n,c in hits.most_common(12): print(f"  {c:4} samples, up to {worst[n]:5.0f} ms  {n}")
    hits.clear(); worst.clear(); spans.clear(); sys.stdout.flush()
signal.signal(signal.SIGUSR1, lambda *_: report("SO FAR"))
from duplex.telemetry.loop_lag import LoopLagMonitor
o=LoopLagMonitor.start
def start(self): o(self); self._pulse=asyncio.get_running_loop().create_task(pulse())
LoopLagMonitor.start=start; threading.Thread(target=watcher,daemon=True).start()
from duplex.cli import main
sys.argv=["duplex","serve","--engines","fake"]
def _term(*_): raise KeyboardInterrupt
signal.signal(signal.SIGTERM,_term)
try: main()
finally: report()
