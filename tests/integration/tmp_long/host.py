"""duplex host --public, printing its open files, tasks and memory on SIGUSR1."""
import asyncio, os, signal, sys
from duplex.server.public_host import PublicHost
loops=[]; run=PublicHost.run
async def spy(self): loops.append(asyncio.get_running_loop()); await run(self)
PublicHost.run=spy
def say(*_):
    st=dict(l.split(":",1) for l in open("/proc/self/status") if ":" in l)
    print("STAT",len(os.listdir("/proc/self/fd"))-1,len(asyncio.all_tasks(loops[0])),int(st["VmRSS"].split()[0])//1024,st["Threads"].strip(),flush=True)
signal.signal(signal.SIGUSR1,say)
from duplex.cli import main
sys.argv=["duplex","host","--public","--engines","fake"]; main()
