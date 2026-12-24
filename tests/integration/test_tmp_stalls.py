import os, pathlib, signal, subprocess, sys, time, httpx
H=pathlib.Path(__file__).parent/"tmp_stalls"
def test_stalls():
    base=int(os.environ["DUPLEX_PORT_BASE"]); srv=subprocess.Popen([sys.executable,"-u",str(H/"watch.py")])
    try:
        for _ in range(120):
            try: assert httpx.get(f"http://127.0.0.1:{base+80}/api/health").json()["ok"]; break
            except Exception: time.sleep(.5)
        print("load",os.getloadavg(),"cores",os.cpu_count(),flush=True); time.sleep(3); srv.send_signal(signal.SIGUSR1); time.sleep(1)
        for r in range(5):
            subprocess.run([sys.executable,str(H/"callers.py"),"8"],check=True); srv.send_signal(signal.SIGUSR1); time.sleep(1); print("round",r+1,"load",os.getloadavg(),flush=True)
    finally: srv.terminate(); srv.wait(20)
