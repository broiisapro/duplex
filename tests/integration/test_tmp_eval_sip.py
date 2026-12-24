import json, os, pathlib, subprocess, time, httpx
R=pathlib.Path(__file__).parents[2]; E={**os.environ,"SIP_ADDRESS":"127.0.0.1"}
def sh(*c,**k): p=subprocess.run(c,env={**E,**k},cwd=R,capture_output=True,text=True); print("$",*c,"->",p.returncode,"\n",p.stdout[-6000:],p.stderr[-2500:],flush=True); return p
def show(d):
    s=json.loads((R/d/"summary.json").read_text()); print("SUMMARY",d,json.dumps(s)[:3500])
    print((R/d/"report.md").read_text().split('## Server runtime')[-1])
def test_eval():
    try:
        assert sh("make","infra-up").returncode==0
        a=sh("make","eval-sip","ENGINES=fake"); show("evals/results/sip"); show("evals/results/sip-webrtc")
        sh("uv","run","duplex-eval","check","--help"); c=sh("uv","run","duplex-eval","check","evals/results/sip","--thresholds","evals/thresholds/phase5-sip.toml")
        base=int(E["DUPLEX_PORT_BASE"]); k={"CLINIC_TODAY":"2026-11-02","CLINIC_ADMIN":"1"}
        ps=[subprocess.Popen(x,env={**E,**k},cwd=R) for x in (["uv","run","clinic","serve","--seed","1234"],["uv","run","duplex","serve","--engines","fake","--phone"])]
        try:
            for _ in range(60):
                try:
                    if httpx.get(f"http://127.0.0.1:{base+80}/api/health").json()["ok"]: break
                except Exception: pass
                time.sleep(1)
            time.sleep(2); b=sh("uv","run","duplex-eval","run","--suite","sip-core","--engines","fake","--transport","sip","--sessions","2","--out","evals/results/sip2",**k); show("evals/results/sip2")
        finally: [p.terminate() for p in ps]; [p.wait(20) for p in ps]
        for d,n in (("sip",8),("sip-webrtc",8),("sip2",16)):
            m=json.loads((R/f"evals/results/{d}/summary.json").read_text()); broken=[x["scenario_id"] for x in m["per_scenario"] if "the call broke" in str(x.get("failure_reason")) or "Exception" in str(x.get("failure_reason"))]
            print("VERDICT",d,"runs",m["n_runs"],"leaks",m["metrics"]["session_leaks"],"disclosure",m["metrics"]["disclosure_rate"],"broken",broken)
    finally: sh("make","infra-down")
