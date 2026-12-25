import os, pathlib, shutil, subprocess
import pytest
R = pathlib.Path(__file__).parents[2]
def sh(*c, cwd=R, **e):
    p = subprocess.run(c, cwd=cwd, env={**os.environ, **e}, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT); print("$", *c, "->", p.returncode, "\n", p.stdout[-900000:] if "run.mjs" in c[-1] else p.stdout[-1500:], flush=True); return p.returncode
@pytest.mark.parametrize("only", ["A,B,C,D,E", "F,G,H,I,J,K,L"], ids=["firsthalf", "secondhalf"])
def test_rehearsal(only):
    out = pathlib.Path(os.environ["RUNNER_TEMP"]) / "on-demand" / "rehearsal"
    sh("node", "-v"); assert sh("npm", "install", "--global", "--prefix", os.environ["RUNNER_TEMP"] + "/npm", "pnpm@12.14.0") == 0
    path = os.environ["RUNNER_TEMP"] + "/npm/bin:" + os.environ["PATH"]; os.environ["PATH"] = path
    for d in ("web", "infra/worker"): assert sh("pnpm", "install", "--frozen-lockfile", cwd=R / d) == 0
    assert sh("pnpm", "exec", "playwright", "install", "chromium", cwd=R / "web") == 0
    assert sh("pnpm", "run", "build:public", cwd=R / "web", VITE_DEMO_WORKER_URL="http://127.0.0.1:20787", VITE_TURNSTILE_SITE_KEY="1x00000000000000000000AA") == 0
    ports = dict(l.split("=", 1) for l in subprocess.run(["sh", "infra/ports.sh"], cwd=R, capture_output=True, text=True).stdout.split() if "=" in l)
    clinic = subprocess.Popen(["uv", "run", "clinic", "serve", "--seed", "1234"], cwd=R)
    try: assert sh("node", "rehearsal/run.mjs", cwd=R / "web", REPO=str(R), OUT=str(out), ONLY=only, **ports) == 0
    finally: clinic.terminate(); clinic.wait(20)
