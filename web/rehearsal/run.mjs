import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { createWriteStream, rmSync } from "node:fs";
import { join, extname } from "node:path";
import { chromium } from "@playwright/test";
const ROOT = process.env.REPO, OUT = process.env.OUT, LK = process.env.LIVEKIT_SIGNAL_PORT, SITE_PORT = 20555, WPORT = 20787;
const ONLY = (process.env.ONLY ?? "").split(",").filter(Boolean);
const WORKER = `http://127.0.0.1:${WPORT}`, SITE = `http://127.0.0.1:${SITE_PORT}`, SECRET = "rehearsal-heartbeat";
const T0 = Date.now(), at = () => ((Date.now() - T0) / 1000).toFixed(1).padStart(6);
const say = (...x) => console.log(at(), ...x), sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await mkdir(OUT, { recursive: true });
const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json" };
createServer(async (q, r) => { try { const p = new URL(q.url, SITE).pathname; const f = join(ROOT, "web/dist-public", p === "/" ? "index.html" : p); const b = await readFile(f); r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" }); r.end(b); } catch { r.writeHead(404); r.end(); } }).listen(SITE_PORT, "127.0.0.1");
function run(name, cmd, args, cwd, env) {
  const log = createWriteStream(join(OUT, `${name}.log`), { flags: "a" });
  const p = spawn(cmd, args, { cwd, env: { ...process.env, ...env }, detached: true, stdio: ["ignore", "pipe", "pipe"] });
  const seen = (b) => { log.write(b); for (const l of b.toString().split("\n")) if (name === "host" && l.trim()) say("   [host]", l.trim().slice(0, 200)); };
  p.stdout.on("data", seen); p.stderr.on("data", seen); return p;
}
const kill = (p, s = "SIGTERM") => new Promise((r) => { if (p.exitCode !== null || p.signalCode) return r(); p.on("exit", r); try { process.kill(-p.pid, s); } catch { r(); } });
let shift = 0, worker, host;
async function startWorker() {
  worker = run("worker", "pnpm", ["exec", "wrangler", "dev", "--ip", "127.0.0.1", "--port", String(WPORT), "--persist-to", join(OUT, "../wstate"), "--var", `ALLOWED_ORIGIN:${SITE}`, `DAY_SHIFT_MS:${shift}`, `LIVEKIT_URL:ws://127.0.0.1:${LK}`, "LIVEKIT_API_KEY:devkey", "LIVEKIT_API_SECRET:secret", "TURNSTILE_SECRET:1x0000000000000000000000000000000AA", `HEARTBEAT_SECRET:${SECRET}`], join(ROOT, "infra/worker"), { CI: "1", WRANGLER_SEND_METRICS: "false" });
  for (let i = 0; i < 90; i++) { try { if ((await fetch(`${WORKER}/status`)).ok) return; } catch {} await sleep(1000); }
  throw new Error("the Worker did not start");
}
async function startHost(wait = true) {
  host = run("host", "uv", ["run", "python", "web/rehearsal/host.py"], ROOT, { LIVEKIT_URL: `ws://127.0.0.1:${LK}`, LIVEKIT_API_KEY: "devkey", LIVEKIT_API_SECRET: "secret", DUPLEX_WORKER_URL: WORKER, HEARTBEAT_SECRET: SECRET });
  if (!wait) return;
  for (let i = 0; i < 90; i++) { const s = await (await fetch(`${WORKER}/status`)).json(); if (s.live && s.last_heartbeat_s < 5) return; await sleep(500); }
  throw new Error("the host did not start");
}
const browser = await chromium.launch({ args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${ROOT}/fixtures/audio/hours.wav`, "--autoplay-policy=no-user-gesture-required"] });
class Visitor {
  static async open(name, ip = name, options = {}) {
    const v = new Visitor(); v.name = name; v.log = [];
    v.context = await browser.newContext({ viewport: { width: 900, height: 1000 }, ...options });
    v.page = await v.context.newPage();
    await v.page.route(`${WORKER}/**`, (route) => route.continue({ headers: { ...route.request().headers(), "x-visitor": ip } }));
    v.page.on("console", (m) => { if (["error", "warning"].includes(m.type())) say(`   [${name} console ${m.type()}]`, m.text().slice(0, 220)); });
    v.page.on("pageerror", (e) => say(`   [${name} page error]`, String(e).slice(0, 220)));
    await v.page.exposeFunction("__seen", (k, t) => { v.log.push([k, t, Date.now()]); say(`   [${name}] ${k}: ${t.slice(0, 230)}`); });
    await v.page.addInitScript(() => addEventListener("DOMContentLoaded", () => {
      const last = {};
      const look = () => { for (const [k, q] of [["headline", "#demo-state"], ["status", "#call-status"], ["button", "#call"], ["caller", "#caller-transcript"], ["agent", "#agent-transcript"], ["latency", "#latency"]]) { const e = document.querySelector(q); if (!e) continue; let t = e.offsetParent === null ? "(hidden)" : e.textContent.trim().replace(/\s+/g, " ") + (k === "button" && e.disabled ? " (disabled)" : ""); if (t !== last[k]) { last[k] = t; if (t && !(t === "(hidden)" && k !== "button")) window.__seen(k, t); } } };
      new MutationObserver(look).observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true }); look();
    }));
    await v.page.goto(SITE); return v;
  }
  text(q) { return this.page.locator(q).textContent(); }
  async until(q, re, s = 40) { const t = Date.now(); for (;;) { const x = (await this.text(q)) ?? ""; if (re.test(x)) return (Date.now() - t) / 1000; if (Date.now() - t > s * 1000) throw new Error(`${this.name}: ${q} never matched ${re} in ${s} s, it says "${x.slice(0, 160)}"`); await sleep(100); } }
  async ready(s = 45) { await this.page.waitForFunction(() => { const b = document.querySelector("#call"); return b && !b.disabled && b.textContent === "Start a call" && b.offsetParent !== null; }, null, { timeout: s * 1000 }); }
  async call() { await this.ready(); await this.page.click("#call"); }
  async shot(n) { await this.page.screenshot({ path: join(OUT, `${n}.png`), fullPage: true }); }
  async close() { await this.context.close(); }
}
const results = [];
async function part(id, title, f) {
  if (ONLY.length && !ONLY.includes(id)) return;
  console.log(`\n${at()} ===== ${id} · ${title}`);
  try { await f(); results.push([id, "ran"]); } catch (e) { results.push([id, "BROKE " + String(e).slice(0, 300)]); say("BROKE", String(e).slice(0, 500)); }
  for (const c of browser.contexts()) await c.close();
}
const free = async () => { await sleep(25_000); };
try {
  await startWorker();
  await part("A", "the page is open while the computer is off, then it comes on", async () => {
    const v = await Visitor.open("early"); await v.until("#demo-state", /Offline/); await v.shot("A1-offline"); await startHost(); say("host is online"); say("page noticed after", await v.until("#demo-state", /Live now/, 40), "s"); await v.ready(); await v.shot("A2-ready");
  });
  if (!host) await startHost();
  await part("B", "one visitor calls three times in a row, and a fourth time", async () => {
    const v = await Visitor.open("anna");
    for (let i = 1; i <= 3; i++) { await v.ready(); const t = Date.now(); await v.page.click("#call"); await v.until("#call-status", /On the call/, 40); say(`call ${i}: on the call after`, (Date.now() - t) / 1000, "s"); await v.until("#agent-transcript", /AI|assistant/i, 30); say(`call ${i}: first words after`, (Date.now() - t) / 1000, "s"); await sleep(12_000); await v.shot(`B${i}-on-the-call`); if (i < 3) { await v.page.click("#call"); await sleep(700); await v.shot(`B${i}-hung-up`); } else await v.page.click("#call"); }
    await v.call(); await v.until("#call-status", /3 calls|busy/i, 20); await v.shot("B4-refused"); await free();
  });
  await part("C", "two at once, a third is refused and tries again", async () => {
    const [a, b, c] = [await Visitor.open("ben"), await Visitor.open("cleo"), await Visitor.open("dina")];
    await Promise.all([a, b, c].map((v) => v.ready())); await a.page.click("#call"); await b.page.click("#call"); await a.until("#call-status", /On the call/); await b.until("#call-status", /On the call/); await sleep(4000);
    await c.page.click("#call"); await c.until("#call-status", /busy/i, 20); await c.shot("C1-busy"); await a.page.click("#call"); const t = Date.now(); say("ben hung up; dina tries again and again");
    for (;;) { await c.ready(); await c.page.click("#call"); await c.page.waitForFunction(() => /busy|On the call/i.test(document.querySelector("#call-status").textContent), null, { timeout: 40_000 }); if (/On the call/.test(await c.text("#call-status"))) break; if (Date.now() - t > 120_000) throw new Error("no free line for two minutes"); await sleep(1500); }
    say("dina got through after", (Date.now() - t) / 1000, "s"); await sleep(3000); await free();
  });
  await part("D", "both callers close their tabs; how long until a line is free", async () => {
    const a = await Visitor.open("emil"), b = await Visitor.open("fred"); await a.call(); await b.call(); await a.until("#call-status", /On the call/); await b.until("#call-status", /On the call/); await sleep(5000); const g = await Visitor.open("gina"); await g.ready();
    await a.close(); await b.close(); const t = Date.now(); say("both tabs closed");
    for (;;) { await g.ready(); await g.page.click("#call"); await g.page.waitForFunction(() => /busy|On the call/i.test(document.querySelector("#call-status").textContent), null, { timeout: 40_000 }); if (/On the call/.test(await g.text("#call-status"))) break; if (Date.now() - t > 120_000) throw new Error("no free line for two minutes"); await sleep(1500); }
    say("gina got through after", (Date.now() - t) / 1000, "s"); await sleep(3000); await free();
  });
  await part("E", "a call to its three-minute end", async () => {
    const v = await Visitor.open("hugo"); await v.call(); await v.until("#call-status", /On the call/); const t = Date.now(); await sleep(150_000); await v.shot("E1-late-in-the-call"); await v.until("#call-status", /limit|ended/, 60); say("ended after", (Date.now() - t) / 1000, "s"); await sleep(1500); await v.shot("E2-ended"); await free();
  });
  await part("F", "the host is killed during a call and started again", async () => {
    const v = await Visitor.open("ida"); await v.call(); await v.until("#call-status", /On the call/); await sleep(8000); say("KILL the host"); await kill(host, "SIGKILL"); const w = await Visitor.open("jan"); await sleep(15_000); await v.shot("F1-host-gone"); say("ida reads:", await v.text("#call-status"));
    await w.ready(); await w.page.click("#call"); say("jan calls while nobody is there"); await w.until("#call-status", /pick up|ended|Could not/, 40); await w.shot("F2-nobody-picks-up"); say("start the host again"); await startHost(false); await sleep(35_000); await v.shot("F3-host-back"); say("ida reads:", await v.text("#call-status"), "|", (await v.text("#agent-transcript")).replace(/\s+/g, " ").slice(-200)); await sleep(20_000); if (/Hang up/.test(await v.text("#call"))) await v.page.click("#call"); await free();
  });
  await part("G", "the host stays off: what does the page say, and when", async () => {
    const v = await Visitor.open("kim"); await v.ready(); say("KILL the host"); await kill(host, "SIGKILL"); say("page says offline after", await v.until("#demo-state", /Offline/, 130), "s"); await v.shot("G1-offline"); await startHost(); await v.until("#demo-state", /Live now/, 40);
  });
  await part("H", "the host is stopped with Ctrl-C during a call", async () => {
    const v = await Visitor.open("lea"); await v.call(); await v.until("#call-status", /On the call/); await sleep(6000); say("Ctrl-C"); await kill(host, "SIGINT"); await sleep(6000); await v.shot("H1-host-stopped"); say("lea reads:", await v.text("#call-status")); const st = await (await fetch(`${WORKER}/status`)).json(); say("Worker says", JSON.stringify(st), "; page says offline after", await v.until("#demo-state", /Offline/, 60), "more s"); await startHost(); await free();
  });
  await part("I", "midnight during a call", async () => {
    const now = new Date(); const midnight = new Date(now).setUTCHours(24, 0, 0, 0); shift = midnight - Date.now() - 75_000; await kill(worker); await startWorker(); await sleep(2000); const mid = midnight - shift; say("midnight in", (mid - Date.now()) / 1000, "s");
    await startHost0(); const v = await Visitor.open("mia"); await v.call(); await v.until("#call-status", /On the call/); say("on the call before midnight", (mid - Date.now()) / 1000); while (Date.now() < mid + 15_000) await sleep(500); say("15 s after midnight mia reads:", await v.text("#call-status")); await v.shot("I1-after-midnight"); await v.page.click("#call"); await v.ready(); await v.page.click("#call"); await v.until("#call-status", /On the call/, 40); say("mia calls again on the new day"); await v.page.click("#call");
    for (let i = 3; i <= 4; i++) { await sleep(1000); await v.ready(); await v.page.click("#call"); await v.page.waitForFunction(() => /busy|3 calls|On the call/i.test(document.querySelector("#call-status").textContent), null, { timeout: 40_000 }); say(`call ${i}:`, await v.text("#call-status")); if (/On the call/.test(await v.text("#call-status"))) await v.page.click("#call"); } await free();
  });
  await part("J", "no microphone, a reload during a call, a double click", async () => {
    const other = await chromium.launch({ args: ["--deny-permission-prompts"] }); const c = await other.newContext(); const p = await c.newPage(); await p.route(`${WORKER}/**`, (r) => r.continue({ headers: { ...r.request().headers(), "x-visitor": "nomic" } })); await p.goto(SITE); await p.waitForFunction(() => { const b = document.querySelector("#call"); return b && !b.disabled; }, null, { timeout: 45_000 }); await p.click("#call"); await sleep(2500); say("no microphone reads:", await p.textContent("#call-status")); await p.screenshot({ path: join(OUT, "J1-no-microphone.png") }); await other.close();
    const v = await Visitor.open("nora"); await v.call(); await v.until("#call-status", /On the call/); await sleep(3000); await v.page.reload(); say("reloaded"); await v.ready(); await v.page.click("#call"); await v.until("#call-status", /On the call|busy|3 calls/, 40); await sleep(2000); await v.page.click("#call"); await sleep(1500); await v.ready(); await v.page.dblclick("#call"); await sleep(5000); say("after a double click:", await v.text("#call-status")); if (/Hang up/.test(await v.text("#call"))) await v.page.click("#call"); await free();
  });
  await part("K", "the Worker goes away and comes back", async () => {
    const v = await Visitor.open("omar"); await v.call(); await v.until("#call-status", /On the call/); await sleep(3000); say("Worker off"); await kill(worker); await sleep(20_000); say("omar on the call reads:", await v.text("#call-status")); await v.page.click("#call"); say("after hanging up the page says offline after", await v.until("#demo-state", /Offline/, 40), "s"); await startWorker(); say("Worker back; page live after", await v.until("#demo-state", /Live now/, 60), "s");
  });
  await part("L", "a phone's narrow screen", async () => { const v = await Visitor.open("pia", "pia", { viewport: { width: 375, height: 740 }, isMobile: true, hasTouch: true }); await v.call(); await v.until("#call-status", /On the call/); await sleep(9000); await v.shot("L1-narrow"); await v.page.click("#call"); await sleep(500); });
} finally {
  console.log("\nRESULTS", JSON.stringify(results, null, 1)); await browser.close(); if (host) await kill(host, "SIGINT"); if (worker) await kill(worker);
}
async function startHost0() { for (let i = 0; i < 120; i++) { const s = await (await fetch(`${WORKER}/status`)).json(); if (s.live) return; await sleep(500); } }
process.exit(0);
