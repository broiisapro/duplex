// Playwright driver for the LiveKit browser participant spike (issue #19).
//
// Usage:
//   node --input-type=module spikes/livekit/browser/driver.mjs \
//     --mode publish|receive --page-url <url> [--wav <file>] \
//     --hold-ms <n> --out <json file>
//
// Chromium runs headless with fake media devices. For `publish` a WAV file is
// looped as the fake microphone input. Results are written as JSON to --out;
// the browser page exposes window.__state and window.__remoteTrack.

import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";

const require = createRequire(new URL("../../../web/package.json", import.meta.url));
const { chromium } = require("@playwright/test");

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 2) {
    args[argv[i].replace(/^--/, "")] = argv[i + 1];
  }
  return args;
}

const args = parseArgs(process.argv.slice(2));
const mode = args.mode;
const pageUrl = args["page-url"];
const holdMs = Number(args["hold-ms"] ?? "8000");
const outPath = args.out;

const launchArgs = [
  "--use-fake-ui-for-media-stream",
  "--use-fake-device-for-media-stream",
  "--autoplay-policy=no-user-gesture-required",
];
if (mode === "publish" && args.wav) {
  launchArgs.push(`--use-file-for-fake-audio-capture=${args.wav}`);
}

const browser = await chromium.launch({ headless: true, args: launchArgs });
const context = await browser.newContext({ permissions: ["microphone"] });
const page = await context.newPage();
page.on("console", (message) => console.error(`browser console: ${message.text()}`));
page.on("pageerror", (error) => console.error(`browser pageerror: ${error}`));

const started = Date.now();
await page.goto(pageUrl, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => window.__state !== undefined, null, { timeout: 15000 });
await page.waitForFunction(() => window.__state.connected || window.__state.error, null, {
  timeout: 20000,
});
if (mode === "publish") {
  await page.waitForFunction(() => window.__state.published || window.__state.error, null, {
    timeout: 15000,
  });
} else {
  await page.waitForFunction(() => window.__state.subscribed || window.__state.error, null, {
    timeout: 20000,
  });
}
await page.waitForFunction(() => window.__state.hold_done || window.__state.error, null, {
  timeout: holdMs + 30000,
});
const state = await page.evaluate(() => window.__state);
const result = {
  mode,
  elapsed_ms: Date.now() - started,
  state,
  stats: state.stats ?? null,
};
writeFileSync(outPath, JSON.stringify(result, null, 2));
console.log("DRIVER: " + JSON.stringify(result));
await browser.close();
