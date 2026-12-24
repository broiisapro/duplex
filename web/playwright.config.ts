import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

import { resolveWebPort } from "./src/ports.ts";

// In CI: one browser worker, because the specs share one agent and clinic, and
// longer timeouts because a hosted runner is slower than a development Mac.
const ci = !!process.env.CI;

const webPort = resolveWebPort(process.env.DUPLEX_PORT_BASE);
const baseURL = `http://127.0.0.1:${webPort}`;

// A fake microphone is a WAV file: Chromium plays it as the capture device,
// so the agent hears `hours.wav` without a person in the room.
const fakeAudioCapture = fileURLToPath(
  new URL("../fixtures/audio/hours.wav", import.meta.url),
);

const fakeDeviceArgs = [
  "--use-fake-ui-for-media-stream",
  "--use-fake-device-for-media-stream",
  `--use-file-for-fake-audio-capture=${fakeAudioCapture}`,
  "--autoplay-policy=no-user-gesture-required",
];

// `e2e:pages` serves the static trace-explorer build from inside its own spec,
// so the app's preview server (and its build) is not needed for that run.
const pagesOnly = process.env.DUPLEX_PLAYWRIGHT_PAGES_ONLY === "1";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: true,
  forbidOnly: ci,
  retries: 0,
  workers: ci ? 1 : undefined,
  timeout: ci ? 60_000 : 30_000,
  expect: { timeout: ci ? 15_000 : 5_000 },
  reporter: [["list"]],
  use: {
    baseURL,
    trace: "retain-on-failure",
  },
  projects: [
    {
      // `pnpm e2e`: the two fake-engine specs (an agent server must be
      // running on this port base — CI's web job starts it). `real/` has its
      // own project and needs a real-engine `make dev`.
      name: "chromium",
      testMatch: /(^|\/)(session|trace)\.spec\.ts$/,
      testIgnore: /(^|\/)real\//,
      use: {
        ...devices["Desktop Chrome"],
        launchOptions: { args: fakeDeviceArgs },
      },
    },
    {
      // `pnpm e2e:mock`: the deterministic in-page mock room, no backend.
      name: "mock",
      testMatch: /(^|\/)mock\/.*\.spec\.ts$/,
      use: { ...devices["Desktop Chrome"] },
    },
    {
      // `pnpm e2e:real`: a scripted microphone against a running `make dev`
      // (real engines, DoD step 5). Never part of CI; a greeting, a question
      // and an answer from the real models need more than the default timeout.
      name: "real",
      testDir: "./e2e/real",
      timeout: 180_000,
      use: {
        ...devices["Desktop Chrome"],
        launchOptions: { args: fakeDeviceArgs },
      },
    },
    {
      // `pnpm e2e:pages`: the static trace-explorer build, served by the
      // spec itself from `dist-pages/` on an ephemeral port.
      name: "pages",
      testMatch: /(^|\/)pages\.spec\.ts$/,
      use: { ...devices["Desktop Chrome"] },
    },
    {
      // `pnpm e2e:public`: the public demo build with a fake Worker and a fake
      // human check, served by the spec from `dist-public/`.
      name: "public",
      testMatch: /(^|\/)public\.spec\.ts$/,
      use: {
        ...devices["Desktop Chrome"],
        launchOptions: { args: fakeDeviceArgs },
      },
    },
  ],
  webServer: pagesOnly
    ? undefined
    : {
        // Serve the built app; the port comes from vite.config.ts (same scheme).
        command: "pnpm build && pnpm preview",
        url: baseURL,
        // `make dev` already serves this URL; a local `e2e:real` run must
        // reuse it instead of fighting it for the port. CI always starts its
        // own server.
        reuseExistingServer: !ci,
        timeout: 120_000,
      },
});
