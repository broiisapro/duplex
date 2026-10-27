import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

import { resolveWebPort } from "./src/ports.ts";

// CI runs on a single CPU-capped runner (decision K25): one browser worker,
// and longer timeouts because everything on the machine is slower there.
const ci = !!process.env.CI;

const webPort = resolveWebPort(process.env.DUPLEX_PORT_BASE);
const baseURL = `http://127.0.0.1:${webPort}`;

// The `real` project (wave-05) feeds the browser a fake microphone playing
// this fixture; it is not part of the default `pnpm e2e` run.
const fakeAudioCapture = fileURLToPath(
  new URL("../fixtures/audio/hours.wav", import.meta.url),
);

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
      name: "chromium",
      testIgnore: [/real\//, /pages\.spec\.ts$/],
      use: { ...devices["Desktop Chrome"] },
    },
    {
      // Fake-mic variant for the wave-05 real-agent spec; run explicitly
      // with `pnpm e2e:real`.
      name: "real",
      testDir: "./e2e/real",
      use: {
        ...devices["Desktop Chrome"],
        launchOptions: {
          args: [
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            `--use-file-for-fake-audio-capture=${fakeAudioCapture}`,
            "--autoplay-policy=no-user-gesture-required",
          ],
        },
      },
    },
    {
      // The static trace-explorer build, served by the spec from
      // `dist-pages/` on an ephemeral port (`pnpm e2e:pages`).
      name: "pages",
      testMatch: /pages\.spec\.ts$/,
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: pagesOnly
    ? undefined
    : {
        // Serve the built app; the port comes from vite.config.ts (same scheme).
        command: "pnpm build && pnpm preview",
        url: baseURL,
        reuseExistingServer: false,
        timeout: 120_000,
      },
});
