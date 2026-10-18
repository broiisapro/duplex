import { defineConfig, devices } from "@playwright/test";

import { resolveWebPort } from "./src/ports.ts";

// CI runs on a single CPU-capped runner (decision K25): one browser worker,
// and longer timeouts because everything on the machine is slower there.
const ci = !!process.env.CI;

const webPort = resolveWebPort(process.env.DUPLEX_PORT_BASE);
const baseURL = `http://127.0.0.1:${webPort}`;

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
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: {
    // Serve the built app; the port comes from vite.config.ts (same scheme).
    command: "pnpm build && pnpm preview",
    url: baseURL,
    reuseExistingServer: false,
    timeout: 120_000,
  },
});
