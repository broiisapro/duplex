import { defineConfig, devices } from "@playwright/test";

import { resolveWebPort } from "./src/ports.ts";

const webPort = resolveWebPort(process.env.DUPLEX_PORT_BASE);
const baseURL = `http://127.0.0.1:${webPort}`;

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: 0,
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
