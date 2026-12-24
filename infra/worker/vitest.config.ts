import { cloudflareTest } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [
    cloudflareTest({
      wrangler: { configPath: "./wrangler.jsonc" },
      miniflare: {
        // Made up, for the tests only.
        bindings: {
          LIVEKIT_URL: "wss://livekit.test",
          LIVEKIT_API_KEY: "test-key",
          LIVEKIT_API_SECRET: "x".repeat(32),
          TURNSTILE_SECRET: "test-turnstile",
          HEARTBEAT_SECRET: "test-heartbeat",
          TEST_BYPASS_SECRET: "test-bypass",
        },
      },
    }),
  ],
});
