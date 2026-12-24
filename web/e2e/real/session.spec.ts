import { expect, test } from "@playwright/test";

import { expectAgentAudio, installAgentAudioMeter } from "../agentAudio";

/**
 * The real-agent session (`pnpm e2e:real` in `web/`, DoD step 5).
 *
 * Not part of CI: it needs `make dev` running on this port base with the real
 * engines (Parakeet + Qwen3-4B + Kokoro on MLX, holding the GPU lock), so it
 * is run by hand on the Mac. The `real` Playwright project launches Chromium
 * with a fake microphone that plays `fixtures/audio/hours.wav`, so the caller
 * asks "What are your hours on Saturday?" without a person in the room.
 *
 * The agent's audio is measured, not listened to: see `agentAudio.ts`.
 */

test.describe("real-engine agent session", () => {
  test("discloses, speaks and answers the hours question", async ({ page }) => {
    await installAgentAudioMeter(page);

    await page.goto("/");
    await page.getByRole("button", { name: "Connect" }).click();

    // The AI disclosure is spoken and shown in the transcript panel; the
    // status line is not asserted because every turn's metrics replaces it.
    await expect(page.locator("#agent-transcript")).toContainText(
      "Harbourview Physio demo line",
      { timeout: 30_000 },
    );

    // The agent's audio reaches the page: peak RMS above -45 dBFS within 10 s
    // (real Kokoro synthesis plus the model's first turn).
    await expectAgentAudio(page, -45, 10_000);

    // Real Parakeet transcribed the fake caller's question.
    await expect(page.locator("#caller-transcript")).toContainText("hours", {
      timeout: 30_000,
    });
  });
});
