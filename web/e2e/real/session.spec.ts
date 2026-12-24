import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

import {
  expectAgentAudio,
  expectAgentQuiet,
  installAgentAudioMeter,
  resetAgentAudioPeak,
} from "../agentAudio";
import { askQuestion, installScriptedMicrophone } from "../scriptedMic";

/**
 * The real-agent session (`pnpm e2e:real` in `web/`, DoD step 5).
 *
 * Not part of CI: it needs `make dev` running on this port base with the real
 * engines (Parakeet + Qwen3-4B + Kokoro on MLX, holding the GPU lock), so it
 * is run by hand on the Mac. The caller is a scripted microphone (see
 * `scriptedMic.ts`): silent through the greeting, then
 * `fixtures/audio/hours.wav` once, "What are your hours on Saturday?".
 *
 * The agent's audio is measured, not listened to: see `agentAudio.ts`.
 */

const QUESTION_WAV = fileURLToPath(new URL("../../../fixtures/audio/hours.wav", import.meta.url));

test.describe("real-engine agent session", () => {
  test("discloses, speaks and answers the hours question", async ({ page }) => {
    await installAgentAudioMeter(page);
    await installScriptedMicrophone(page, QUESTION_WAV);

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

    // Ask only once the greeting is over, so nothing talks over the answer.
    await expectAgentQuiet(page, 2_000, 30_000);
    await resetAgentAudioPeak(page);
    await askQuestion(page);

    // Real Parakeet transcribed the question, and the agent spoke again.
    await expect(page.locator("#caller-transcript")).toContainText("hours", {
      timeout: 30_000,
    });
    await expectAgentAudio(page, -45, 30_000);
  });
});
