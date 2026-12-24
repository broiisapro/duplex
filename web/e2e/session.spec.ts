import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

import { expectAgentAudio, expectAgentQuiet, installAgentAudioMeter } from "./agentAudio";
import { askQuestion, installScriptedMicrophone } from "./scriptedMic";

/**
 * The fake-engine browser session: real Chromium, real WebRTC through LiveKit,
 * scripted ASR/LLM/TTS on the agent side.
 *
 * The `chromium` project launches Chromium with `--use-file-for-fake-audio-
 * capture` pointing at `fixtures/audio/hours.wav`, so the page's microphone
 * publishes the recorded question "What are your hours on Saturday?".
 * `?eval=hours` asks the agent server for the matching scripted session
 * (`POST /api/session` carries `eval`); api.ts forwards that flag only when
 * `/api/health` reports fake engines, so a real-engine server never sees it.
 *
 * The agent's audio is measured, not listened to: see `agentAudio.ts`.
 */

const SCRIPT_TEXT = "What are your hours on Saturday?";
const QUESTION_WAV = fileURLToPath(new URL("../../fixtures/audio/hours.wav", import.meta.url));

test.describe("fake-engine agent session", () => {
  test("discloses, speaks and transcribes the scripted hours question", async ({ page }) => {
    const sessionBodies: unknown[] = [];
    page.on("request", (request) => {
      if (request.method() === "POST" && request.url().endsWith("/api/session")) {
        sessionBodies.push(request.postDataJSON());
      }
    });
    await installAgentAudioMeter(page);

    await page.goto("/?eval=hours");
    await page.getByRole("button", { name: "Connect" }).click();

    // The session request carried the script the server accepted.
    await expect.poll(() => sessionBodies.length, { timeout: 15_000 }).toBe(1);
    expect(sessionBodies[0]).toMatchObject({
      eval: {
        scenario_id: "faq_hours",
        asr_turns: [SCRIPT_TEXT],
        llm_fixtures_dir: null,
      },
    });

    // The AI disclosure is spoken and shown (session.ready replays it to a
    // caller who was not in the room when the session started). The status
    // line is not asserted here: every turn's `turn.metrics` replaces it.
    await expect(page.locator("#agent-transcript")).toContainText(
      "Harbourview Physio demo line",
      { timeout: 20_000 },
    );

    // Agent audio reaches the page: peak RMS above -45 dBFS within 5 s.
    await expectAgentAudio(page, -45, 5_000);

    // The scripted ASR final reaches the caller transcript panel.
    await expect(page.locator("#caller-transcript")).toContainText("hours", {
      timeout: 20_000,
    });
  });

  test("hears a question asked after the greeting", async ({ page }) => {
    await installAgentAudioMeter(page);
    await installScriptedMicrophone(page, QUESTION_WAV);

    await page.goto("/?eval=hours");
    await page.getByRole("button", { name: "Connect" }).click();

    await expectAgentAudio(page, -45, 20_000);
    await expectAgentQuiet(page, 1_500, 30_000);
    // The microphone has been silent so far, so there is nothing to transcribe.
    await expect(page.locator("#caller-transcript li")).toHaveCount(0);

    await askQuestion(page);

    await expect(page.locator("#caller-transcript")).toContainText("hours", {
      timeout: 20_000,
    });
  });
});
