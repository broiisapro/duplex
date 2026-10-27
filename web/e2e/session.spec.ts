import { expect, test } from "@playwright/test";

import { expectAgentAudio, installAgentAudioMeter } from "./agentAudio";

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
    // caller who was not in the room when the session started).
    await expect(page.locator("#agent-transcript")).toContainText(
      "Harbourview Physio demo line",
      { timeout: 20_000 },
    );
    await expect(page.locator("#session-status")).toContainText(
      "Harbourview Physio demo line",
    );

    // Agent audio reaches the page: peak RMS above -45 dBFS within 5 s.
    await expectAgentAudio(page, -45, 5_000);

    // The scripted ASR final reaches the caller transcript panel.
    await expect(page.locator("#caller-transcript")).toContainText("hours", {
      timeout: 20_000,
    });
  });
});
