import { expect, test } from "@playwright/test";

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
 * Nothing here listens to the audio: the agent's level is measured with a
 * WebAudio AnalyserNode on the track attached to `#agent-audio`.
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

    await page.goto("/?eval=hours");
    await page.getByRole("button", { name: "Connect" }).click();

    // The session request carried the script the server accepted.
    await expect
      .poll(() => sessionBodies.length, { timeout: 15_000 })
      .toBe(1);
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
    const dbfs = await page.evaluate(async () => {
      const element = document.getElementById("agent-audio");
      if (!(element instanceof HTMLAudioElement)) return Number.NEGATIVE_INFINITY;
      const context = new AudioContext();
      const analyser = context.createAnalyser();
      analyser.fftSize = 2048;
      context.createMediaElementSource(element).connect(analyser);
      analyser.connect(context.destination);
      const buffer = new Float32Array(analyser.fftSize);
      let peak = 0;
      const deadline = performance.now() + 5_000;
      while (performance.now() < deadline && peak === 0) {
        await new Promise((resolve) => setTimeout(resolve, 50));
        analyser.getFloatTimeDomainData(buffer);
        let sum = 0;
        for (const sample of buffer) sum += sample * sample;
        peak = Math.max(peak, Math.sqrt(sum / buffer.length));
      }
      await context.close();
      return 20 * Math.log10(peak || 1e-8);
    });
    expect(dbfs).toBeGreaterThan(-45);

    // The scripted ASR final reaches the caller transcript panel.
    await expect(page.locator("#caller-transcript")).toContainText("hours", {
      timeout: 20_000,
    });
  });
});
