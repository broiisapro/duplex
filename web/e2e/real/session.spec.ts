import { expect, test } from "@playwright/test";

/**
 * The real-agent session (`pnpm -C web e2e:real`, DoD step 5).
 *
 * Not part of CI: it needs `make dev` running on this port base with the real
 * engines (Parakeet + Qwen3-4B + Kokoro on MLX, holding the GPU lock), so it
 * is run by hand on the Mac. The `real` Playwright project launches Chromium
 * with a fake microphone that plays `fixtures/audio/hours.wav`, so the caller
 * asks "What are your hours on Saturday?" without a person in the room.
 *
 * Nothing here listens to the audio: the agent's level is measured with a
 * WebAudio AnalyserNode on the track attached to `#agent-audio`.
 */

test.describe("real-engine agent session", () => {
  test("discloses, speaks and answers the hours question", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Connect" }).click();

    // The AI disclosure is spoken and shown (the session starts it once the
    // browser's `client.hello` proves the caller is in the room).
    await expect(page.locator("#agent-transcript")).toContainText(
      "Harbourview Physio demo line",
      { timeout: 30_000 },
    );
    await expect(page.locator("#session-status")).toContainText(
      "Harbourview Physio demo line",
    );

    // The agent's audio reaches the page: peak RMS above -45 dBFS within 10 s
    // (real Kokoro synthesis plus the model's first turn).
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
      const deadline = performance.now() + 10_000;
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

    // Real Parakeet transcribed the fake caller's question.
    await expect(page.locator("#caller-transcript")).toContainText("hours", {
      timeout: 30_000,
    });
  });
});
