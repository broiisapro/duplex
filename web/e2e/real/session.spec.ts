import { expect, test } from "@playwright/test";

/**
 * The real-agent session spec, prepared for wave-05 integration.
 *
 * It is part of the `real` Playwright project (see playwright.config.ts),
 * which launches Chromium with a fake microphone that plays
 * `fixtures/audio/hours.wav` and with autoplay enabled, so the agent's
 * reply can be measured through an AnalyserNode on the agent track.
 *
 * Until the agent server exists, the whole file is skipped; wave-05
 * removes the `test.skip` and runs `pnpm -C web e2e:real` against
 * `duplex dev`.
 */

test.describe("real agent session", () => {
  test.skip(true, "needs the agent server (wave-05)");

  test("discloses, speaks and answers the hours question", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Connect" }).click();

    // The AI disclosure is spoken and shown.
    await expect(page.locator("#agent-transcript")).toContainText(
      "Harbourview Physio demo line",
      { timeout: 15_000 },
    );

    // The agent's audio reaches the page: RMS above -45 dBFS within 5 s.
    const dbfs = await page.evaluate(async () => {
      const element = document.getElementById("agent-audio") as HTMLAudioElement | null;
      if (element === null) return -Infinity;
      const context = new AudioContext();
      const source = context.createMediaElementSource(element);
      const analyser = context.createAnalyser();
      analyser.fftSize = 2048;
      source.connect(analyser);
      analyser.connect(context.destination);
      const buffer = new Float32Array(analyser.fftSize);
      let peakRms = 0;
      const deadline = performance.now() + 5000;
      while (performance.now() < deadline && peakRms <= 0) {
        await new Promise((resolve) => setTimeout(resolve, 50));
        analyser.getFloatTimeDomainData(buffer);
        let sum = 0;
        for (const sample of buffer) sum += sample * sample;
        peakRms = Math.max(peakRms, Math.sqrt(sum / buffer.length));
      }
      return 20 * Math.log10(peakRms || 1e-8);
    });
    expect(dbfs).toBeGreaterThan(-45);

    // The fake caller asks about opening hours, so the transcript mentions them.
    await expect(page.locator("#caller-transcript")).toContainText("hours", {
      timeout: 15_000,
    });
  });
});
