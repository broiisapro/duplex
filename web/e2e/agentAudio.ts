import { expect, type Page } from "@playwright/test";

/**
 * Measure the agent's audio inside the page, without listening to it.
 *
 * A WebAudio `AnalyserNode` is fed from the received `MediaStream` on
 * `#agent-audio` and samples the RMS every 30 ms from the moment the track is
 * attached. The meter reads `MediaStreamAudioSourceNode`, not
 * `MediaElementAudioSourceNode`: Chromium does not feed a remote WebRTC track
 * into a media-element source created before the stream is attached, and the
 * track has to be metered while it plays (the disclosure is about a second of
 * audio).
 */

declare global {
  interface Window {
    /** Written by `installAgentAudioMeter`; read by `agentAudioDbfs`. */
    __duplexAgentAudio?: { peak: number; samples: number; installed: boolean };
  }
}

/** Install the meter before the page's own scripts run. */
export async function installAgentAudioMeter(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const meter = { peak: 0, samples: 0, installed: false };
    window.__duplexAgentAudio = meter;

    const sample = (analyser: AnalyserNode): void => {
      const buffer = new Float32Array(analyser.fftSize);
      setInterval(() => {
        analyser.getFloatTimeDomainData(buffer);
        let sum = 0;
        for (const value of buffer) sum += value * value;
        const rms = Math.sqrt(sum / buffer.length);
        meter.samples += 1;
        if (rms > meter.peak) meter.peak = rms;
      }, 30);
    };

    const watch = (): void => {
      const element = document.getElementById("agent-audio");
      const stream = element instanceof HTMLAudioElement ? element.srcObject : null;
      if (stream instanceof MediaStream) {
        const context = new AudioContext();
        const analyser = context.createAnalyser();
        analyser.fftSize = 2048;
        context.createMediaStreamSource(stream).connect(analyser);
        analyser.connect(context.destination);
        meter.installed = true;
        sample(analyser);
        return;
      }
      requestAnimationFrame(watch);
    };
    watch();
  });
}

/** The peak RMS of the agent audio so far, in dBFS (silence is about -160). */
export async function agentAudioDbfs(page: Page): Promise<number> {
  const peak = await page.evaluate(() => window.__duplexAgentAudio?.peak ?? 0);
  return 20 * Math.log10(peak || 1e-8);
}

/** Wait until the agent's audio has been above `minimumDbfs` at least once. */
export async function expectAgentAudio(
  page: Page,
  minimumDbfs: number,
  timeout: number,
): Promise<void> {
  await expect.poll(() => agentAudioDbfs(page), { timeout }).toBeGreaterThan(minimumDbfs);
}
