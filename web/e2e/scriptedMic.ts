import { readFileSync } from "node:fs";

import type { Page } from "@playwright/test";

/**
 * A microphone the test drives, in place of Chromium's fake capture device.
 *
 * The fake device starts playing its file as soon as the page captures, and
 * loops it, so the question talks over the greeting and then over the answer,
 * by an amount that depends on how fast the machine is. This microphone is
 * silent until the test asks, and then plays the recording once.
 */

declare global {
  interface Window {
    /** Written by `installScriptedMicrophone`; resolves when playback starts. */
    __duplexAsk?: () => Promise<void>;
  }
}

/** Replace audio capture before the page's own scripts run. */
export async function installScriptedMicrophone(page: Page, wavPath: string): Promise<void> {
  await page.addInitScript((encoded) => {
    const devices = navigator.mediaDevices;
    const capture = devices.getUserMedia.bind(devices);
    let context: AudioContext | undefined;
    let microphone: MediaStreamAudioDestinationNode | undefined;

    devices.getUserMedia = async (constraints) => {
      if (!constraints?.audio || constraints.video) return capture(constraints);
      if (!context || !microphone) {
        context = new AudioContext();
        microphone = context.createMediaStreamDestination();
        // A zero signal keeps frames flowing while nothing is being said.
        const silence = context.createConstantSource();
        silence.offset.value = 0;
        silence.connect(microphone);
        silence.start();
      }
      await context.resume();
      // A copy, so that the page stopping its track leaves the microphone open.
      return new MediaStream(microphone.stream.getAudioTracks().map((track) => track.clone()));
    };

    window.__duplexAsk = async () => {
      if (!context || !microphone) throw new Error("the page has not opened the microphone");
      const bytes = Uint8Array.from(atob(encoded), (char) => char.charCodeAt(0));
      const question = context.createBufferSource();
      question.buffer = await context.decodeAudioData(bytes.buffer);
      question.connect(microphone);
      question.start();
    };
  }, readFileSync(wavPath).toString("base64"));
}

/** Say the recording once, into the page's microphone. */
export async function askQuestion(page: Page): Promise<void> {
  await page.evaluate(async () => {
    if (!window.__duplexAsk) throw new Error("the scripted microphone is not installed");
    await window.__duplexAsk();
  });
}
