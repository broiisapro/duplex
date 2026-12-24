/** Cloudflare's human check, loaded only when a call can be made. */

export interface Turnstile {
  render(
    element: HTMLElement,
    options: {
      sitekey: string;
      callback: (token: string) => void;
      "expired-callback": () => void;
      "error-callback": () => void;
    },
  ): string;
  reset(widgetId: string): void;
}

declare global {
  interface Window {
    turnstile?: Turnstile;
  }
}

const SCRIPT_URL = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";

export function loadTurnstile(): Promise<Turnstile> {
  if (window.turnstile !== undefined) return Promise.resolve(window.turnstile);
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = SCRIPT_URL;
    script.async = true;
    script.onload = () => {
      if (window.turnstile === undefined) reject(new Error("the human check did not start"));
      else resolve(window.turnstile);
    };
    script.onerror = () => {
      // Removed, so that the next try loads it again.
      script.remove();
      reject(new Error("the human check could not be loaded"));
    };
    document.head.append(script);
  });
}
