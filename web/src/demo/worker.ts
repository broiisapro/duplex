/**
 * What the public demo page asks the Worker (`infra/worker`): whether the
 * computer that answers is online, and a session for one call.
 *
 * The answering computer is not this page's to reach: the Worker hands out a
 * LiveKit token and the call runs through LiveKit. No secret lives here.
 */

import { isSessionResponse, type SessionResponse } from "../api";

/** A refusal or a failure, with a message that can be shown as it is. */
export class DemoRefusedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DemoRefusedError";
  }
}

const UNREACHABLE = "Could not reach the demo. Check your connection and try again.";

/** What to tell the visitor when `POST /session` is refused. */
export function refusalMessage(status: number, code: string): string {
  if (status === 403) {
    return "The human check didn't pass. Please try again.";
  }
  if (status === 429) {
    switch (code) {
      case "ip_daily":
        return "You have used today's 3 calls from this network. The limit resets at midnight UTC.";
      case "capacity":
        return "Both lines are busy. Please try again in a few minutes.";
      case "monthly":
        return "The demo has used up this month's call time. It is back next month.";
      default:
        return "Too many requests. Please try again later.";
    }
  }
  return `The demo could not start a call (HTTP ${status}). Please try again.`;
}

function endpoint(workerUrl: string, path: string): string {
  return `${workerUrl.replace(/\/+$/, "")}${path}`;
}

/**
 * Whether the answering computer is online. A Worker that can't be reached or
 * answers something else counts as offline: nobody could be called.
 */
export async function fetchLive(workerUrl: string, fetchFn: typeof fetch = fetch): Promise<boolean> {
  try {
    const response = await fetchFn(endpoint(workerUrl, "/status"));
    if (!response.ok) return false;
    const body = (await response.json()) as { live?: unknown } | null;
    return body?.live === true;
  } catch {
    return false;
  }
}

/** One call's session. The token from the human check can be used only once. */
export async function requestDemoSession(
  workerUrl: string,
  turnstileToken: string,
  fetchFn: typeof fetch = fetch,
): Promise<SessionResponse> {
  let response: Response;
  try {
    response = await fetchFn(endpoint(workerUrl, "/session"), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ turnstile_token: turnstileToken }),
    });
  } catch {
    throw new DemoRefusedError(UNREACHABLE);
  }
  const body = (await response.json().catch(() => null)) as { error?: unknown } | null;
  if (!response.ok) {
    const code = typeof body?.error === "string" ? body.error : "";
    throw new DemoRefusedError(refusalMessage(response.status, code));
  }
  if (!isSessionResponse(body)) {
    throw new DemoRefusedError("The demo answered in a way this page doesn't understand.");
  }
  return body;
}
