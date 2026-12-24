import { describe, expect, it } from "vitest";

import { DemoRefusedError, fetchLive, refusalMessage, requestDemoSession } from "./worker";

function answering(status: number, body: unknown): typeof fetch {
  return async () => new Response(JSON.stringify(body), { status });
}

const unreachable: typeof fetch = async () => {
  throw new TypeError("offline");
};

const SESSION = {
  session_id: "0123456789ab",
  room: "pub-0123456789ab",
  token: "t",
  livekit_url: "wss://example.invalid",
  expires_at: "2027-01-15T12:05:00.000Z",
};

describe("fetchLive", () => {
  it("is live only when the Worker says so", async () => {
    expect(await fetchLive("https://w.invalid", answering(200, { live: true }))).toBe(true);
    expect(await fetchLive("https://w.invalid", answering(200, { live: false }))).toBe(false);
    expect(await fetchLive("https://w.invalid", answering(200, { live: "true" }))).toBe(false);
    expect(await fetchLive("https://w.invalid", answering(500, { live: true }))).toBe(false);
    expect(await fetchLive("https://w.invalid", unreachable)).toBe(false);
  });

  it("asks /status under the Worker's address", async () => {
    const asked: string[] = [];
    await fetchLive("https://w.invalid/", async (input) => {
      asked.push(String(input));
      return new Response("{}");
    });
    expect(asked).toEqual(["https://w.invalid/status"]);
  });
});

describe("requestDemoSession", () => {
  it("sends the human-check token and returns the session", async () => {
    let sent: unknown;
    const session = await requestDemoSession("https://w.invalid", "token-1", async (input, init) => {
      sent = { url: String(input), body: JSON.parse(String(init?.body)) as unknown };
      return new Response(JSON.stringify(SESSION));
    });
    expect(sent).toEqual({
      url: "https://w.invalid/session",
      body: { turnstile_token: "token-1" },
    });
    expect(session.session_id).toBe(SESSION.session_id);
  });

  it.each([
    [403, { error: "turnstile" }, "human check"],
    [429, { error: "ip_daily" }, "today's 3 calls"],
    [429, { error: "capacity" }, "Both lines are busy"],
    [429, { error: "monthly" }, "this month's call time"],
    [429, {}, "Too many requests"],
    [500, {}, "HTTP 500"],
  ])("turns a %i refusal into a message for the visitor", async (status, body, words) => {
    const request = requestDemoSession("https://w.invalid", "t", answering(status, body));
    await expect(request).rejects.toThrow(words);
    await expect(request).rejects.toBeInstanceOf(DemoRefusedError);
  });

  it("says so when the Worker can't be reached or answers something else", async () => {
    await expect(requestDemoSession("https://w.invalid", "t", unreachable)).rejects.toThrow(
      "Could not reach",
    );
    await expect(
      requestDemoSession("https://w.invalid", "t", answering(200, { session_id: "x" })),
    ).rejects.toThrow("doesn't understand");
  });

  it("gives every refusal its own message", () => {
    const messages = [
      refusalMessage(403, "turnstile"),
      refusalMessage(429, "ip_daily"),
      refusalMessage(429, "capacity"),
      refusalMessage(429, "monthly"),
    ];
    expect(new Set(messages).size).toBe(messages.length);
  });
});
