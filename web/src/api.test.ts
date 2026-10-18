import { describe, expect, it, vi } from "vitest";

import {
  isSessionResponse,
  requestSession,
  resolveAgentBaseUrl,
  SessionCapacityError,
  SessionRequestError,
} from "./api";

const SESSION = {
  session_id: "s-1",
  room: "room-s-1",
  token: "token-abc",
  livekit_url: "ws://127.0.0.1:18880",
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

describe("resolveAgentBaseUrl", () => {
  it("prefers the ?agent override and drops a trailing slash", () => {
    const url = resolveAgentBaseUrl(
      { hostname: "127.0.0.1", port: "5173", origin: "http://127.0.0.1:5173" },
      new URLSearchParams("agent=http://127.0.0.1:9999/"),
    );
    expect(url).toBe("http://127.0.0.1:9999");
  });

  it("derives the default agent port from the default web port", () => {
    expect(
      resolveAgentBaseUrl(
        { hostname: "127.0.0.1", port: "5173", origin: "http://127.0.0.1:5173" },
        new URLSearchParams(),
      ),
    ).toBe("http://127.0.0.1:8080");
  });

  it("derives agent = web - 173 + 80 when the page uses DUPLEX_PORT_BASE", () => {
    expect(
      resolveAgentBaseUrl(
        { hostname: "127.0.0.1", port: "18173", origin: "http://127.0.0.1:18173" },
        new URLSearchParams(),
      ),
    ).toBe("http://127.0.0.1:18080");
  });

  it("falls back to the page origin when there is no explicit port", () => {
    expect(
      resolveAgentBaseUrl(
        { hostname: "demo.example", port: "", origin: "https://demo.example" },
        new URLSearchParams(),
      ),
    ).toBe("https://demo.example");
  });
});

describe("isSessionResponse", () => {
  it("accepts a full response and rejects missing or empty fields", () => {
    expect(isSessionResponse(SESSION)).toBe(true);
    expect(isSessionResponse({ ...SESSION, token: "" })).toBe(false);
    expect(isSessionResponse({ ...SESSION, room: undefined })).toBe(false);
    expect(isSessionResponse(null)).toBe(false);
  });
});

describe("requestSession", () => {
  it("POSTs an empty object without a voice and parses the response", async () => {
    const fetchFn = vi.fn(async () => jsonResponse(SESSION)) as unknown as typeof fetch;
    const session = await requestSession("http://127.0.0.1:8080", { fetchFn });
    expect(session).toEqual(SESSION);
    const [url, init] = (fetchFn as unknown as ReturnType<typeof vi.fn>).mock.calls[0] as [
      string,
      RequestInit,
    ];
    expect(url).toBe("http://127.0.0.1:8080/api/session");
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({});
  });

  it("sends the voice when asked", async () => {
    const fetchFn = vi.fn(async () => jsonResponse(SESSION)) as unknown as typeof fetch;
    await requestSession("http://127.0.0.1:8080/", { voice: "af_heart", fetchFn });
    const [url, init] = (fetchFn as unknown as ReturnType<typeof vi.fn>).mock.calls[0] as [
      string,
      RequestInit,
    ];
    expect(url).toBe("http://127.0.0.1:8080/api/session");
    expect(JSON.parse(String(init.body))).toEqual({ voice: "af_heart" });
  });

  it("maps 429 capacity to SessionCapacityError", async () => {
    const fetchFn = vi.fn(async () =>
      jsonResponse({ error: "capacity" }, 429),
    ) as unknown as typeof fetch;
    await expect(requestSession("http://a", { fetchFn })).rejects.toBeInstanceOf(
      SessionCapacityError,
    );
    await expect(requestSession("http://a", { fetchFn })).rejects.toThrow(/capacity/);
  });

  it("maps other failures to SessionRequestError with the status", async () => {
    for (const [body, status] of [
      [{ error: "other" }, 429],
      [{ error: "boom" }, 500],
    ] as const) {
      const fetchFn = vi.fn(async () => jsonResponse(body, status)) as unknown as typeof fetch;
      const failure = requestSession("http://a", { fetchFn });
      await expect(failure).rejects.toBeInstanceOf(SessionRequestError);
      await expect(requestSession("http://a", { fetchFn })).rejects.toMatchObject({ status });
    }
  });

  it("rejects a body that is not the session shape", async () => {
    const fetchFn = vi.fn(async () =>
      jsonResponse({ room: "r" }),
    ) as unknown as typeof fetch;
    await expect(requestSession("http://a", { fetchFn })).rejects.toThrow(/wrong shape/);

    const htmlFn = vi.fn(
      async () => new Response("<html>nope</html>", { status: 200 }),
    ) as unknown as typeof fetch;
    await expect(requestSession("http://a", { fetchFn: htmlFn })).rejects.toThrow(/not JSON/);
  });
});
