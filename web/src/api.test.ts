import { describe, expect, it, vi } from "vitest";

import {
  isSessionResponse,
  reportsFakeEngines,
  requestSession,
  resolveAgentBaseUrl,
  resolveEvalScript,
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

const HOURS_SCRIPT = {
  scenario_id: "faq_hours",
  asr_turns: ["What are your hours on Saturday?"],
};

function healthResponse(profile: "fake" | "real", models: Record<string, string>): Response {
  return jsonResponse({ ok: true, profile, models, sessions: { active: 0 } });
}

const REAL_MODELS = {
  "silero-vad": "loaded",
  "smart-turn": "loaded",
  parakeet: "loaded",
  kokoro: "loaded",
  "qwen3-4b": "loaded",
};

const FAKE_MODELS = {
  "silero-vad": "loaded",
  "smart-turn": "loaded",
  fake: "loaded",
  scripted: "loaded",
};

type FetchCall = [string, RequestInit | undefined];

/** A fetch double serving GET /api/health and one or more POST /api/session bodies. */
function stackFetch(
  health: Response | (() => Response),
  sessions: Array<() => Response>,
): { fetchFn: typeof fetch; calls: FetchCall[] } {
  const calls: FetchCall[] = [];
  const fetchFn = (async (url: string, init?: RequestInit) => {
    calls.push([url, init]);
    if (url.endsWith("/api/health")) {
      return typeof health === "function" ? health() : health.clone();
    }
    const next = sessions.shift();
    if (next === undefined) throw new Error(`unexpected extra request to ${url}`);
    return next();
  }) as unknown as typeof fetch;
  return { fetchFn, calls };
}

function sessionBodies(calls: FetchCall[]): Record<string, unknown>[] {
  return calls
    .filter(([url]) => url.endsWith("/api/session"))
    .map(([, init]) => JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
}

describe("resolveEvalScript", () => {
  it("returns the named script and ignores an absent, empty or unknown flag", () => {
    expect(resolveEvalScript(new URLSearchParams("eval=hours"))).toEqual(HOURS_SCRIPT);
    expect(resolveEvalScript(new URLSearchParams(""))).toBeNull();
    expect(resolveEvalScript(new URLSearchParams("eval="))).toBeNull();
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    expect(resolveEvalScript(new URLSearchParams("eval=nope"))).toBeNull();
    expect(warn).toHaveBeenCalledTimes(1);
    warn.mockRestore();
  });
});

describe("reportsFakeEngines", () => {
  it("goes by the engine profile, not by the engine names", () => {
    expect(reportsFakeEngines({ ok: true, profile: "fake", models: REAL_MODELS })).toBe(true);
    expect(reportsFakeEngines({ ok: true, profile: "real", models: FAKE_MODELS })).toBe(false);
  });

  it("treats an answer without a profile as a real server", () => {
    expect(reportsFakeEngines({ ok: true, models: FAKE_MODELS })).toBe(false);
    expect(reportsFakeEngines({ ok: true })).toBe(false);
    expect(reportsFakeEngines(null)).toBe(false);
  });
});

describe("requestSession eval scripts", () => {
  it("forwards the script to a fake-engine server", async () => {
    const { fetchFn, calls } = stackFetch(healthResponse("fake", FAKE_MODELS), [
      () => jsonResponse(SESSION),
    ]);
    await requestSession("http://127.0.0.1:8080", { evalScript: HOURS_SCRIPT, fetchFn });
    expect(calls[0]?.[0]).toBe("http://127.0.0.1:8080/api/health");
    expect(sessionBodies(calls)).toEqual([
      {
        eval: {
          scenario_id: "faq_hours",
          asr_turns: ["What are your hours on Saturday?"],
          llm_fixtures_dir: null,
        },
      },
    ]);
  });

  it("never forwards the script to a server that reports real engines", async () => {
    const { fetchFn, calls } = stackFetch(healthResponse("real", REAL_MODELS), [
      () => jsonResponse(SESSION),
    ]);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    await requestSession("http://127.0.0.1:8080", { evalScript: HOURS_SCRIPT, fetchFn });
    expect(sessionBodies(calls)).toEqual([{}]);
    expect(warn).toHaveBeenCalledWith(
      "[duplex] eval script ignored: the agent does not report fake engines",
    );
    warn.mockRestore();
  });

  it("does not probe health when no script was asked for", async () => {
    const fetchFn = vi.fn(async () => jsonResponse(SESSION)) as unknown as typeof fetch;
    await requestSession("http://a", { voice: "af_heart", fetchFn });
    const calls = (fetchFn as unknown as ReturnType<typeof vi.fn>).mock
      .calls as unknown as FetchCall[];
    expect(calls.map(([url]) => url)).toEqual(["http://a/api/session"]);
    expect(sessionBodies(calls)).toEqual([{ voice: "af_heart" }]);
  });

  it("treats an unreachable health endpoint as a real server", async () => {
    const { fetchFn, calls } = stackFetch(
      () => {
        throw new Error("connection refused");
      },
      [() => jsonResponse(SESSION)],
    );
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    await requestSession("http://a", { evalScript: HOURS_SCRIPT, fetchFn });
    expect(sessionBodies(calls)).toEqual([{}]);
    warn.mockRestore();
  });

  it("retries without the script when the server rejects it", async () => {
    const { fetchFn, calls } = stackFetch(healthResponse("fake", FAKE_MODELS), [
      () => jsonResponse({ error: "eval_scripts_require_fake_engines" }, 400),
      () => jsonResponse(SESSION),
    ]);
    const session = await requestSession("http://a", {
      evalScript: HOURS_SCRIPT,
      voice: "af_heart",
      fetchFn,
    });
    expect(session).toEqual(SESSION);
    const bodies = sessionBodies(calls);
    expect(bodies).toHaveLength(2);
    expect(bodies[0]).toHaveProperty("eval");
    expect(bodies[1]).toEqual({ voice: "af_heart" });
  });

  it("keeps other 400s as failures", async () => {
    const { fetchFn } = stackFetch(healthResponse("fake", FAKE_MODELS), [
      () => jsonResponse({ error: "unknown_voice", allowed: [] }, 400),
    ]);
    await expect(
      requestSession("http://a", { evalScript: HOURS_SCRIPT, fetchFn }),
    ).rejects.toMatchObject({ status: 400 });
  });
});
