import { describe, expect, it, vi } from "vitest";

import {
  bundledTraceUrl,
  describeTraceEntry,
  loadTraceIndex,
  parseTraceIndex,
  TraceIndexError,
  type TraceIndexEntry,
} from "./traceIndex";

const TRACES: TraceIndexEntry[] = [
  { file: "sample.trace.json", session_id: "sample-booking-0001", turns: 6 },
  { file: "recorded.trace.json", session_id: "call-42", turns: 1 },
];

const INDEX = { schema_version: "trace-index.v1", traces: TRACES };

describe("parseTraceIndex", () => {
  it("accepts the index the pages build writes", () => {
    expect(parseTraceIndex(INDEX)).toEqual(INDEX.traces);
  });

  it("rejects a non-object, an unknown version and a missing list", () => {
    for (const bad of [null, 42, [], "{}"]) {
      expect(() => parseTraceIndex(bad)).toThrow(TraceIndexError);
    }
    expect(() => parseTraceIndex({ schema_version: "trace-index.v2", traces: [] })).toThrow(
      /unsupported trace index schema_version/,
    );
    expect(() => parseTraceIndex({ traces: "nope" })).toThrow(/no 'traces' array/);
  });

  it("rejects an entry without a file or session id", () => {
    expect(() => parseTraceIndex({ traces: [{}] })).toThrow(/has no file/);
    expect(() => parseTraceIndex({ traces: [{ file: "a.json" }] })).toThrow(/has no session_id/);
  });

  it("defaults a missing turn count to zero", () => {
    expect(parseTraceIndex({ traces: [{ file: "a.json", session_id: "s" }] })).toEqual([
      { file: "a.json", session_id: "s", turns: 0 },
    ]);
  });
});

describe("loadTraceIndex", () => {
  it("fetches and parses the index", async () => {
    const fetchFn = vi.fn(
      async () =>
        new Response(JSON.stringify(INDEX), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
    ) as unknown as typeof fetch;
    const entries = await loadTraceIndex("traces/index.json", fetchFn);
    expect(entries.map((entry) => entry.file)).toEqual([
      "sample.trace.json",
      "recorded.trace.json",
    ]);
  });

  it("gives a readable error for HTTP failures, bad JSON and dead servers", async () => {
    const notFound = vi.fn(
      async () => new Response("missing", { status: 404 }),
    ) as unknown as typeof fetch;
    await expect(loadTraceIndex("traces/index.json", notFound)).rejects.toThrow(/HTTP 404/);

    const html = vi.fn(
      async () => new Response("<html>", { status: 200 }),
    ) as unknown as typeof fetch;
    await expect(loadTraceIndex("traces/index.json", html)).rejects.toThrow(/not valid JSON/);

    const dead = vi.fn(async () => {
      throw new Error("connection refused");
    }) as unknown as typeof fetch;
    await expect(loadTraceIndex("traces/index.json", dead)).rejects.toThrow(
      /connection refused/,
    );
  });
});

describe("bundledTraceUrl and describeTraceEntry", () => {
  it("links each entry relative to the explorer page", () => {
    expect(bundledTraceUrl("sample.trace.json")).toBe("traces/sample.trace.json");
    expect(bundledTraceUrl("a b.json")).toBe("traces/a%20b.json");
  });

  it("describes the session and its turn count", () => {
    expect(describeTraceEntry(TRACES[0] as TraceIndexEntry)).toBe(
      "sample-booking-0001 — 6 turns",
    );
    expect(describeTraceEntry(TRACES[1] as TraceIndexEntry)).toBe("call-42 — 1 turn");
  });
});
