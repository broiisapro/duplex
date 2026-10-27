import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it, vi } from "vitest";

import type { TraceFile } from "./gen/trace";
import {
  buildTimeline,
  loadTrace,
  markGapMs,
  parseTrace,
  TimelineError,
} from "./timeline";

const FIXTURE_URL = new URL("../../fixtures/traces/sample.trace.json", import.meta.url);

function loadFixture(): TraceFile {
  return parseTrace(JSON.parse(readFileSync(fileURLToPath(FIXTURE_URL), "utf8")));
}

const trace = loadFixture();
const layout = buildTimeline(trace);

describe("buildTimeline against fixtures/traces/sample.trace.json", () => {
  it("renders one row per turn", () => {
    expect(layout.sessionId).toBe("sample-booking-0001");
    expect(layout.turns).toHaveLength(6);
    expect(layout.turns.map((turn) => turn.turnId)).toEqual([0, 1, 2, 3, 4, 5]);
  });

  it("orders every turn's marks chronologically", () => {
    for (const turn of layout.turns) {
      const ms = turn.marks.map((mark) => mark.ms);
      expect(ms).toEqual([...ms].sort((a, b) => a - b));
    }
    expect(layout.turns[0]?.marks.map((mark) => mark.key)).toEqual([
      "speech_end",
      "asr_final",
      "eot",
      "llm_first_token",
      "tts_first_audio",
      "first_frame_out",
    ]);
  });

  it("computes the stage durations of the first turn in ms", () => {
    const turn = layout.turns[0];
    expect(turn).toBeDefined();
    if (turn === undefined) return;
    expect(markGapMs(turn, "speech_end", "eot")).toBe(260);
    expect(markGapMs(turn, "speech_end", "asr_final")).toBe(230);
    expect(markGapMs(turn, "asr_final", "eot")).toBe(30);
    expect(markGapMs(turn, "eot", "llm_first_token")).toBe(280);
    expect(markGapMs(turn, "llm_first_token", "tts_first_audio")).toBe(120);
    expect(markGapMs(turn, "tts_first_audio", "first_frame_out")).toBe(18);
    expect(turn.totalMs).toBe(678);
    expect(markGapMs(turn, "speech_end", "tts_first_audio")).toBe(660);
  });

  it("places turns on one session axis", () => {
    expect(layout.turns[0]?.speechEndMs).toBe(0);
    expect(layout.turns[1]?.speechEndMs).toBe(11700);
    expect(layout.turns[2]?.speechEndMs).toBe(21100);
    expect(layout.turns[5]?.speechEndMs).toBe(40400);
    // Last mark of the session is turn 5's first_frame_out.
    expect(layout.durationMs).toBe(41066);
  });

  it("marks the interrupted turn and keeps the played text", () => {
    const interrupted = layout.turns.filter((turn) => turn.interrupted);
    expect(interrupted).toHaveLength(1);
    const turn = interrupted[0];
    expect(turn?.turnId).toBe(3);
    expect(turn?.agentText.endsWith("—")).toBe(true);
    expect(turn?.totalMs).toBe(2820);
    // Barge-in marks are not PRD stage marks; they survive as extras.
    expect(turn?.extras.map((mark) => mark.key)).toEqual([
      "bargein_vad_start",
      "playback_cleared",
      "bargein_confirmed",
    ]);
    expect(turn?.extras.map((mark) => mark.ms)).toEqual([31700, 31748, 32220]);
    expect(turn?.marks.map((mark) => mark.key)).not.toContain("bargein_confirmed");
  });

  it("shows the server pause of the interrupted turn", () => {
    expect(layout.turns[3]?.serverPauseMs).toBe(48);
    expect(layout.turns[0]?.serverPauseMs).toBeNull();
  });

  it("reports no gaps when every stage mark is present", () => {
    expect(layout.turns[0]?.gaps).toEqual([]);
    expect(layout.turns[3]?.gaps).toEqual([]);
  });

  it("draws the stages a partial turn never reached as positioned gaps", () => {
    const partial = parseTrace({
      schema_version: "trace.v1",
      session_id: "s-partial",
      turns: [
        {
          turn_id: 0,
          interrupted: true,
          t: {
            speech_end: 1_000_000_000,
            asr_final: 1_150_000_000,
            eot: 1_200_000_000,
            server_pause_ms: 41,
          },
        },
        {
          turn_id: 1,
          interrupted: true,
          t: {
            speech_end: 2_000_000_000,
            eot: 2_200_000_000,
            asr_final: 2_170_000_000,
            llm_first_token: 2_450_000_000,
            bargein_vad_start: 2_700_000_000,
            playback_cleared: 2_730_000_000,
          },
        },
      ],
    });
    const built = buildTimeline(partial);
    // llm/tts/out never happened: each gap sits at the nearest measured stage
    // before it in pipeline order, not at an invented timestamp.
    expect(built.turns[0]?.gaps).toEqual([
      { key: "llm_first_token", ms: 150 },
      { key: "tts_first_audio", ms: 150 },
      { key: "first_frame_out", ms: 150 },
    ]);
    expect(built.turns[0]?.serverPauseMs).toBe(41);
    expect(built.turns[0]?.totalMs).toBe(200);
    expect(built.turns[1]?.gaps).toEqual([
      { key: "tts_first_audio", ms: 1450 },
      { key: "first_frame_out", ms: 1450 },
    ]);
    // The two barge-in marks give the pause when no direct value is recorded.
    expect(built.turns[1]?.serverPauseMs).toBe(30);
  });

  it("draws tool calls as spans after the first LLM token", () => {
    const turn = layout.turns[1];
    expect(turn?.toolSpans).toEqual([
      { name: "find_slots", startMs: 12230, durationMs: 38, ok: true },
      { name: "propose_booking", startMs: 12268, durationMs: 52, ok: true },
    ]);
    expect(layout.turns[0]?.toolSpans).toEqual([]);
    expect(layout.turns[2]?.toolSpans.map((span) => span.name)).toEqual(["confirm_booking"]);
  });

  it("carries the engines and the session end reason", () => {
    expect(layout.engines["asr"]).toBe("parakeet-tdt-0.6b-v3");
    expect(layout.sessionEndReason).toBe("agent_end_call");
  });

  it("survives a turn with no marks at all", () => {
    const empty = parseTrace({
      schema_version: "trace.v1",
      session_id: "s-0",
      turns: [{ turn_id: 0 }],
    });
    const built = buildTimeline(empty);
    expect(built.durationMs).toBe(0);
    expect(built.turns[0]).toMatchObject({ marks: [], extras: [], totalMs: null, speechEndMs: null });
  });
});

describe("parseTrace", () => {
  it("rejects non-objects, wrong versions and broken turns", () => {
    for (const bad of [null, 42, [], "{}", {}]) {
      expect(() => parseTrace(bad)).toThrow(TimelineError);
    }
    expect(() => parseTrace({ schema_version: "trace.v2", session_id: "s" })).toThrow(
      /unsupported schema_version/,
    );
    expect(() => parseTrace({ session_id: "s", turns: "nope" })).toThrow(/must be an array/);
    expect(() => parseTrace({ session_id: "s", turns: [{}] })).toThrow(/numeric turn_id/);
  });

  it("accepts a minimal trace and defaults the turn list", () => {
    const parsed = parseTrace({ session_id: "s-min" });
    expect(buildTimeline(parsed).turns).toEqual([]);
  });
});

describe("loadTrace", () => {
  it("fetches and parses a trace", async () => {
    const fetchFn = vi.fn(async () =>
      new Response(JSON.stringify(trace), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    ) as unknown as typeof fetch;
    const loaded = await loadTrace("http://example.test/sample.trace.json", fetchFn);
    expect(loaded.session_id).toBe("sample-booking-0001");
  });

  it("gives a readable error for HTTP failures, bad JSON and dead servers", async () => {
    const notFound = vi.fn(
      async () => new Response("nope", { status: 404 }),
    ) as unknown as typeof fetch;
    await expect(loadTrace("http://example.test/x.json", notFound)).rejects.toThrow(
      /HTTP 404/,
    );

    const html = vi.fn(
      async () => new Response("<html>", { status: 200 }),
    ) as unknown as typeof fetch;
    await expect(loadTrace("http://example.test/x.json", html)).rejects.toThrow(
      /not valid JSON/,
    );

    const dead = vi.fn(async () => {
      throw new Error("connection refused");
    }) as unknown as typeof fetch;
    await expect(loadTrace("http://example.test/x.json", dead)).rejects.toThrow(
      /connection refused/,
    );
  });
});
