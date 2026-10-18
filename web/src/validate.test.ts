import { describe, expect, it, vi } from "vitest";

import type { SessionReadyEvent, TurnMetricsEvent } from "./gen/events";
import { parseServerEventPayload, validateServerEvent, withClientMeta } from "./validate";

function turnMetrics(): TurnMetricsEvent {
  return {
    type: "turn.metrics",
    v: 1,
    seq: 7,
    session_id: "s-1",
    turn_id: 2,
    v2v_server_ms: 900,
    interrupted: false,
    stages_ms: {
      endpoint: 150,
      asr_final: 300,
      eot_decision: 200,
      llm_ttft: 250,
      tts_first_audio: 320,
      first_frame_out: 20,
    },
  };
}

function ready(): SessionReadyEvent {
  return {
    type: "session.ready",
    v: 1,
    seq: 1,
    session_id: "s-1",
    disclosure_text: "Hi, I'm an AI assistant.",
    recording: false,
  };
}

describe("validateServerEvent", () => {
  it("accepts well-formed events", () => {
    for (const event of [ready(), turnMetrics()]) {
      const result = validateServerEvent(event);
      expect(result.ok).toBe(true);
      if (result.ok) {
        expect(result.event.type).toBe(event.type);
      }
    }
  });

  function without(field: string): Record<string, unknown> {
    const copy: Record<string, unknown> = { ...ready() };
    delete copy[field];
    return copy;
  }

  it("accepts events without an explicit v (the generated type allows it)", () => {
    expect(validateServerEvent(without("v")).ok).toBe(true);
  });

  it("rejects a non-object payload", () => {
    for (const bad of [null, 42, "session.ready", [ready()]]) {
      const result = validateServerEvent(bad);
      expect(result.ok).toBe(false);
    }
  });

  it("rejects an unknown event type", () => {
    const result = validateServerEvent({ ...ready(), type: "transcript.partialx" });
    expect(result).toEqual({ ok: false, error: "unknown event type 'transcript.partialx'" });
  });

  it("rejects a missing type", () => {
    expect(validateServerEvent(without("type")).ok).toBe(false);
  });

  it("rejects a wrong version", () => {
    const result = validateServerEvent({ ...ready(), v: 2 });
    expect(result).toEqual({ ok: false, error: "unsupported event version '2'" });
  });

  it("rejects missing common fields", () => {
    expect(validateServerEvent(without("seq"))).toEqual({
      ok: false,
      error: "field 'seq' must be number",
    });
    expect(validateServerEvent(without("session_id")).ok).toBe(false);
  });

  it("rejects a missing or wrongly typed payload field", () => {
    expect(validateServerEvent(without("disclosure_text")).ok).toBe(false);
    expect(validateServerEvent({ ...ready(), recording: "yes" }).ok).toBe(false);
  });

  it("rejects an unknown agent state", () => {
    const result = validateServerEvent({
      type: "agent.state",
      v: 1,
      seq: 2,
      session_id: "s-1",
      state: "daydreaming",
    });
    expect(result.ok).toBe(false);
  });

  it("rejects a turn.metrics event with a missing stage", () => {
    const event = turnMetrics();
    const stages = event.stages_ms as unknown as Record<string, number | undefined>;
    delete stages["llm_ttft"];
    const result = validateServerEvent(event);
    expect(result).toEqual({ ok: false, error: "field 'stages_ms.llm_ttft' must be number" });
  });
});

describe("withClientMeta", () => {
  it("fills in the version, sequence and session id", () => {
    expect(withClientMeta({ type: "consent.update", recording: true }, 3, "s-1")).toEqual({
      type: "consent.update",
      v: 1,
      seq: 3,
      session_id: "s-1",
      recording: true,
    });
  });
});

describe("parseServerEventPayload", () => {
  it("decodes a JSON string payload", () => {
    expect(parseServerEventPayload(JSON.stringify(ready()))?.type).toBe("session.ready");
  });

  it("decodes a UTF-8 Uint8Array payload", () => {
    const bytes = new TextEncoder().encode(JSON.stringify(turnMetrics()));
    expect(parseServerEventPayload(bytes)?.type).toBe("turn.metrics");
  });

  it("warns and returns null for malformed input", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      expect(parseServerEventPayload("{not json")).toBeNull();
      expect(parseServerEventPayload(JSON.stringify({ type: "made.up" }))).toBeNull();
      expect(parseServerEventPayload(1234)).toBeNull();
      expect(warn).toHaveBeenCalledTimes(3);
      expect(String(warn.mock.calls[0]?.[0])).toContain("invalid JSON");
      expect(String(warn.mock.calls[1]?.[0])).toContain("unknown event type");
    } finally {
      warn.mockRestore();
    }
  });
});
