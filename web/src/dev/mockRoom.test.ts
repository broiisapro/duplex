import { afterEach, describe, expect, it, vi } from "vitest";

import type { AgentTextEvent, ServerEvent, TurnMetricsEvent } from "../gen/events";
import { createMockRoom, MOCK_SCRIPT } from "./mockRoom";

afterEach(() => {
  vi.useRealTimers();
});

function collectScript(): ServerEvent[] {
  vi.useFakeTimers();
  const events: ServerEvent[] = [];
  const room = createMockRoom({ onEvent: (event) => events.push(event) });
  room.start();
  vi.advanceTimersByTime(10_000);
  room.stop();
  return events;
}

describe("createMockRoom", () => {
  it("replays the full script in order", () => {
    const events = collectScript();
    expect(events).toHaveLength(MOCK_SCRIPT.length);
    expect(events.map((event) => event.type)).toEqual([
      "session.ready",
      "agent.state",
      "transcript.partial",
      "transcript.partial",
      "transcript.partial",
      "transcript.final",
      "agent.state",
      "agent.text",
      "agent.state",
      "agent.text",
      "tool.call",
      "tool.result",
      "agent.text",
      "transcript.partial",
      "agent.state",
      "agent.text",
      "turn.metrics",
      "transcript.final",
      "agent.state",
      "agent.text",
      "agent.state",
      "tool.call",
      "tool.result",
      "guardrail",
      "agent.text",
      "turn.metrics",
      "session.ready",
    ]);
  });

  it("is deterministic across runs (same events, same seqs)", () => {
    expect(JSON.stringify(collectScript())).toBe(JSON.stringify(collectScript()));
  });

  it("covers disclosure, interruption and one metrics row per turn", () => {
    const events = collectScript();
    const ready = events[0];
    expect(ready?.type).toBe("session.ready");
    if (ready?.type === "session.ready") {
      expect(ready.disclosure_text).toContain("Harbourview Physio");
    }
    const agentTexts = events.filter(
      (event): event is AgentTextEvent => event.type === "agent.text",
    );
    expect(agentTexts.filter((event) => !event.played)).toHaveLength(1);
    const metrics = events.filter(
      (event): event is TurnMetricsEvent => event.type === "turn.metrics",
    );
    expect(metrics.map((event) => event.turn_id)).toEqual([0, 1]);
    expect(metrics.map((event) => event.interrupted)).toEqual([true, false]);
  });

  it("captures client events with connection metadata filled in", () => {
    const room = createMockRoom({ onEvent: () => {} });
    room.send({ type: "consent.update", recording: true });
    room.send({ type: "consent.update", recording: false });
    expect(room.sent).toEqual([
      {
        type: "consent.update",
        v: 1,
        seq: 1,
        session_id: "mock-session-0001",
        recording: true,
      },
      {
        type: "consent.update",
        v: 1,
        seq: 2,
        session_id: "mock-session-0001",
        recording: false,
      },
    ]);
  });

  it("stops emitting after stop()", () => {
    vi.useFakeTimers();
    const events: ServerEvent[] = [];
    const room = createMockRoom({ onEvent: (event) => events.push(event) });
    room.start();
    vi.advanceTimersByTime(500);
    const seen = events.length;
    expect(seen).toBeGreaterThan(0);
    room.stop();
    vi.advanceTimersByTime(10_000);
    expect(events).toHaveLength(seen);
  });

  it("runs faster with a speed multiplier", () => {
    vi.useFakeTimers();
    const events: ServerEvent[] = [];
    const room = createMockRoom({ onEvent: (event) => events.push(event), speed: 0.1 });
    room.start();
    vi.advanceTimersByTime(1_000);
    expect(events).toHaveLength(MOCK_SCRIPT.length);
  });
});
