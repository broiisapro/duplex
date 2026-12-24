import { describe, expect, it } from "vitest";

import type { TurnMetricsEvent } from "../gen/events";
import { latencyLine } from "./latency";

function turn(turnId: number, v2v?: number): TurnMetricsEvent {
  return {
    v: 1,
    type: "turn.metrics",
    session_id: "s",
    seq: turnId,
    turn_id: turnId,
    interrupted: false,
    stages_ms: {},
    ...(v2v === undefined ? {} : { v2v_server_ms: v2v }),
  };
}

describe("latencyLine", () => {
  it("says nothing until an answer has a number", () => {
    expect(latencyLine([])).toBe("");
    expect(latencyLine([turn(0)])).toBe("");
  });

  it("gives the last measured answer in seconds and says what is left out", () => {
    const line = latencyLine([turn(0), turn(1, 1480), turn(2, 850), turn(3)]);
    expect(line).toContain("started 0.8 seconds after you stopped speaking");
    expect(line).toContain("Network delay is not included");
  });
});
