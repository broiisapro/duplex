import { describe, expect, it } from "vitest";

import type { StagesMs, TurnMetricsEvent } from "./gen/events";
import {
  buildHudLayout,
  computeStageBars,
  computeTurnBars,
  formatTotal,
  HUD_TURN_LIMIT,
  percentile,
  STAGE_ORDER,
  type StageKey,
} from "./hud";

function metrics(
  turnId: number,
  total: number | null,
  stages: Partial<Record<StageKey, number | null>> = {},
  interrupted = false,
  serverPauseMs: number | null = null,
): TurnMetricsEvent {
  return {
    type: "turn.metrics",
    v: 1,
    seq: turnId + 1,
    session_id: "s-1",
    turn_id: turnId,
    v2v_server_ms: total,
    server_pause_ms: serverPauseMs,
    interrupted,
    stages_ms: stages as StagesMs,
  };
}

describe("computeStageBars", () => {
  it("lays the stages out cumulatively in pipeline order", () => {
    const bars = computeStageBars({
      endpoint: 150,
      asr_final: 300,
      eot_decision: 200,
      llm_ttft: 250,
      tts_first_audio: 320,
      first_frame_out: 20,
    });
    expect(bars.map((bar) => bar.key)).toEqual([...STAGE_ORDER]);
    expect(bars.map((bar) => bar.startMs)).toEqual([0, 150, 450, 650, 900, 1220]);
    expect(bars.map((bar) => bar.valueMs)).toEqual([150, 300, 200, 250, 320, 20]);
    expect(bars.every((bar) => !bar.missing)).toBe(true);
  });

  it("keeps missing stages in place with zero width", () => {
    const bars = computeStageBars({ endpoint: 100, llm_ttft: 40 });
    expect(bars).toHaveLength(6);
    expect(bars[0]).toMatchObject({ key: "endpoint", startMs: 0, valueMs: 100, missing: false });
    expect(bars[1]).toMatchObject({ key: "asr_final", startMs: 100, valueMs: 0, missing: true });
    expect(bars[2]).toMatchObject({ key: "eot_decision", startMs: 100, valueMs: 0, missing: true });
    expect(bars[3]).toMatchObject({ key: "llm_ttft", startMs: 100, valueMs: 40, missing: false });
    expect(bars[4]).toMatchObject({ key: "tts_first_audio", startMs: 140, valueMs: 0, missing: true });
    expect(bars[5]).toMatchObject({ key: "first_frame_out", startMs: 140, valueMs: 0, missing: true });
  });

  it("treats an explicit zero as present, not missing", () => {
    const bars = computeStageBars({ endpoint: 0, asr_final: 10 });
    expect(bars[0]).toMatchObject({ key: "endpoint", valueMs: 0, missing: false });
    expect(bars[1]).toMatchObject({ key: "asr_final", startMs: 0, valueMs: 10 });
  });

  it("treats an explicit null like an omitted stage", () => {
    const bars = computeStageBars({ endpoint: 120, asr_final: null, llm_ttft: 30 });
    expect(bars[0]).toMatchObject({ key: "endpoint", startMs: 0, valueMs: 120, missing: false });
    expect(bars[1]).toMatchObject({ key: "asr_final", startMs: 120, valueMs: 0, missing: true });
    expect(bars[2]).toMatchObject({ key: "eot_decision", startMs: 120, missing: true });
    expect(bars[3]).toMatchObject({ key: "llm_ttft", startMs: 120, valueMs: 30, missing: false });
  });
});

describe("computeTurnBars", () => {
  it("carries the total, the interruption flag and the server pause", () => {
    const turn = computeTurnBars(
      metrics(3, 980, { endpoint: 170, asr_final: 340 }, true, 48),
    );
    expect(turn).toMatchObject({
      turnId: 3,
      totalMs: 980,
      interrupted: true,
      serverPauseMs: 48,
    });
    expect(turn.bars).toHaveLength(6);
  });

  it("survives a metrics event with no stages at all", () => {
    const turn = computeTurnBars(metrics(4, 0));
    expect(turn.totalMs).toBe(0);
    expect(turn.bars.every((bar) => bar.missing && bar.valueMs === 0)).toBe(true);
  });

  it("reports a turn that never reached audio as having no total", () => {
    const turn = computeTurnBars(
      metrics(5, null, { endpoint: 210, asr_final: 330, eot_decision: 190 }, true, 37),
    );
    expect(turn.totalMs).toBeNull();
    expect(turn.serverPauseMs).toBe(37);
    expect(turn.bars.map((bar) => bar.missing)).toEqual([
      false,
      false,
      false,
      true,
      true,
      true,
    ]);
  });
});

describe("percentile", () => {
  it("returns null for an empty list and the middle for odd counts", () => {
    expect(percentile([], 0.5)).toBeNull();
    expect(percentile([100], 0.5)).toBe(100);
    expect(percentile([100, 200, 900], 0.5)).toBe(200);
  });

  it("averages the two middle values for even counts", () => {
    expect(percentile([100, 200, 300, 400], 0.5)).toBe(250);
  });
});

describe("buildHudLayout", () => {
  it("is empty before the first turn", () => {
    expect(buildHudLayout([])).toEqual({
      turns: [],
      p50Ms: null,
      maxTotalMs: 0,
      count: 0,
      measuredCount: 0,
    });
  });

  it("keeps only the last ten turns but takes p50 over all of them", () => {
    const all = Array.from({ length: 12 }, (_, index) =>
      metrics(index, (index + 1) * 100, { endpoint: 100, llm_ttft: index * 10 }),
    );
    const layout = buildHudLayout(all);
    expect(layout.count).toBe(12);
    expect(layout.measuredCount).toBe(12);
    expect(layout.turns).toHaveLength(HUD_TURN_LIMIT);
    expect(layout.turns.map((turn) => turn.turnId)).toEqual([2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    // totals 100..1200 -> p50 of 12 values = mean of 600 and 700
    expect(layout.p50Ms).toBe(650);
    expect(layout.maxTotalMs).toBe(1200);
  });

  it("orders the p50 over the session, independent of the rolling window", () => {
    const layout = buildHudLayout([
      metrics(0, 100),
      metrics(1, 200),
      metrics(2, 300),
      metrics(3, 400),
    ]);
    expect(layout.p50Ms).toBe(250);
    expect(layout.maxTotalMs).toBe(400);
  });

  it("leaves turns without audio out of the p50 and the scale", () => {
    const layout = buildHudLayout([
      metrics(0, 800),
      metrics(1, null, { endpoint: 210 }, true, 48),
      metrics(2, 1200),
      metrics(3, null, {}, true, 39),
    ]);
    expect(layout.count).toBe(4);
    expect(layout.measuredCount).toBe(2);
    // measured totals 800 and 1200 -> median 1000
    expect(layout.p50Ms).toBe(1000);
    expect(layout.maxTotalMs).toBe(1200);
    expect(layout.turns[1]).toMatchObject({ totalMs: null, serverPauseMs: 48 });
  });
});

describe("formatTotal", () => {
  it("names an unmeasured total instead of showing a zero", () => {
    const turn = computeTurnBars(metrics(2, null, {}, true, 48.4));
    expect(formatTotal(turn)).toBe("no audio · interrupted · pause 48 ms");
  });

  it("keeps the measured total and the interruption flag", () => {
    expect(formatTotal(computeTurnBars(metrics(1, 980, {}, true)))).toBe(
      "980 ms · interrupted",
    );
    expect(formatTotal(computeTurnBars(metrics(1, 1120)))).toBe("1120 ms");
  });
});
