/**
 * The latency HUD: for every `turn.metrics` event, a horizontal waterfall of
 * the server-measured stages in pipeline order, the server voice-to-voice
 * latency, and a rolling view of the last turns with the session p50.
 *
 * `buildHudLayout` is pure (metrics -> geometry in milliseconds) and unit
 * tested; `renderHud` only draws that layout as SVG, so the numbers can also
 * feed the future eval report.
 */

import type { TurnMetricsEvent } from "./gen/events";

/** Pipeline order of the data-channel `stages_ms` keys. */
export const STAGE_ORDER = [
  "endpoint",
  "asr_final",
  "eot_decision",
  "llm_ttft",
  "tts_first_audio",
  "first_frame_out",
] as const;

export type StageKey = (typeof STAGE_ORDER)[number];

export const STAGE_LABELS: Record<StageKey, string> = {
  endpoint: "endpoint",
  asr_final: "asr",
  eot_decision: "eot",
  llm_ttft: "llm",
  tts_first_audio: "tts",
  first_frame_out: "out",
};

/** Only the most recent turns are drawn. */
export const HUD_TURN_LIMIT = 10;

export interface StageBar {
  key: StageKey;
  label: string;
  /** Start of the stage relative to the turn start, in ms. */
  startMs: number;
  /** Stage duration in ms; 0 for zero or missing stages. */
  valueMs: number;
  /** True when the metrics did not carry this stage at all. */
  missing: boolean;
}

export interface TurnBars {
  turnId: number;
  /** Server-side voice-to-voice latency (`v2v_server_ms`). */
  totalMs: number;
  interrupted: boolean;
  bars: StageBar[];
}

export interface HudLayout {
  /** Last `HUD_TURN_LIMIT` turns, oldest first. */
  turns: TurnBars[];
  /** p50 of every turn's `v2v_server_ms` so far; null before the first turn. */
  p50Ms: number | null;
  /** Largest turn total in `turns`, for scaling. */
  maxTotalMs: number;
  /** How many turns the session produced in total. */
  count: number;
}

export function computeStageBars(
  stages: Partial<Record<StageKey, number | null>>,
): StageBar[] {
  let cursor = 0;
  const bars: StageBar[] = [];
  for (const key of STAGE_ORDER) {
    const raw = stages[key];
    // A partial waterfall omits unmeasured stages; an explicit null is the
    // same thing on the wire, so both render as a gap.
    const missing = raw === undefined || raw === null;
    const valueMs = missing || raw === 0 ? 0 : raw;
    bars.push({ key, label: STAGE_LABELS[key], startMs: cursor, valueMs, missing });
    cursor += valueMs;
  }
  return bars;
}

export function computeTurnBars(metrics: TurnMetricsEvent): TurnBars {
  const stages = (metrics.stages_ms ?? {}) as Partial<Record<StageKey, number | null>>;
  return {
    turnId: metrics.turn_id,
    // Also absent on a partial waterfall (no first audio frame to total up).
    totalMs: metrics.v2v_server_ms ?? 0,
    interrupted: metrics.interrupted,
    bars: computeStageBars(stages),
  };
}

export function percentile(sorted: readonly number[], fraction: number): number | null {
  if (sorted.length === 0) return null;
  const position = (sorted.length - 1) * fraction;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const lowerValue = sorted[lower] as number;
  if (lower === upper) return lowerValue;
  const upperValue = sorted[upper] as number;
  return lowerValue + (upperValue - lowerValue) * (position - lower);
}

export function buildHudLayout(all: readonly TurnMetricsEvent[]): HudLayout {
  const totals = all.flatMap((metrics) =>
    typeof metrics.v2v_server_ms === "number" ? [metrics.v2v_server_ms] : [],
  );
  totals.sort((a, b) => a - b);
  const turns = all.slice(-HUD_TURN_LIMIT).map(computeTurnBars);
  return {
    turns,
    p50Ms: percentile(totals, 0.5),
    maxTotalMs: turns.reduce((max, turn) => Math.max(max, turn.totalMs), 0),
    count: all.length,
  };
}

const SVG_NS = "http://www.w3.org/2000/svg";
const WIDTH = 720;
const LABEL_WIDTH = 44;
const TOTAL_WIDTH = 74;
const ROW_HEIGHT = 26;
const HEADER_HEIGHT = 34;

function svgElement<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attributes: Record<string, string>,
): SVGElementTagNameMap[K] {
  const element = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, value);
  }
  return element;
}

export function renderHud(root: HTMLElement, layout: HudLayout): void {
  if (layout.count === 0) {
    root.replaceChildren();
    return;
  }

  const plotWidth = WIDTH - LABEL_WIDTH - TOTAL_WIDTH;
  const scale = layout.maxTotalMs > 0 ? plotWidth / layout.maxTotalMs : 0;
  const height = HEADER_HEIGHT + layout.turns.length * ROW_HEIGHT;
  const svg = svgElement("svg", {
    viewBox: `0 0 ${WIDTH} ${height}`,
    class: "hud-svg",
    role: "img",
    "aria-label": "Server-measured latency waterfall per turn",
  });

  const heading = svgElement("text", {
    x: "0",
    y: "14",
    class: "hud-heading",
  });
  heading.textContent =
    `Server-measured voice-to-voice (last ${layout.turns.length} of ${layout.count} turns)` +
    (layout.p50Ms === null ? "" : ` — p50 ${Math.round(layout.p50Ms)} ms`);
  svg.append(heading);

  layout.turns.forEach((turn, index) => {
    const y = HEADER_HEIGHT + index * ROW_HEIGHT;
    const barY = y + 6;
    const barHeight = ROW_HEIGHT - 12;
    const row = svgElement("g", {
      class: turn.interrupted ? "hud-row interrupted" : "hud-row",
      "data-turn-id": String(turn.turnId),
    });

    const label = svgElement("text", { x: "0", y: String(y + 14), class: "hud-label" });
    label.textContent = `T${turn.turnId}`;
    row.append(label);

    for (const bar of turn.bars) {
      const rect = svgElement("rect", {
        x: String(LABEL_WIDTH + bar.startMs * scale),
        y: String(barY),
        width: String(bar.valueMs * scale),
        height: String(barHeight),
        class: `hud-bar stage-${bar.key}${bar.missing ? " missing" : ""}`,
      });
      const title = svgElement("title", {});
      title.textContent = bar.missing
        ? `${bar.label}: not reported`
        : `${bar.label}: ${bar.valueMs} ms`;
      rect.append(title);
      row.append(rect);
    }

    const total = svgElement("text", {
      x: String(WIDTH - TOTAL_WIDTH + 8),
      y: String(y + 14),
      class: "hud-total",
    });
    total.textContent = `${turn.totalMs} ms${turn.interrupted ? " (interrupted)" : ""}`;
    row.append(total);

    if (turn.interrupted) {
      const marker = svgElement("title", {});
      marker.textContent = `turn ${turn.turnId} was interrupted`;
      row.append(marker);
    }
    svg.append(row);
  });

  root.replaceChildren(svg);
}
