/**
 * The latency HUD: for every `turn.metrics` event, a horizontal waterfall of
 * the server-measured stages in pipeline order, the server voice-to-voice
 * latency, and a rolling view of the last turns with the session p50.
 *
 * A turn interrupted before it produced audio has no voice-to-voice total and
 * only the stages it reached (wave-05 makes every `stages_ms` field optional
 * and adds `server_pause_ms`). Missing stages are drawn as dashed gaps rather
 * than as zero-width bars, the total says "no audio" instead of inventing a
 * number, and the p50 covers only the turns with a measured total.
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

/** A stage value is a measurement, an explicit zero, or absent (null/undefined). */
export type StageValues = Partial<Record<StageKey, number | null>>;

export interface StageBar {
  key: StageKey;
  label: string;
  /** Start of the stage relative to the turn start, in ms. */
  startMs: number;
  /** Stage duration in ms; 0 for zero-length or missing stages. */
  valueMs: number;
  /** True when the metrics did not carry this stage at all. */
  missing: boolean;
}

export interface TurnBars {
  turnId: number;
  /** Server-side voice-to-voice latency; null when the turn never had audio. */
  totalMs: number | null;
  interrupted: boolean;
  /** VAD SpeechStart -> clear_playback() of the barge-in that touched this turn. */
  serverPauseMs: number | null;
  bars: StageBar[];
}

export interface HudLayout {
  /** Last `HUD_TURN_LIMIT` turns, oldest first. */
  turns: TurnBars[];
  /** p50 of every measured `v2v_server_ms` so far; null before the first one. */
  p50Ms: number | null;
  /** Largest measured turn total in `turns`, for scaling. */
  maxTotalMs: number;
  /** How many turns the session produced in total. */
  count: number;
  /** How many of them carry a measured voice-to-voice total. */
  measuredCount: number;
}

/** A finite number, or null for "not measured". */
export function measured(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function computeStageBars(stages: StageValues): StageBar[] {
  let cursor = 0;
  const bars: StageBar[] = [];
  for (const key of STAGE_ORDER) {
    const valueMs = measured(stages[key]);
    const missing = valueMs === null;
    bars.push({
      key,
      label: STAGE_LABELS[key],
      startMs: cursor,
      valueMs: valueMs ?? 0,
      missing,
    });
    cursor += valueMs ?? 0;
  }
  return bars;
}

export function computeTurnBars(metrics: TurnMetricsEvent): TurnBars {
  const stages = (metrics.stages_ms ?? {}) as StageValues;
  return {
    turnId: metrics.turn_id,
    totalMs: measured(metrics.v2v_server_ms),
    interrupted: metrics.interrupted,
    serverPauseMs: measured(metrics.server_pause_ms),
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
  const totals = all
    .map((metrics) => measured(metrics.v2v_server_ms))
    .filter((value): value is number => value !== null)
    .sort((a, b) => a - b);
  const turns = all.slice(-HUD_TURN_LIMIT).map(computeTurnBars);
  return {
    turns,
    p50Ms: percentile(totals, 0.5),
    maxTotalMs: turns.reduce((max, turn) => Math.max(max, turn.totalMs ?? 0), 0),
    count: all.length,
    measuredCount: totals.length,
  };
}

const SVG_NS = "http://www.w3.org/2000/svg";
// The total column carries the total, "interrupted" and the server pause
// (e.g. "no audio · interrupted · pause 48 ms"), so it is wider than a bare
// number needs.
const WIDTH = 840;
const LABEL_WIDTH = 44;
const TOTAL_WIDTH = 220;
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

/** "1120 ms", or "no audio" when the turn never reached its first frame. */
export function formatTotal(turn: TurnBars): string {
  const total = turn.totalMs === null ? "no audio" : `${turn.totalMs} ms`;
  const parts = [total];
  if (turn.interrupted) parts.push("interrupted");
  if (turn.serverPauseMs !== null) parts.push(`pause ${Math.round(turn.serverPauseMs)} ms`);
  return parts.join(" · ");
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
    (layout.p50Ms === null ? "" : ` — p50 ${Math.round(layout.p50Ms)} ms`) +
    (layout.measuredCount === layout.count ? "" : ` — ${layout.count - layout.measuredCount} without audio`);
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
      if (bar.missing) {
        // A gap, not a zero-width bar: the stage was not reported at all.
        const gap = svgElement("line", {
          x1: String(LABEL_WIDTH + bar.startMs * scale),
          y1: String(barY),
          x2: String(LABEL_WIDTH + bar.startMs * scale),
          y2: String(barY + barHeight),
          class: `hud-gap stage-${bar.key}`,
        });
        const title = svgElement("title", {});
        title.textContent = `${bar.label}: not reported`;
        gap.append(title);
        row.append(gap);
        continue;
      }
      const rect = svgElement("rect", {
        x: String(LABEL_WIDTH + bar.startMs * scale),
        y: String(barY),
        width: String(bar.valueMs * scale),
        height: String(barHeight),
        class: `hud-bar stage-${bar.key}`,
      });
      const title = svgElement("title", {});
      title.textContent = `${bar.label}: ${bar.valueMs} ms`;
      rect.append(title);
      row.append(rect);
    }

    const total = svgElement("text", {
      x: String(WIDTH - TOTAL_WIDTH + 8),
      y: String(y + 14),
      class: turn.totalMs === null ? "hud-total missing" : "hud-total",
    });
    total.textContent = formatTotal(turn);
    row.append(total);

    if (turn.serverPauseMs !== null) {
      const pause = svgElement("title", {});
      pause.textContent = `server pause ${turn.serverPauseMs} ms (VAD speech start to playback cleared)`;
      total.append(pause);
    }
    svg.append(row);
  });

  root.replaceChildren(svg);
}
