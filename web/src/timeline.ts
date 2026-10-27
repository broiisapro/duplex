/**
 * Timeline view for a whole session trace (`trace.v1.json`): one row per
 * turn with the stage marks, tool calls as spans and interrupted turns
 * marked with the text that actually played, on a scrubbable, zoomable time
 * axis.
 *
 * Mark-name mapping (trace -> data-channel `stages_ms`): the trace uses the
 * PRD section 9 names, the data channel the shortened keys, same pipeline:
 *
 *   speech_end       -> the caller's last speech sample (start of the turn)
 *   eot              -> eot_decision
 *   asr_final        -> asr_final
 *   llm_first_token  -> llm_ttft
 *   tts_first_audio  -> tts_first_audio
 *   first_frame_out  -> first_frame_out
 *
 * Any other numeric mark in the trace (e.g. `bargein_confirmed`) is kept as
 * an "extra" and drawn dimmer, so nothing in the fixture is dropped.
 *
 * `buildTimeline` is pure and unit tested; `renderTimeline` draws a view
 * window of the layout as SVG; `createTimelineViewer` wires the controls so
 * the same page works as the standalone trace explorer with no backend.
 */

import type { TraceFile, TurnMarks, TurnTrace } from "./gen/trace";

/** The stage marks of a turn, in pipeline order. */
export const TRACE_MARKS = [
  "speech_end",
  "eot",
  "asr_final",
  "llm_first_token",
  "tts_first_audio",
  "first_frame_out",
] as const;

export type TraceMark = (typeof TRACE_MARKS)[number];

const TRACE_MARK_SET: ReadonlySet<string> = new Set(TRACE_MARKS);

/**
 * Marks that are durations in milliseconds, not timestamps from session start
 * (`server_pause_ms` is a latency, so it must never move the axis).
 */
const DURATION_MARKS: ReadonlySet<string> = new Set(["server_pause_ms"]);

export class TimelineError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TimelineError";
  }
}

export interface MarkPoint {
  key: string;
  /** Position on the session axis in ms. */
  ms: number;
}

export interface ToolSpan {
  name: string;
  startMs: number;
  durationMs: number;
  ok: boolean | null;
}

export interface TurnTimeline {
  turnId: number;
  userText: string;
  agentText: string;
  interrupted: boolean;
  /** Recognised stage marks, chronological. */
  marks: MarkPoint[];
  /** Any other numeric mark (barge-in timings), chronological. */
  extras: MarkPoint[];
  /** Stage marks this turn never reached, positioned between its neighbours. */
  gaps: MarkPoint[];
  toolSpans: ToolSpan[];
  /** Marks in `marks` only, restricted to TraceMark keys. */
  byKey: Partial<Record<TraceMark, MarkPoint>>;
  speechEndMs: number | null;
  /** Last mark of the turn minus speech_end. */
  totalMs: number | null;
  /** VAD SpeechStart -> playback cleared for the barge-in, in ms; null if unrecorded. */
  serverPauseMs: number | null;
}

export interface TimelineLayout {
  originNs: number;
  durationMs: number;
  turns: TurnTimeline[];
  sessionId: string;
  sessionEndReason: string | null;
  engines: Record<string, string>;
}

export interface TimelineView {
  startMs: number;
  endMs: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Parse and lightly validate a decoded trace object. */
export function parseTrace(value: unknown): TraceFile {
  if (!isRecord(value)) {
    throw new TimelineError("the trace must be a JSON object");
  }
  if (value["schema_version"] !== undefined && value["schema_version"] !== "trace.v1") {
    throw new TimelineError(`unsupported schema_version '${String(value["schema_version"])}'`);
  }
  if (typeof value["session_id"] !== "string") {
    throw new TimelineError("the trace has no session_id");
  }
  if (value["turns"] !== undefined && !Array.isArray(value["turns"])) {
    throw new TimelineError("the trace 'turns' field must be an array");
  }
  const turns = (value["turns"] ?? []) as unknown[];
  for (const turn of turns) {
    if (!isRecord(turn) || typeof turn["turn_id"] !== "number") {
      throw new TimelineError("every trace turn needs a numeric turn_id");
    }
  }
  return value as unknown as TraceFile;
}

export async function loadTrace(url: string, fetchFn: typeof fetch = fetch): Promise<TraceFile> {
  let response: Response;
  try {
    response = await fetchFn(url);
  } catch (error) {
    throw new TimelineError(
      `could not load '${url}': ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (!response.ok) {
    throw new TimelineError(`could not load '${url}': HTTP ${response.status}`);
  }
  let decoded: unknown;
  try {
    decoded = await response.json();
  } catch {
    throw new TimelineError(`'${url}' is not valid JSON`);
  }
  return parseTrace(decoded);
}

function presentMarks(marks: TurnMarks | undefined): { key: string; tNs: number }[] {
  if (marks === undefined) return [];
  const out: { key: string; tNs: number }[] = [];
  for (const [key, value] of Object.entries(marks)) {
    if (DURATION_MARKS.has(key)) continue; // a duration, not a timestamp
    if (typeof value === "number" && Number.isFinite(value)) {
      out.push({ key, tNs: value });
    }
  }
  out.sort((a, b) => a.tNs - b.tNs || a.key.localeCompare(b.key));
  return out;
}

function toMs(tNs: number, originNs: number): number {
  return (tNs - originNs) / 1e6;
}

/**
 * Where an unmeasured stage sits on the turn's axis: at the nearest measured
 * neighbour in pipeline order, so a gap lands between the stages around it
 * rather than at an invented timestamp.
 */
function gapPosition(
  key: TraceMark,
  present: readonly { key: string; tNs: number }[],
): number | null {
  const index = TRACE_MARKS.indexOf(key);
  for (let i = index - 1; i >= 0; i -= 1) {
    const mark = present.find((presentMark) => presentMark.key === TRACE_MARKS[i]);
    if (mark !== undefined) return mark.tNs;
  }
  for (let i = index + 1; i < TRACE_MARKS.length; i += 1) {
    const mark = present.find((presentMark) => presentMark.key === TRACE_MARKS[i]);
    if (mark !== undefined) return mark.tNs;
  }
  return null;
}

/**
 * The server pause of a barge-in, in ms. A trace may carry the measured value
 * directly (`server_pause_ms`) or the two marks it is the difference of
 * (VAD speech start -> playback cleared); anything else means "not recorded".
 */
function serverPauseMs(turn: TurnTrace, present: readonly { key: string; tNs: number }[]): number | null {
  const direct = turn.t?.["server_pause_ms"];
  if (typeof direct === "number" && Number.isFinite(direct)) return round2(direct);
  const start = present.find((mark) => mark.key === "bargein_vad_start");
  const cleared = present.find((mark) => mark.key === "playback_cleared");
  if (start === undefined || cleared === undefined) return null;
  return round2((cleared.tNs - start.tNs) / 1e6);
}

function buildTurn(turn: TurnTrace, originNs: number, toolStartMs: number): TurnTimeline {
  const present = presentMarks(turn.t);
  const marks: MarkPoint[] = [];
  const extras: MarkPoint[] = [];
  const byKey: Partial<Record<TraceMark, MarkPoint>> = {};
  for (const mark of present) {
    const point: MarkPoint = { key: mark.key, ms: toMs(mark.tNs, originNs) };
    if (TRACE_MARK_SET.has(mark.key)) {
      marks.push(point);
      byKey[mark.key as TraceMark] = point;
    } else {
      extras.push(point);
    }
  }

  const gaps: MarkPoint[] = [];
  for (const key of TRACE_MARKS) {
    if (byKey[key] !== undefined) continue;
    const position = gapPosition(key, present);
    if (position !== null) {
      gaps.push({ key, ms: round2(toMs(position, originNs)) });
    }
  }

  const speechEnd = byKey["speech_end"] ?? null;
  const last = [...marks, ...extras].reduce<MarkPoint | null>(
    (acc, point) => (acc === null || point.ms > acc.ms ? point : acc),
    null,
  );
  const totalMs =
    speechEnd === null || last === null ? null : round2(last.ms - speechEnd.ms);

  let cursor = toolStartMs;
  const toolSpans = (turn.tool_calls ?? []).map((call) => {
    const durationMs = call.t_ms ?? 0;
    const span: ToolSpan = {
      name: call.name,
      startMs: round2(cursor),
      durationMs,
      ok: call.ok ?? null,
    };
    cursor += durationMs;
    return span;
  });

  return {
    turnId: turn.turn_id,
    userText: turn.user_text ?? "",
    agentText: turn.agent_text_played ?? "",
    interrupted: turn.interrupted === true,
    marks,
    extras,
    gaps,
    toolSpans,
    byKey,
    speechEndMs: speechEnd === null ? null : round2(speechEnd.ms),
    totalMs,
    serverPauseMs: serverPauseMs(turn, present),
  };
}

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

export function buildTimeline(trace: TraceFile): TimelineLayout {
  const turns = trace.turns ?? [];
  let originNs = Number.POSITIVE_INFINITY;
  let endNs = Number.NEGATIVE_INFINITY;
  for (const turn of turns) {
    for (const mark of presentMarks(turn.t)) {
      originNs = Math.min(originNs, mark.tNs);
      endNs = Math.max(endNs, mark.tNs);
    }
  }
  const hasMarks = Number.isFinite(originNs);
  if (!hasMarks) {
    originNs = 0;
    endNs = 0;
  }

  const built: TurnTimeline[] = [];
  for (const turn of turns) {
    const marks = presentMarks(turn.t);
    const speechEnd = marks.find((mark) => mark.key === "speech_end");
    const llm = marks.find((mark) => mark.key === "llm_first_token");
    const fallback = marks[0];
    const toolStart = llm ?? speechEnd ?? fallback;
    const toolStartMs = toolStart === undefined ? 0 : toMs(toolStart.tNs, originNs);
    built.push(buildTurn(turn, originNs, toolStartMs));
  }

  return {
    originNs,
    durationMs: round2(toMs(endNs, originNs)),
    turns: built,
    sessionId: trace.session_id,
    sessionEndReason: trace.session_end_reason ?? null,
    engines: trace.engines ?? {},
  };
}

/** Duration between two named marks of a turn, in ms; null when absent. */
export function markGapMs(turn: TurnTimeline, from: TraceMark, to: TraceMark): number | null {
  const start = turn.byKey[from];
  const end = turn.byKey[to];
  if (start === undefined || end === undefined) return null;
  return round2(end.ms - start.ms);
}

const SVG_NS = "http://www.w3.org/2000/svg";
const LABEL_WIDTH = 64;
const WIDTH = 960;
const ROW_HEIGHT = 46;
const AXIS_HEIGHT = 30;
const TRACK_Y_OFFSET = 22;
const MARK_RADIUS = 3.5;
const TOOL_HEIGHT = 9;
const MIN_WINDOW_MS = 200;
const TICK_STEPS_MS = [10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 60_000, 300_000];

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

function tickStep(windowMs: number): number {
  const target = windowMs / 8;
  return TICK_STEPS_MS.find((step) => step >= target) ?? TICK_STEPS_MS[TICK_STEPS_MS.length - 1] ?? 60_000;
}

function shortText(text: string, limit: number): string {
  return text.length <= limit ? text : `${text.slice(0, limit - 1)}…`;
}

export function renderTimeline(root: HTMLElement, layout: TimelineLayout, view: TimelineView): void {
  const windowMs = Math.max(view.endMs - view.startMs, MIN_WINDOW_MS);
  const plotWidth = WIDTH - LABEL_WIDTH - 12;
  const x = (ms: number): number => LABEL_WIDTH + ((ms - view.startMs) / windowMs) * plotWidth;
  const height = AXIS_HEIGHT + layout.turns.length * ROW_HEIGHT + 8;

  const svg = svgElement("svg", {
    viewBox: `0 0 ${WIDTH} ${height}`,
    class: "timeline-svg",
    role: "img",
    "aria-label": `Timeline of session ${layout.sessionId}`,
  });

  // Time axis with ticks.
  const axis = svgElement("g", { class: "timeline-axis" });
  const step = tickStep(windowMs);
  const firstTick = Math.ceil(view.startMs / step) * step;
  for (let ms = firstTick; ms <= view.endMs; ms += step) {
    const tickX = x(ms);
    axis.append(
      svgElement("line", { x1: String(tickX), y1: String(AXIS_HEIGHT - 6), x2: String(tickX), y2: String(height) }),
    );
    const label = svgElement("text", { x: String(tickX + 3), y: String(AXIS_HEIGHT - 9) });
    label.textContent = `${ms / 1000} s`;
    axis.append(label);
  }
  svg.append(axis);

  layout.turns.forEach((turn, index) => {
    const rowY = AXIS_HEIGHT + index * ROW_HEIGHT;
    const trackY = rowY + TRACK_Y_OFFSET;
    const row = svgElement("g", {
      class: turn.interrupted ? "timeline-row interrupted" : "timeline-row",
      "data-turn-id": String(turn.turnId),
    });

    const label = svgElement("text", { x: "6", y: String(trackY + 4), class: "timeline-label" });
    label.textContent = `turn ${turn.turnId}`;
    row.append(label);

    row.append(
      svgElement("line", {
        x1: String(LABEL_WIDTH),
        y1: String(trackY),
        x2: String(WIDTH - 12),
        y2: String(trackY),
        class: "timeline-track",
      }),
    );

    for (const point of turn.marks) {
      if (point.ms < view.startMs - 1000 || point.ms > view.endMs + 1000) continue;
      const mark = svgElement("circle", {
        cx: String(x(point.ms)),
        cy: String(trackY),
        r: String(MARK_RADIUS),
        class: `timeline-mark mark-${point.key}`,
      });
      const title = svgElement("title", {});
      title.textContent = `${point.key}: ${point.ms} ms`;
      mark.append(title);
      row.append(mark);
    }

    for (const point of turn.gaps) {
      if (point.ms < view.startMs - 1000 || point.ms > view.endMs + 1000) continue;
      // A stage the turn never reached: a dashed gap, not a fabricated mark.
      const gap = svgElement("line", {
        x1: String(x(point.ms)),
        y1: String(trackY - 7),
        x2: String(x(point.ms)),
        y2: String(trackY + 7),
        class: `timeline-gap mark-${point.key}`,
      });
      const title = svgElement("title", {});
      title.textContent = `${point.key}: not reported`;
      gap.append(title);
      row.append(gap);
    }

    for (const point of turn.extras) {
      if (point.ms < view.startMs - 1000 || point.ms > view.endMs + 1000) continue;
      const mark = svgElement("rect", {
        x: String(x(point.ms) - 2),
        y: String(trackY - 5),
        width: "4",
        height: "10",
        class: `timeline-extra extra-${point.key}`,
      });
      const title = svgElement("title", {});
      title.textContent = `${point.key}: ${point.ms} ms`;
      mark.append(title);
      row.append(mark);
    }

    for (const span of turn.toolSpans) {
      const spanStart = Math.max(span.startMs, view.startMs);
      const spanEnd = Math.min(span.startMs + span.durationMs, view.endMs);
      const rect = svgElement("rect", {
        x: String(x(spanStart)),
        y: String(trackY + 7),
        width: String(Math.max((spanEnd - spanStart) * (plotWidth / windowMs), 1.5)),
        height: String(TOOL_HEIGHT),
        class: `timeline-tool${span.ok === false ? " failed" : ""}`,
      });
      const title = svgElement("title", {});
      title.textContent =
        `${span.name}: ${span.startMs} ms +${span.durationMs} ms` +
        (span.ok === false ? " (error)" : "");
      rect.append(title);
      row.append(rect);
    }

    if (turn.interrupted && turn.agentText !== "") {
      const played = svgElement("text", {
        x: String(LABEL_WIDTH + 4),
        y: String(rowY + ROW_HEIGHT - 6),
        class: "timeline-played",
      });
      played.textContent = `played: ${shortText(turn.agentText, 90)}`;
      const title = svgElement("title", {});
      title.textContent = turn.agentText;
      played.append(title);
      row.append(played);
    }

    if (turn.serverPauseMs !== null) {
      const pause = svgElement("text", {
        x: String(WIDTH - 12),
        y: String(rowY + ROW_HEIGHT - 6),
        class: "timeline-pause",
        "text-anchor": "end",
      });
      pause.textContent = `server pause: ${Math.round(turn.serverPauseMs)} ms`;
      const title = svgElement("title", {});
      title.textContent =
        "VAD speech start to playback cleared (server clock) for this turn's barge-in";
      pause.append(title);
      row.append(pause);
    }

    if (turn.totalMs !== null) {
      const total = svgElement("text", {
        x: String(WIDTH - 12),
        y: String(trackY + 4),
        class: "timeline-total",
        "text-anchor": "end",
      });
      total.textContent = `${Math.round(turn.totalMs)} ms`;
      row.append(total);
    }

    svg.append(row);
  });

  root.replaceChildren(svg);
}

export interface TimelineViewer {
  view(): TimelineView;
  setView(view: TimelineView): void;
  destroy(): void;
}

function clampView(layout: TimelineLayout, view: TimelineView): TimelineView {
  const total = Math.max(layout.durationMs, MIN_WINDOW_MS);
  const windowMs = Math.min(Math.max(view.endMs - view.startMs, MIN_WINDOW_MS), total);
  const startMs = Math.min(Math.max(view.startMs, 0), total - windowMs);
  return { startMs, endMs: startMs + windowMs };
}

export function createTimelineViewer(root: HTMLElement, layout: TimelineLayout): TimelineViewer {
  const controls = document.createElement("div");
  controls.className = "timeline-controls";

  const zoomOut = document.createElement("button");
  zoomOut.type = "button";
  zoomOut.textContent = "−";
  zoomOut.setAttribute("aria-label", "Zoom out");
  const zoomIn = document.createElement("button");
  zoomIn.type = "button";
  zoomIn.textContent = "+";
  zoomIn.setAttribute("aria-label", "Zoom in");

  const scrub = document.createElement("input");
  scrub.type = "range";
  scrub.min = "0";
  scrub.max = "1000";
  scrub.value = "0";
  scrub.setAttribute("aria-label", "Scrub through the session");

  const canvas = document.createElement("div");
  canvas.className = "timeline-canvas";

  controls.append(zoomOut, scrub, zoomIn);
  root.replaceChildren(controls, canvas);

  let view: TimelineView = { startMs: 0, endMs: Math.max(layout.durationMs, MIN_WINDOW_MS) };

  const redraw = (): void => {
    const total = Math.max(layout.durationMs, MIN_WINDOW_MS);
    scrub.max = String(Math.max(total - (view.endMs - view.startMs), 1));
    scrub.value = String(view.startMs);
    renderTimeline(canvas, layout, view);
  };

  const setView = (next: TimelineView): void => {
    view = clampView(layout, next);
    redraw();
  };

  const zoom = (factor: number, anchorMs: number): void => {
    setView({
      startMs: anchorMs - (anchorMs - view.startMs) * factor,
      endMs: anchorMs + (view.endMs - anchorMs) * factor,
    });
  };

  zoomOut.addEventListener("click", () => zoom(1.5, (view.startMs + view.endMs) / 2));
  zoomIn.addEventListener("click", () => zoom(1 / 1.5, (view.startMs + view.endMs) / 2));

  scrub.addEventListener("input", () => {
    const startMs = Number(scrub.value);
    setView({ startMs, endMs: startMs + (view.endMs - view.startMs) });
  });

  const onWheel = (event: WheelEvent): void => {
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const fraction = rect.width === 0 ? 0.5 : (event.clientX - rect.left) / rect.width;
    const anchorMs = view.startMs + fraction * (view.endMs - view.startMs);
    zoom(event.deltaY > 0 ? 1.25 : 0.8, anchorMs);
  };
  canvas.addEventListener("wheel", onWheel, { passive: false });

  let dragging: { clientX: number; startMs: number } | null = null;
  const onPointerDown = (event: PointerEvent): void => {
    dragging = { clientX: event.clientX, startMs: view.startMs };
    canvas.setPointerCapture(event.pointerId);
  };
  const onPointerMove = (event: PointerEvent): void => {
    if (dragging === null) return;
    const rect = canvas.getBoundingClientRect();
    const shift = rect.width === 0 ? 0 : ((event.clientX - dragging.clientX) / rect.width) * (view.endMs - view.startMs);
    setView({ startMs: dragging.startMs - shift, endMs: dragging.startMs - shift + (view.endMs - view.startMs) });
  };
  const onPointerUp = (event: PointerEvent): void => {
    dragging = null;
    if (canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
  };
  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerUp);

  redraw();

  return {
    view: () => ({ ...view }),
    setView,
    destroy: () => {
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      root.replaceChildren();
    },
  };
}
