/**
 * Boot script for the standalone trace explorer (`trace.html`): reads
 * `?src=<url>` and renders that trace with no backend of any kind.
 *
 * The static pages build (`pnpm build:pages`) sets `__TRACE_PICKER__`: with no
 * `?src=`, the page then reads the bundled `traces/index.json` and offers a
 * session picker instead of the "missing ?src=" message. Every request it
 * makes is a relative file of that build; no network call leaves the site.
 */

import "./style.css";

import {
  buildTimeline,
  createTimelineViewer,
  loadTrace,
  TimelineError,
  type TimelineViewer,
} from "./timeline";
import {
  bundledTraceUrl,
  describeTraceEntry,
  loadTraceIndex,
  TraceIndexError,
} from "./traceIndex";
import { byId } from "./ui";

declare const __TRACE_PICKER__: boolean;

function describeError(error: unknown, fallback: string): string {
  if (error instanceof TimelineError || error instanceof TraceIndexError) {
    return error.message;
  }
  return `${fallback}: ${error instanceof Error ? error.message : String(error)}`;
}

/** Draw one trace into the explorer; returns the interactive viewer. */
async function showTrace(
  status: HTMLParagraphElement,
  root: HTMLElement,
  src: string,
  previous: TimelineViewer | null,
): Promise<TimelineViewer> {
  status.className = "status-line status-info";
  status.textContent = `Loading ${src}…`;
  const trace = await loadTrace(src);
  const layout = buildTimeline(trace);
  status.className = "status-line status-ready";
  status.textContent =
    `Session ${layout.sessionId}: ${layout.turns.length} turns, ` +
    `${Math.round(layout.durationMs)} ms` +
    (layout.sessionEndReason === null ? "" : ` (${layout.sessionEndReason})`);
  document.title = `Duplex — trace ${layout.sessionId}`;
  previous?.destroy();
  return createTimelineViewer(root, layout);
}

/**
 * The static explorer's session picker: one option per bundled trace, the
 * first one rendered immediately so the page is never empty.
 */
async function showPicker(
  status: HTMLParagraphElement,
  root: HTMLElement,
): Promise<void> {
  status.className = "status-line status-info";
  status.textContent = "Loading the bundled sessions…";
  const entries = await loadTraceIndex("traces/index.json");
  if (entries.length === 0) {
    throw new TraceIndexError(
      "no bundled sessions: run `pnpm build:pages` so traces/ is populated",
    );
  }

  const picker = document.createElement("div");
  picker.id = "trace-picker";
  picker.className = "trace-picker";
  const label = document.createElement("label");
  label.htmlFor = "trace-picker-select";
  label.textContent = "Session";
  const select = document.createElement("select");
  select.id = "trace-picker-select";
  for (const entry of entries) {
    const option = document.createElement("option");
    option.value = entry.file;
    option.textContent = describeTraceEntry(entry);
    select.append(option);
  }
  picker.append(label, select);
  root.before(picker);

  let viewer: TimelineViewer | null = null;
  const show = async (file: string): Promise<void> => {
    try {
      viewer = await showTrace(status, root, bundledTraceUrl(file), viewer);
    } catch (error) {
      // Never leave the previous session's chart under an error message.
      viewer?.destroy();
      viewer = null;
      status.className = "status-line status-end";
      status.textContent = describeError(error, "Could not render the trace");
    }
  };

  select.addEventListener("change", () => {
    void show(select.value);
  });
  await show(entries[0]?.file ?? "");
}

async function main(): Promise<void> {
  const status = byId<HTMLParagraphElement>("trace-status");
  const root = byId<HTMLElement>("timeline");
  const src = new URLSearchParams(window.location.search).get("src");

  if (src !== null && src !== "") {
    try {
      await showTrace(status, root, src, null);
    } catch (error) {
      status.className = "status-line status-end";
      status.textContent = describeError(error, "Could not render the trace");
    }
    return;
  }

  if (__TRACE_PICKER__) {
    try {
      await showPicker(status, root);
    } catch (error) {
      status.className = "status-line status-end";
      status.textContent = describeError(error, "Could not load the bundled sessions");
    }
    return;
  }

  status.className = "status-line status-end";
  status.textContent =
    "Missing ?src= parameter. Usage: trace.html?src=<url of a trace.v1.json file>.";
}

void main();
