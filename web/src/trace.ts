/**
 * Boot script for the standalone trace explorer (`trace.html`): reads
 * `?src=<url>` and renders that trace with no backend of any kind, so the
 * built page can be published (e.g. on GitHub Pages) as the public demo
 * artifact.
 */

import "./style.css";

import { buildTimeline, createTimelineViewer, loadTrace, TimelineError } from "./timeline";
import { byId } from "./ui";

async function main(): Promise<void> {
  const status = byId<HTMLParagraphElement>("trace-status");
  const root = byId<HTMLElement>("timeline");
  const src = new URLSearchParams(window.location.search).get("src");

  if (src === null || src === "") {
    status.className = "status-line status-end";
    status.textContent =
      "Missing ?src= parameter. Usage: trace.html?src=<url of a trace.v1.json file>.";
    return;
  }

  try {
    status.textContent = `Loading ${src}…`;
    const trace = await loadTrace(src);
    const layout = buildTimeline(trace);
    status.className = "status-line status-ready";
    status.textContent =
      `Session ${layout.sessionId}: ${layout.turns.length} turns, ` +
      `${Math.round(layout.durationMs)} ms` +
      (layout.sessionEndReason === null ? "" : ` (${layout.sessionEndReason})`);
    document.title = `Duplex — trace ${layout.sessionId}`;
    createTimelineViewer(root, layout);
  } catch (error) {
    status.className = "status-line status-end";
    status.textContent =
      error instanceof TimelineError
        ? error.message
        : `Could not render the trace: ${error instanceof Error ? error.message : String(error)}`;
  }
}

void main();
