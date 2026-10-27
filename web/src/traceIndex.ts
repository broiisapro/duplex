/**
 * The bundled-session index of the static trace explorer (`build:pages`).
 *
 * The pages build writes `traces/index.json` next to the copied traces; the
 * page reads only that file and the trace JSONs beside it. Parsing is kept
 * here, pure and unit tested, so `trace.ts` only touches the DOM.
 */

export interface TraceIndexEntry {
  file: string;
  session_id: string;
  turns: number;
}

export class TraceIndexError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TraceIndexError";
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Validate a decoded `traces/index.json` and return its entries. */
export function parseTraceIndex(value: unknown): TraceIndexEntry[] {
  if (!isRecord(value)) {
    throw new TraceIndexError("the trace index must be a JSON object");
  }
  const version = value["schema_version"];
  if (version !== undefined && version !== "trace-index.v1") {
    throw new TraceIndexError(`unsupported trace index schema_version '${String(version)}'`);
  }
  const traces = value["traces"];
  if (!Array.isArray(traces)) {
    throw new TraceIndexError("the trace index has no 'traces' array");
  }
  return traces.map((entry: unknown, index: number) => {
    if (!isRecord(entry)) {
      throw new TraceIndexError(`trace index entry ${index} is not an object`);
    }
    const file = entry["file"];
    const sessionId = entry["session_id"];
    const turns = entry["turns"];
    if (typeof file !== "string" || file === "") {
      throw new TraceIndexError(`trace index entry ${index} has no file`);
    }
    if (typeof sessionId !== "string" || sessionId === "") {
      throw new TraceIndexError(`trace index entry '${file}' has no session_id`);
    }
    return {
      file,
      session_id: sessionId,
      turns: typeof turns === "number" && Number.isFinite(turns) ? turns : 0,
    };
  });
}

export async function loadTraceIndex(
  url: string,
  fetchFn: typeof fetch = fetch,
): Promise<TraceIndexEntry[]> {
  let response: Response;
  try {
    response = await fetchFn(url);
  } catch (error) {
    throw new TraceIndexError(
      `could not load '${url}': ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (!response.ok) {
    throw new TraceIndexError(`could not load '${url}': HTTP ${response.status}`);
  }
  let decoded: unknown;
  try {
    decoded = await response.json();
  } catch {
    throw new TraceIndexError(`'${url}' is not valid JSON`);
  }
  return parseTraceIndex(decoded);
}

/** The URL of one bundled trace, relative to the explorer page. */
export function bundledTraceUrl(file: string): string {
  return `traces/${encodeURIComponent(file)}`;
}

/** One picker label: the session id and its turn count. */
export function describeTraceEntry(entry: TraceIndexEntry): string {
  const turns = entry.turns === 1 ? "1 turn" : `${entry.turns} turns`;
  return `${entry.session_id} — ${turns}`;
}
