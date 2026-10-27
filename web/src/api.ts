/**
 * The agent's session API (`POST /api/session`, PRD FR-1.1) plus the helper
 * that finds the agent on this machine.
 *
 * Agent base URL precedence:
 *   1. `?agent=<url>` in the page query string (explicit override).
 *   2. derived from the page's own port when the page is served by the web
 *      server of the port scheme (default web 5173 -> agent 8080;
 *      DUPLEX_PORT_BASE=B -> web B+173 -> agent B+80).
 *   3. same origin (e.g. a future deployment where one server exposes both).
 *
 * No secret of any kind lives here: the LiveKit URL and token always come
 * from the session response.
 */

import {
  AGENT_PORT_OFFSET,
  DEFAULT_AGENT_PORT,
  DEFAULT_WEB_PORT,
  WEB_PORT_OFFSET,
} from "./ports";

export interface SessionResponse {
  session_id: string;
  room: string;
  token: string;
  livekit_url: string;
}

export class SessionRequestError extends Error {
  readonly status: number | undefined;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "SessionRequestError";
    this.status = status;
  }
}

export class SessionCapacityError extends SessionRequestError {
  constructor() {
    super("the demo line is at capacity (8 concurrent callers); try again shortly");
    this.name = "SessionCapacityError";
  }
}

/**
 * A scripted session for a fake-engine server (waves/wave-05/interfaces.md §1).
 * The caller's audio still travels over real WebRTC; the fake ASR hands back
 * these transcripts and the session's fake LLM answers.
 */
export interface EvalScript {
  scenario_id: string;
  asr_turns: string[];
}

/** The `eval` object of `POST /api/session`; `null` fixtures = the server default. */
export interface EvalSessionRequest {
  scenario_id: string;
  asr_turns: string[];
  llm_fixtures_dir: string | null;
}

/**
 * Test-only scripts, selected with `?eval=<name>` on the page URL. They exist
 * for the browser end-to-end specs; the public demo never sets the flag.
 */
export const EVAL_SCRIPTS: Readonly<Record<string, EvalScript>> = {
  hours: {
    scenario_id: "faq_hours",
    asr_turns: ["What are your hours on Saturday?"],
  },
};

/** Read `?eval=` and return the named script, or null when absent/unknown. */
export function resolveEvalScript(search: URLSearchParams): EvalScript | null {
  const name = search.get("eval");
  if (name === null || name === "") {
    return null;
  }
  const script = EVAL_SCRIPTS[name];
  if (script === undefined) {
    console.warn(`[duplex] unknown test eval script '${name}'; ignoring it`);
    return null;
  }
  return script;
}

export interface SessionRequestOptions {
  voice?: string;
  /** Scripted session to ask for; forwarded only to a fake-engine server. */
  evalScript?: EvalScript;
  fetchFn?: typeof fetch;
  signal?: AbortSignal;
}

export interface PageLocation {
  hostname: string;
  port: string;
  origin: string;
  protocol?: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isSessionResponse(value: unknown): value is SessionResponse {
  if (!isRecord(value)) return false;
  return (["session_id", "room", "token", "livekit_url"] as const).every(
    (field) => typeof value[field] === "string" && value[field] !== "",
  );
}

function stripTrailingSlash(url: string): string {
  return url.endsWith("/") ? url.slice(0, -1) : url;
}

export function resolveAgentBaseUrl(page: PageLocation, search: URLSearchParams): string {
  const override = search.get("agent");
  if (override !== null && override !== "") {
    return stripTrailingSlash(override);
  }

  const port = Number(page.port);
  if (Number.isInteger(port) && port > 0) {
    const agentPort =
      port === DEFAULT_WEB_PORT ? DEFAULT_AGENT_PORT : port - WEB_PORT_OFFSET + AGENT_PORT_OFFSET;
    if (agentPort > 0 && agentPort < 65536) {
      return `${page.protocol ?? "http:"}//${page.hostname}:${agentPort}`;
    }
  }

  return stripTrailingSlash(page.origin);
}

async function errorCode(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (isRecord(body) && typeof body["error"] === "string") {
      return body["error"];
    }
  } catch {
    // No JSON body; fall through to the generic error.
  }
  return "";
}

/**
 * Whether `/api/health` says the agent runs its fake engines.
 *
 * The health model table is keyed by engine name, and only the fake profile
 * reports an engine literally called `fake` (its ASR and TTS). The server has
 * no other profile signal today, so anything else — a real profile, an old
 * server, an unreachable health endpoint — counts as real. The session request
 * also retries without the script when the server answers
 * `eval_scripts_require_fake_engines`, so a real-engine server can never be
 * handed a scripted session.
 */
export function reportsFakeEngines(health: unknown): boolean {
  if (!isRecord(health) || !isRecord(health["models"])) {
    return false;
  }
  return Object.hasOwn(health["models"], "fake");
}

async function fetchHealth(
  agentBase: string,
  fetchFn: typeof fetch,
  signal: AbortSignal | undefined,
): Promise<unknown> {
  try {
    const response = await fetchFn(`${stripTrailingSlash(agentBase)}/api/health`, { signal });
    if (!response.ok) return null;
    return (await response.json()) as unknown;
  } catch {
    // An unreachable or malformed health endpoint only means "no eval script".
    return null;
  }
}

function sessionBody(
  voice: string | undefined,
  evalScript: EvalScript | null,
): Record<string, unknown> {
  const body: Record<string, unknown> = {};
  if (voice !== undefined) body["voice"] = voice;
  if (evalScript !== null) {
    const request: EvalSessionRequest = {
      scenario_id: evalScript.scenario_id,
      asr_turns: [...evalScript.asr_turns],
      llm_fixtures_dir: null,
    };
    body["eval"] = request;
  }
  return body;
}

export async function requestSession(
  agentBase: string,
  options: SessionRequestOptions = {},
): Promise<SessionResponse> {
  const fetchFn = options.fetchFn ?? fetch;
  const url = `${stripTrailingSlash(agentBase)}/api/session`;

  // The flag is a test affordance: never send it to a server that does not
  // report fake engines, and probe only when the caller asked for a script.
  let evalScript: EvalScript | null = options.evalScript ?? null;
  if (evalScript !== null) {
    const health = await fetchHealth(agentBase, fetchFn, options.signal);
    if (!reportsFakeEngines(health)) {
      console.warn("[duplex] eval script ignored: the agent does not report fake engines");
      evalScript = null;
    }
  }

  const post = async (script: EvalScript | null): Promise<Response> =>
    fetchFn(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(sessionBody(options.voice, script)),
      signal: options.signal,
    });

  let response = await post(evalScript);
  if (response.status === 400 && evalScript !== null) {
    if ((await errorCode(response)) === "eval_scripts_require_fake_engines") {
      response = await post(null);
    }
  }

  if (response.status === 429) {
    if ((await errorCode(response)) === "capacity") {
      throw new SessionCapacityError();
    }
    throw new SessionRequestError("session request throttled (429)", 429);
  }

  if (!response.ok) {
    throw new SessionRequestError(`session request failed (${response.status})`, response.status);
  }

  let parsed: unknown;
  try {
    parsed = await response.json();
  } catch {
    throw new SessionRequestError("session response is not JSON", response.status);
  }

  if (!isSessionResponse(parsed)) {
    throw new SessionRequestError("session response has the wrong shape", response.status);
  }
  return parsed;
}
