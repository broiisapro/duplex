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

export interface SessionRequestOptions {
  voice?: string;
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

export async function requestSession(
  agentBase: string,
  options: SessionRequestOptions = {},
): Promise<SessionResponse> {
  const fetchFn = options.fetchFn ?? fetch;
  const body = options.voice === undefined ? {} : { voice: options.voice };

  const response = await fetchFn(`${stripTrailingSlash(agentBase)}/api/session`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal: options.signal,
  });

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
