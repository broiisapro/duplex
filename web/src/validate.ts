/**
 * Runtime validation for data-channel events.
 *
 * The shapes come from `web/src/gen/events.ts` (generated from the committed
 * JSON schemas); this module only checks, at runtime, that a payload is one of
 * those events before the reducer ever sees it. Unknown `type` values, wrong
 * `v`, missing fields and wrongly typed fields are rejected with a console
 * warning by `parseServerEventPayload`.
 */

import type { AgentState, ClientEvent, ServerEvent } from "./gen/events";

type ServerEventType = Exclude<ServerEvent["type"], undefined>;

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

/** A client event before the connection fills in its `v`/`seq`/`session_id`. */
export type ClientEventBody = DistributiveOmit<ClientEvent, "seq" | "session_id" | "v">;

export function withClientMeta(
  body: ClientEventBody,
  seq: number,
  sessionId: string,
): ClientEvent {
  return { ...body, v: 1, seq, session_id: sessionId };
}

const AGENT_STATES: readonly AgentState[] = [
  "listening",
  "thinking",
  "speaking",
  "paused",
  "interrupted",
];

const STAGE_KEYS = [
  "endpoint",
  "asr_final",
  "eot_decision",
  "llm_ttft",
  "tts_first_audio",
  "first_frame_out",
] as const;

type FieldKind = "string" | "number" | "number-or-null" | "boolean" | "object" | "agent-state";

// Every server event must carry these (see the generated interfaces).
const COMMON_FIELDS: Record<string, FieldKind> = {
  seq: "number",
  session_id: "string",
};

// The record is exhaustive over ServerEvent["type"]: adding an event to the
// schema (and regenerating the types) makes this file fail to type-check
// until the validator knows about it.
const EVENT_FIELDS: Record<ServerEventType, Record<string, FieldKind>> = {
  "session.ready": { disclosure_text: "string", recording: "boolean" },
  "agent.state": { state: "agent-state" },
  "transcript.partial": { text: "string", turn_id: "number" },
  "transcript.final": { text: "string", turn_id: "number" },
  "agent.text": {
    chunk_index: "number",
    played: "boolean",
    text: "string",
    turn_id: "number",
  },
  "tool.call": { args_masked: "object", name: "string", turn_id: "number" },
  "tool.result": {
    name: "string",
    ok: "boolean",
    summary: "string",
    turn_id: "number",
  },
  "turn.metrics": {
    interrupted: "boolean",
    stages_ms: "object",
    turn_id: "number",
  },
  guardrail: { kind: "string" },
  "session.end": { reason: "string" },
};

// Fields a wave-05 partial `turn.metrics` may omit entirely (K44): a turn
// interrupted before its first audio frame has no voice-to-voice total, and a
// turn no barge-in touched has no server pause.
const OPTIONAL_FIELDS: Partial<Record<ServerEventType, Record<string, FieldKind>>> = {
  "turn.metrics": { server_pause_ms: "number-or-null", v2v_server_ms: "number-or-null" },
};

export type ValidationResult =
  | { ok: true; event: ServerEvent }
  | { ok: false; error: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function fieldError(field: string, expected: string): string {
  return `field '${field}' must be ${expected}`;
}

function checkField(
  record: Record<string, unknown>,
  field: string,
  kind: FieldKind,
): string | null {
  const value = record[field];
  switch (kind) {
    case "string":
      return typeof value === "string" ? null : fieldError(field, kind);
    case "number":
      return typeof value === "number" && Number.isFinite(value)
        ? null
        : fieldError(field, kind);
    case "number-or-null":
      return value === null ||
        (typeof value === "number" && Number.isFinite(value))
        ? null
        : fieldError(field, "number or null");
    case "boolean":
      return typeof value === "boolean" ? null : fieldError(field, kind);
    case "object":
      return isRecord(value) ? null : fieldError(field, kind);
    case "agent-state":
      return typeof value === "string" &&
        (AGENT_STATES as readonly string[]).includes(value)
        ? null
        : fieldError(field, "one of listening|thinking|speaking|paused|interrupted");
  }
}

function checkStagesMs(value: unknown): string | null {
  if (!isRecord(value)) {
    return fieldError("stages_ms", "object");
  }
  for (const key of STAGE_KEYS) {
    const stage = value[key];
    // Absent and explicit null both mean "not reported" (K44); an explicit
    // 0 is a measurement and must stay a number.
    if (stage === undefined || stage === null) continue;
    if (typeof stage !== "number" || !Number.isFinite(stage)) {
      return `field 'stages_ms.${key}' must be number or null`;
    }
  }
  return null;
}

export function validateServerEvent(data: unknown): ValidationResult {
  if (!isRecord(data)) {
    return { ok: false, error: "event must be an object" };
  }

  const type = data["type"];
  if (typeof type !== "string" || !Object.hasOwn(EVENT_FIELDS, type)) {
    return { ok: false, error: `unknown event type '${String(type)}'` };
  }

  const version = data["v"];
  if (version !== undefined && version !== 1) {
    return { ok: false, error: `unsupported event version '${String(version)}'` };
  }

  for (const [field, kind] of Object.entries(COMMON_FIELDS)) {
    const error = checkField(data, field, kind);
    if (error !== null) return { ok: false, error };
  }

  for (const [field, kind] of Object.entries(EVENT_FIELDS[type as ServerEventType])) {
    const error = checkField(data, field, kind);
    if (error !== null) return { ok: false, error };
  }

  for (const [field, kind] of Object.entries(OPTIONAL_FIELDS[type as ServerEventType] ?? {})) {
    if (data[field] === undefined) continue;
    const error = checkField(data, field, kind);
    if (error !== null) return { ok: false, error };
  }

  if (type === "turn.metrics") {
    const error = checkStagesMs(data["stages_ms"]);
    if (error !== null) return { ok: false, error };
  }

  return { ok: true, event: data as unknown as ServerEvent };
}

function decodePayload(payload: unknown): string | null {
  if (typeof payload === "string") return payload;
  if (payload instanceof Uint8Array) {
    return new TextDecoder().decode(payload);
  }
  if (payload instanceof ArrayBuffer) {
    return new TextDecoder().decode(payload);
  }
  return null;
}

/**
 * Decode a LiveKit data-channel payload (string, Uint8Array or ArrayBuffer),
 * parse it and validate it. Returns null and warns on the console for
 * anything malformed.
 */
export function parseServerEventPayload(payload: unknown): ServerEvent | null {
  const text = decodePayload(payload);
  if (text === null) {
    console.warn("[duplex] dropped data-channel message: unsupported payload type");
    return null;
  }

  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    console.warn("[duplex] dropped data-channel message: invalid JSON");
    return null;
  }

  const result = validateServerEvent(data);
  if (!result.ok) {
    console.warn(`[duplex] dropped data-channel event: ${result.error}`);
    return null;
  }
  return result.event;
}
