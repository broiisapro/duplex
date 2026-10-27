/**
 * The single session-state reducer behind the UI. Pure functions only so the
 * whole state machine is unit-testable without a DOM or a backend: the mock
 * room, the LiveKit room and the later trace tooling all feed the same
 * `ServerEvent` stream through `reduceSession`.
 */

import type {
  AgentState,
  ServerEvent,
  ToolCallMadeEvent,
  ToolResultEvent,
  TurnMetricsEvent,
} from "./gen/events";

export type SessionPhase = "idle" | "connecting" | "live" | "ended";

export interface AgentTextChunkView {
  chunkIndex: number;
  played: boolean;
  text: string;
}

export interface ToolCallView {
  name: string;
  /** Short, PII-free result summary; null until the result arrives. */
  summary: string | null;
  ok: boolean | null;
}

export interface TurnView {
  turnId: number;
  userText: string;
  userFinal: boolean;
  interrupted: boolean;
  agentChunks: AgentTextChunkView[];
  toolCalls: ToolCallView[];
  metrics: TurnMetricsEvent | null;
}

export interface SessionState {
  phase: SessionPhase;
  sessionId: string | null;
  disclosureText: string;
  /** The caller's recording-consent toggle; off by default. */
  recording: boolean;
  agentState: AgentState | null;
  statusLine: string;
  statusKind: "info" | "ready" | "turn" | "guardrail" | "end";
  turns: TurnView[];
  guardrailKinds: string[];
}

export type SessionAction =
  | { type: "connect-requested" }
  | { type: "session-event"; event: ServerEvent }
  | { type: "recording-consent"; recording: boolean }
  | { type: "disconnected"; reason: string }
  | { type: "failed"; message: string };

export function initialSessionState(): SessionState {
  return {
    phase: "idle",
    sessionId: null,
    disclosureText: "",
    recording: false,
    agentState: null,
    statusLine: "Not connected.",
    statusKind: "info",
    turns: [],
    guardrailKinds: [],
  };
}

function newTurn(turnId: number): TurnView {
  return {
    turnId,
    userText: "",
    userFinal: false,
    interrupted: false,
    agentChunks: [],
    toolCalls: [],
    metrics: null,
  };
}

/**
 * Find the turn with `turnId`, appending one (and keeping the list ordered by
 * turn id) when it is new. Returns the new list and the turn to change.
 */
function withTurn(
  state: SessionState,
  turnId: number,
): { turns: TurnView[]; turn: TurnView } {
  const index = state.turns.findIndex((turn) => turn.turnId === turnId);
  if (index >= 0) {
    const turn = state.turns[index] as TurnView;
    return { turns: [...state.turns], turn };
  }
  const turn = newTurn(turnId);
  const turns = [...state.turns, turn].sort((a, b) => a.turnId - b.turnId);
  return { turns, turn };
}

function replaceTurn(turns: TurnView[], turn: TurnView): TurnView[] {
  return turns.map((current) => (current.turnId === turn.turnId ? turn : current));
}

function applyAgentText(
  state: SessionState,
  turnId: number,
  chunkIndex: number,
  text: string,
  played: boolean,
): SessionState {
  const { turns, turn } = withTurn(state, turnId);
  const chunk = { chunkIndex, played, text };
  const chunks = [...turn.agentChunks];
  const at = chunks.findIndex((current) => current.chunkIndex === chunkIndex);
  if (at >= 0) {
    chunks[at] = chunk;
  } else {
    chunks.push(chunk);
    chunks.sort((a, b) => a.chunkIndex - b.chunkIndex);
  }
  return { ...state, turns: replaceTurn(turns, { ...turn, agentChunks: chunks }) };
}

function applyToolCall(state: SessionState, event: ToolCallMadeEvent): SessionState {
  const { turns, turn } = withTurn(state, event.turn_id);
  const toolCalls = [...turn.toolCalls, { name: event.name, ok: null, summary: null }];
  return { ...state, turns: replaceTurn(turns, { ...turn, toolCalls }) };
}

function applyToolResult(state: SessionState, event: ToolResultEvent): SessionState {
  const { turns, turn } = withTurn(state, event.turn_id);
  const toolCalls = [...turn.toolCalls];
  let at = -1;
  for (let i = toolCalls.length - 1; i >= 0; i -= 1) {
    const call = toolCalls[i] as ToolCallView;
    if (call.name === event.name && call.ok === null) {
      at = i;
      break;
    }
  }
  if (at >= 0) {
    toolCalls[at] = { name: event.name, ok: event.ok, summary: event.summary };
  } else {
    toolCalls.push({ name: event.name, ok: event.ok, summary: event.summary });
  }
  return { ...state, turns: replaceTurn(turns, { ...turn, toolCalls }) };
}

function applyServerEvent(state: SessionState, event: ServerEvent): SessionState {
  switch (event.type) {
    case "session.ready": {
      // Idempotent on purpose: the session re-sends `session.ready` on every
      // `client.hello` (wave-05 K45). Once the session is live, a replay is a
      // no-op: it must not reset the transcript or the timeline, and it must
      // not overwrite the caller's recording-consent choice either.
      if (state.phase === "live" && state.sessionId === event.session_id) {
        return state;
      }
      return {
        ...state,
        phase: "live",
        sessionId: event.session_id,
        disclosureText: event.disclosure_text,
        recording: event.recording,
        statusLine: `Session ready — ${event.disclosure_text}`,
        statusKind: "ready",
      };
    }
    case "agent.state": {
      return { ...state, agentState: event.state };
    }
    case "transcript.partial": {
      const { turns, turn } = withTurn(state, event.turn_id);
      return {
        ...state,
        turns: replaceTurn(turns, { ...turn, userText: event.text, userFinal: false }),
      };
    }
    case "transcript.final": {
      const { turns, turn } = withTurn(state, event.turn_id);
      return {
        ...state,
        turns: replaceTurn(turns, { ...turn, userText: event.text, userFinal: true }),
      };
    }
    case "agent.text": {
      return applyAgentText(
        state,
        event.turn_id,
        event.chunk_index,
        event.text,
        event.played,
      );
    }
    case "tool.call": {
      return applyToolCall(state, event);
    }
    case "tool.result": {
      return applyToolResult(state, event);
    }
    case "turn.metrics": {
      const { turns, turn } = withTurn(state, event.turn_id);
      const total =
        typeof event.v2v_server_ms === "number"
          ? `${event.v2v_server_ms} ms server voice-to-voice`
          : "no voice-to-voice yet (the turn never reached audio)";
      return {
        ...state,
        statusLine: `Turn ${event.turn_id}: ${total}`,
        statusKind: "turn",
        turns: replaceTurn(turns, {
          ...turn,
          interrupted: event.interrupted,
          metrics: event,
        }),
      };
    }
    case "guardrail": {
      return {
        ...state,
        statusLine: `Guardrail: ${event.kind}`,
        statusKind: "guardrail",
        guardrailKinds: [...state.guardrailKinds, event.kind],
      };
    }
    case "session.end": {
      return {
        ...state,
        phase: "ended",
        statusLine: `Session ended (${event.reason})`,
        statusKind: "end",
      };
    }
    default: {
      return state;
    }
  }
}

export function reduceSession(state: SessionState, action: SessionAction): SessionState {
  switch (action.type) {
    case "connect-requested": {
      return { ...state, phase: "connecting", statusLine: "Connecting…", statusKind: "info" };
    }
    case "session-event": {
      return applyServerEvent(state, action.event);
    }
    case "recording-consent": {
      return {
        ...state,
        recording: action.recording,
        statusLine: action.recording
          ? "Recording consent: on"
          : "Recording consent: off",
        statusKind: "info",
      };
    }
    case "disconnected": {
      return {
        ...state,
        phase: "ended",
        agentState: null,
        statusLine: `Call ended (${action.reason})`,
        statusKind: "end",
      };
    }
    case "failed": {
      return {
        ...state,
        phase: "ended",
        agentState: null,
        statusLine: action.message,
        statusKind: "end",
      };
    }
  }
}
