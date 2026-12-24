/* This file is produced by make schemas from schemas/*.json; do not edit. */

export type DataChannelEvent = ServerEvent | ClientEvent;
export type ServerEvent =
  | SessionReadyEvent
  | AgentStateEvent
  | TranscriptPartialEvent
  | TranscriptFinalEvent
  | AgentTextEvent
  | ToolCallMadeEvent
  | ToolResultEvent
  | TurnMetricsEvent
  | GuardrailEvent
  | SessionEndEvent;
export type AgentState = "listening" | "thinking" | "speaking" | "paused" | "interrupted";
export type ClientEvent = ConsentUpdateEvent | ClientHelloEvent;

/**
 * The agent joined the room and is ready to listen.
 */
export interface SessionReadyEvent {
  disclosure_text: string;
  recording: boolean;
  seq: number;
  session_id: string;
  type?: "session.ready";
  v?: 1;
}
/**
 * The agent's turn-taking state changed.
 */
export interface AgentStateEvent {
  seq: number;
  session_id: string;
  state: AgentState;
  type?: "agent.state";
  v?: 1;
}
/**
 * A streaming partial of the caller's current user turn.
 */
export interface TranscriptPartialEvent {
  seq: number;
  session_id: string;
  text: string;
  turn_id: number;
  type?: "transcript.partial";
  v?: 1;
}
/**
 * The committed transcript of a user turn.
 */
export interface TranscriptFinalEvent {
  seq: number;
  session_id: string;
  text: string;
  turn_id: number;
  type?: "transcript.final";
  v?: 1;
}
/**
 * A chunk of agent text as it is spoken; ``played`` is False once cut short.
 */
export interface AgentTextEvent {
  chunk_index: number;
  played: boolean;
  seq: number;
  session_id: string;
  text: string;
  turn_id: number;
  type?: "agent.text";
  v?: 1;
}
/**
 * The agent is invoking a tool; ``args_masked`` has PII masked out.
 */
export interface ToolCallMadeEvent {
  args_masked: {
    [k: string]: unknown;
  };
  name: string;
  seq: number;
  session_id: string;
  turn_id: number;
  type?: "tool.call";
  v?: 1;
}
/**
 * A tool call finished; ``summary`` is a short, PII-free description.
 */
export interface ToolResultEvent {
  name: string;
  ok: boolean;
  seq: number;
  session_id: string;
  summary: string;
  turn_id: number;
  type?: "tool.result";
  v?: 1;
}
/**
 * Per-turn latency waterfall, sent for every turn, complete or not.
 *
 * ``stages_ms`` keeps the stages that were measured; ``v2v_server_ms`` is
 * omitted when the turn never produced a first audio frame (so the server
 * span cannot be computed), and ``server_pause_ms`` is the VAD SpeechStart →
 * ``clear_playback()`` latency of the barge-in that paused or ended this turn
 * (the latest one), omitted when no barge-in touched the turn.  Both are
 * measured on the server clock only.
 *
 * The last three fields describe an early reply, one started before the end
 * of the turn was decided: whether one was started, whether it became the
 * answer, and how many generated tokens were thrown away.  Each is omitted
 * when it was not recorded; ``False`` and ``0`` are real values and are sent.
 */
export interface TurnMetricsEvent {
  interrupted: boolean;
  seq: number;
  server_pause_ms?: number | null;
  session_id: string;
  speculative_started?: boolean | null;
  speculative_used?: boolean | null;
  stages_ms: StagesMs;
  turn_id: number;
  type?: "turn.metrics";
  v?: 1;
  v2v_server_ms?: number | null;
  wasted_tokens?: number | null;
}
/**
 * Per-stage server durations in milliseconds for one agent turn.
 *
 * The keys are the PRD section 9 stage names; ``v2v_server_ms`` on
 * :class:`TurnMetricsEvent` is the server-side sum, not the caller-measured
 * voice-to-voice latency (which only the caller's clock may compute).
 *
 * Every stage is optional: a turn that never reached a stage (interrupted
 * before the first audio frame, disclosure with no caller speech, detector
 * skipped in silence mode) leaves that key out instead of reporting a zero it
 * did not measure.  The model accepts an explicit ``null`` for the same
 * reason but never writes one: serialization omits unknown stages.
 */
export interface StagesMs {
  asr_final?: number | null;
  endpoint?: number | null;
  eot_decision?: number | null;
  first_frame_out?: number | null;
  llm_ttft?: number | null;
  tts_first_audio?: number | null;
}
/**
 * A guardrail fired. Known kinds: ``blocked`` (a policy-blocked tool call),
 * ``medical``, ``emergency``, ``off_domain`` (see PRD FR-1.17/FR-1.18).
 */
export interface GuardrailEvent {
  kind: string;
  seq: number;
  session_id: string;
  type?: "guardrail";
  v?: 1;
}
/**
 * The session ended; ``reason`` is a short machine-readable string.
 */
export interface SessionEndEvent {
  reason: string;
  seq: number;
  session_id: string;
  type?: "session.end";
  v?: 1;
}
/**
 * The caller toggled recording consent.
 */
export interface ConsentUpdateEvent {
  recording: boolean;
  seq: number;
  session_id: string;
  type?: "consent.update";
  v?: 1;
}
/**
 * First client message: user agent, browser AEC flag, headphone flag.
 */
export interface ClientHelloEvent {
  aec: boolean;
  headphones?: boolean | null;
  seq: number;
  session_id: string;
  type?: "client.hello";
  ua: string;
  v?: 1;
}
