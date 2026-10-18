/* This file is produced by make schemas from schemas/*.json; do not edit. */

/**
 * A whole session trace: ``runs/<session_id>/trace.v1.json``.
 */
export interface TraceFile {
  /**
   * Engines used by role, e.g. {'asr': 'parakeet', 'llm': 'qwen3-4b'}.
   */
  engines?: {
    [k: string]: string;
  };
  /**
   * Trace schema version; always 'trace.v1' for this shape.
   */
  schema_version?: "trace.v1";
  /**
   * Why the session ended: caller_hangup | agent_end_call | max_turns | error | timeout.
   */
  session_end_reason?: string | null;
  /**
   * Session identifier, e.g. 's-0001'.
   */
  session_id: string;
  /**
   * Turns in session order.
   */
  turns?: TurnTrace[];
}
/**
 * One user turn: text, interruption flag, stage marks and tool calls.
 */
export interface TurnTrace {
  /**
   * Agent text actually played, tracked at chunk granularity. When the turn was interrupted the entry ends with an em dash.
   */
  agent_text_played?: string;
  /**
   * True when a confirmed barge-in cancelled the turn.
   */
  interrupted?: boolean;
  t?: TurnMarks;
  /**
   * Every tool call attempted during the turn, in order.
   */
  tool_calls?: ToolCallTrace[];
  /**
   * Monotonic per-session turn number.
   */
  turn_id: number;
  /**
   * Final ASR transcript of the caller for this turn ('' when none).
   */
  user_text?: string;
}
/**
 * Stage timing marks (int ns).
 */
export interface TurnMarks {
  /**
   * The turn's final ASR transcript was produced.
   */
  asr_final?: number | null;
  /**
   * End-of-turn decision (the endpointer committed the turn).
   */
  eot?: number | null;
  /**
   * The first outbound audio frame for the turn reached the transport.
   */
  first_frame_out?: number | null;
  /**
   * The LLM emitted its first output token (PRD 'llm_first_token').
   */
  llm_first_token?: number | null;
  /**
   * Time of the last caller speech sample of the turn, per the VAD segment.
   */
  speech_end?: number | null;
  /**
   * First synthesized audio frame for the turn was ready.
   */
  tts_first_audio?: number | null;
  [k: string]: unknown;
}
/**
 * One tool call made during a turn.
 */
export interface ToolCallTrace {
  /**
   * JSON-encoded tool arguments, as emitted by the LLM.
   */
  args_json?: string | null;
  /**
   * Provider-assigned tool call id.
   */
  call_id: string;
  /**
   * Tool error code or message when ok=False.
   */
  error?: string | null;
  /**
   * Tool name as exposed to the LLM.
   */
  name: string;
  /**
   * False when the tool returned an error.
   */
  ok?: boolean | null;
  /**
   * Tool call duration in integer milliseconds (server monotonic).
   */
  t_ms?: number | null;
}
