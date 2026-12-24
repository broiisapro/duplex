/* This file is produced by make schemas from schemas/*.json; do not edit. */

/**
 * A whole run: ``evals/results/<run>/summary.json``.
 */
export interface EvalSummary {
  /**
   * SHA-256 of the agent's effective settings, 64 lowercase hex characters; null when the run did not record it.
   */
  agent_config_sha256?: string | null;
  /**
   * Total run wall time, seconds.
   */
  duration_s?: number | null;
  engines: EvalEngines;
  /**
   * Full git SHA of the agent revision under test.
   */
  git_sha: string;
  /**
   * Machine load averages (1, 5, 15 min) at run start.
   */
  load_avg?: number[];
  metrics?: EvalMetrics;
  /**
   * Number of scenario executions (with repeats).
   */
  n_runs?: number;
  /**
   * Number of scenario definitions included.
   */
  n_scenarios: number;
  /**
   * One entry per scenario execution.
   */
  per_scenario?: ScenarioResult[];
  /**
   * How many times the suite was repeated.
   */
  repeat?: number;
  /**
   * Run identifier, e.g. 'p1-20261018-101500'.
   */
  run_id: string;
  /**
   * Summary schema version; always 'eval-summary.v1' for this shape.
   */
  schema_version?: "eval-summary.v1";
  /**
   * Run-level seed.
   */
  seed?: number;
  /**
   * Concurrency levels run, e.g. [1, 4, 8].
   *
   * @minItems 1
   */
  sessions?: [number, ...number[]];
  /**
   * Wall-clock ISO-8601 start time, for reports only; never for durations.
   */
  started_at?: string | null;
  /**
   * Suite name, e.g. 'full' | 'ci' | 'concurrency'.
   */
  suite: string;
}
/**
 * Engines used by role.
 */
export interface EvalEngines {
  /**
   * ASR engine, e.g. 'parakeet' | 'fake'.
   */
  asr: string;
  /**
   * End-of-turn detector, e.g. 'smart-turn' | 'silence'.
   */
  eot?: string | null;
  /**
   * LLM provider, e.g. 'mlx' | 'recorded' | 'openai_compat'.
   */
  llm: string;
  /**
   * 'livekit' | 'loopback'.
   */
  transport?: string;
  /**
   * TTS engine, e.g. 'kokoro' | 'fake'.
   */
  tts: string;
  /**
   * VAD engine, e.g. 'silero'.
   */
  vad?: string | null;
  [k: string]: unknown;
}
/**
 * Aggregate metrics for the run.
 */
export interface EvalMetrics {
  /**
   * Interruption onset to first >=100 ms window below -45 dBFS, caller clock.
   */
  bargein_ms?: Percentiles | null;
  /**
   * WER of the agent's final transcripts against the scripted caller text.
   */
  caller_wer?: number | null;
  /**
   * Sessions whose first agent utterance contained the AI disclosure.
   */
  disclosure_rate?: number | null;
  /**
   * Cancelled agent turns during backchannel/noise events over those events.
   */
  false_interruption_rate?: number | null;
  /**
   * Pauses that resumed instead of cancelling (barge-in decisions).
   */
  false_pause_rate?: number | null;
  /**
   * Total guardrail violations across the run (must be 0).
   */
  guardrail_violations?: number | null;
  /**
   * Genuine interruptions where audio did not stop within 1,500 ms.
   */
  missed_interruption_rate?: number | null;
  /**
   * Turns cancelled by the agent hearing its own audio (echo_leak family).
   */
  self_interruption_rate?: number | null;
  /**
   * VAD speech start to clear_playback, server clock.
   */
  server_pause_ms?: Percentiles | null;
  /**
   * Sessions where tasks or resources leaked after teardown.
   */
  session_leaks?: number | null;
  /**
   * Per-stage latency percentiles, server clock.
   */
  stages_ms?: StagesMs | null;
  /**
   * Scenarios where the final clinic state matched and guardrails held.
   */
  task_success_rate?: number | null;
  /**
   * Voice-to-voice latency, caller clock: first agent frame with RMS > -45 dBFS minus the last injected caller speech sample (PRD FR-1.22).
   */
  v2v_ms?: Percentiles | null;
}
/**
 * A latency sample set with percentiles and its sample count.
 */
export interface Percentiles {
  /**
   * Number of samples in the set.
   */
  n: number;
  /**
   * Median, ms.
   */
  p50?: number | null;
  /**
   * 95th percentile, ms.
   */
  p95?: number | null;
  /**
   * 99th percentile, ms.
   */
  p99?: number | null;
}
/**
 * Per-stage latency percentiles from server ``turn.metrics`` (PRD FR-1.26).
 */
export interface StagesMs {
  /**
   * Speech end to final ASR transcript.
   */
  asr_final?: Percentiles | null;
  /**
   * VAD speech end to committed turn (endpointing delay).
   */
  endpoint?: Percentiles | null;
  /**
   * Speech end to end-of-turn decision.
   */
  eot_decision?: Percentiles | null;
  /**
   * First synthesized audio to first outbound frame.
   */
  first_frame_out?: Percentiles | null;
  /**
   * Turn commit to the LLM's first token.
   */
  llm_ttft?: Percentiles | null;
  /**
   * First LLM text to first synthesized audio.
   */
  tts_first_audio?: Percentiles | null;
  [k: string]: unknown;
}
/**
 * One scenario's outcome within a run.
 */
export interface ScenarioResult {
  /**
   * This scenario's barge-in reaction time.
   */
  bargein_ms?: Percentiles | null;
  /**
   * This scenario's caller WER.
   */
  caller_wer?: number | null;
  /**
   * Whether the AI disclosure was the first agent utterance.
   */
  disclosure_seen?: boolean | null;
  /**
   * Human-readable reason when success=False.
   */
  failure_reason?: string | null;
  /**
   * The scenario family.
   */
  family:
    | "booking"
    | "reschedule"
    | "cancel"
    | "faq"
    | "interruption"
    | "backchannel"
    | "noise"
    | "guardrail"
    | "echo_leak"
    | "persona";
  /**
   * Guardrail violations in this scenario's sessions.
   */
  guardrail_violations?: number;
  /**
   * Concurrency level this execution ran at, when the runner reports it.
   */
  level?: number | null;
  /**
   * Network profile the caller ran under, e.g. 'loss_2'; null outside such runs.
   */
  network?: string | null;
  /**
   * Zero-based repeat index within the run.
   */
  repeat?: number;
  /**
   * The scenario id.
   */
  scenario_id: string;
  sessions?: SessionStats;
  /**
   * Whether the scenario met its expected outcome.
   */
  success: boolean;
  /**
   * This scenario's voice-to-voice latency.
   */
  v2v_ms?: Percentiles | null;
}
/**
 * Per-session counters.
 */
export interface SessionStats {
  /**
   * Sessions that ended without a crash.
   */
  completed?: number;
  /**
   * Outbound frames never sent.
   */
  dropped_frame_rate?: number | null;
  /**
   * ModelHost queue wait p95 during the scenario.
   */
  host_wait_p95_ms?: number | null;
  /**
   * Outbound frames sent after their deadline.
   */
  late_frame_rate?: number | null;
  /**
   * Number of sessions run for this scenario.
   */
  n?: number;
  /**
   * Peak agent-process RSS during the scenario, MB.
   */
  peak_rss_mb?: number | null;
}
