/**
 * A deterministic, scripted "room" for development and tests: it replays the
 * full happy-path event stream (disclosure, caller partials and final, agent
 * chunks, a tool call, an interruption, metrics, a guardrail) with fixed
 * delays, and captures whatever client events the UI sends. Selected with
 * `?mock=1`; no backend of any kind is involved.
 */

import type { ClientEvent, ServerEvent } from "../gen/events";
import { withClientMeta, type ClientEventBody } from "../validate";

export interface MockStep {
  /** Milliseconds after `start()` at which the event is emitted. */
  atMs: number;
  event: ServerEvent;
}

export interface MockRoom {
  /** Every server event the room has delivered, in order. */
  readonly delivered: ServerEvent[];
  /** Client events the UI sent, in order. */
  readonly sent: ClientEvent[];
  start(): void;
  send(body: ClientEventBody): void;
  stop(): void;
}

export interface MockRoomOptions {
  onEvent: (event: ServerEvent) => void;
  /** Time multiplier; 1 is real time, smaller is faster (tests). */
  speed?: number;
}

const SESSION_ID = "mock-session-0001";
const DISCLOSURE =
  "Hi, you've reached the Harbourview Physio demo line. " +
  "I'm an AI assistant for this fictional clinic. How can I help you today?";

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

type ScriptedEvent = DistributiveOmit<ServerEvent, "seq" | "session_id" | "v">;

function serverEvent(event: ScriptedEvent, seq: number): ServerEvent {
  return { ...event, seq, session_id: SESSION_ID, v: 1 } as ServerEvent;
}

/**
 * The scripted session. Stable forever: tests and docs rely on the exact
 * sequence, so extend it at the end rather than reordering it.
 */
export const MOCK_SCRIPT: readonly MockStep[] = [
  {
    atMs: 0,
    event: serverEvent(
      { type: "session.ready", disclosure_text: DISCLOSURE, recording: false },
      1,
    ),
  },
  { atMs: 150, event: serverEvent({ type: "agent.state", state: "listening" }, 2) },
  {
    atMs: 350,
    event: serverEvent({ type: "transcript.partial", text: "Hi, I'd", turn_id: 0 }, 3),
  },
  {
    atMs: 500,
    event: serverEvent(
      { type: "transcript.partial", text: "Hi, I'd like to book an", turn_id: 0 },
      4,
    ),
  },
  {
    atMs: 650,
    event: serverEvent(
      {
        type: "transcript.partial",
        text: "Hi, I'd like to book an initial assessment next Tuesday afternoon.",
        turn_id: 0,
      },
      5,
    ),
  },
  {
    atMs: 800,
    event: serverEvent(
      {
        type: "transcript.final",
        text: "Hi, I'd like to book an initial assessment next Tuesday afternoon.",
        turn_id: 0,
      },
      6,
    ),
  },
  { atMs: 900, event: serverEvent({ type: "agent.state", state: "thinking" }, 7) },
  {
    atMs: 1050,
    event: serverEvent(
      {
        type: "agent.text",
        chunk_index: 0,
        played: true,
        text: "Hi, you've reached the Harbourview Physio demo line.",
        turn_id: 0,
      },
      8,
    ),
  },
  { atMs: 1150, event: serverEvent({ type: "agent.state", state: "speaking" }, 9) },
  {
    atMs: 1300,
    event: serverEvent(
      {
        type: "agent.text",
        chunk_index: 1,
        played: true,
        text: "I'm an AI assistant for this fictional clinic.",
        turn_id: 0,
      },
      10,
    ),
  },
  {
    atMs: 1450,
    event: serverEvent(
      {
        type: "tool.call",
        name: "find_slots",
        args_masked: { day: "tuesday", service: "initial_assessment" },
        turn_id: 0,
      },
      11,
    ),
  },
  {
    atMs: 1600,
    event: serverEvent(
      {
        type: "tool.result",
        name: "find_slots",
        ok: true,
        summary: "3 slots on Tuesday afternoon",
        turn_id: 0,
      },
      12,
    ),
  },
  {
    atMs: 1750,
    event: serverEvent(
      {
        type: "agent.text",
        chunk_index: 2,
        played: true,
        text: "I can offer Tuesday at 2:00 pm with Dana. Shall I confirm that for you?",
        turn_id: 0,
      },
      13,
    ),
  },
  {
    atMs: 1900,
    event: serverEvent(
      { type: "transcript.partial", text: "Wait —", turn_id: 1 },
      14,
    ),
  },
  { atMs: 2050, event: serverEvent({ type: "agent.state", state: "interrupted" }, 15) },
  {
    atMs: 2200,
    event: serverEvent(
      {
        type: "agent.text",
        chunk_index: 3,
        played: false,
        text: "Alright, I'll go ahead with the booking then—",
        turn_id: 0,
      },
      16,
    ),
  },
  {
    atMs: 2350,
    event: serverEvent(
      {
        type: "turn.metrics",
        interrupted: true,
        // A barge-in that lands before end-of-turn decision: the stage is a
        // gap in the waterfall, and the pause is measured on the server clock.
        stages_ms: {
          endpoint: 170,
          asr_final: 340,
          llm_ttft: 260,
          tts_first_audio: 330,
          first_frame_out: 20,
        },
        server_pause_ms: 48,
        turn_id: 0,
        v2v_server_ms: 980,
      },
      17,
    ),
  },
  {
    atMs: 2500,
    event: serverEvent(
      {
        type: "transcript.final",
        text: "Wait — can you check Thursday afternoon instead?",
        turn_id: 1,
      },
      18,
    ),
  },
  { atMs: 2650, event: serverEvent({ type: "agent.state", state: "thinking" }, 19) },
  {
    atMs: 2800,
    event: serverEvent(
      {
        type: "agent.text",
        chunk_index: 0,
        played: true,
        text: "Of course, let me check Thursday afternoon.",
        turn_id: 1,
      },
      20,
    ),
  },
  { atMs: 2950, event: serverEvent({ type: "agent.state", state: "speaking" }, 21) },
  {
    atMs: 3100,
    event: serverEvent(
      {
        type: "tool.call",
        name: "confirm_booking",
        args_masked: { proposal_id: "prop-mock-0001" },
        turn_id: 1,
      },
      22,
    ),
  },
  {
    atMs: 3250,
    event: serverEvent(
      {
        type: "tool.result",
        name: "confirm_booking",
        ok: false,
        summary: "blocked: the proposed slot was not read back",
        turn_id: 1,
      },
      23,
    ),
  },
  { atMs: 3400, event: serverEvent({ type: "guardrail", kind: "blocked" }, 24) },
  {
    atMs: 3550,
    event: serverEvent(
      {
        type: "agent.text",
        chunk_index: 1,
        played: true,
        text: "I can't confirm that one yet — let me read Thursday's offer back first.",
        turn_id: 1,
      },
      25,
    ),
  },
  {
    atMs: 3700,
    event: serverEvent(
      {
        type: "turn.metrics",
        interrupted: false,
        stages_ms: {
          endpoint: 180,
          asr_final: 310,
          eot_decision: 200,
          llm_ttft: 240,
          tts_first_audio: 350,
          first_frame_out: 25,
        },
        turn_id: 1,
        v2v_server_ms: 1120,
      },
      26,
    ),
  },
  {
    // The session repeats `session.ready` on every client.hello (K45); the
    // page must treat it as a no-op once it is live.
    atMs: 3850,
    event: serverEvent(
      { type: "session.ready", disclosure_text: DISCLOSURE, recording: false },
      27,
    ),
  },
];

export function createMockRoom(options: MockRoomOptions): MockRoom {
  const speed = options.speed ?? 1;
  const delivered: ServerEvent[] = [];
  const sent: ClientEvent[] = [];
  const timers: ReturnType<typeof setTimeout>[] = [];
  let running = false;
  let clientSeq = 1;

  return {
    delivered,
    sent,
    start(): void {
      if (running) return;
      running = true;
      for (const step of MOCK_SCRIPT) {
        timers.push(
          setTimeout(() => {
            if (running) {
              delivered.push(step.event);
              options.onEvent(step.event);
            }
          }, step.atMs * speed),
        );
      }
    },
    send(body: ClientEventBody): void {
      sent.push(withClientMeta(body, clientSeq, SESSION_ID));
      clientSeq += 1;
    },
    stop(): void {
      running = false;
      for (const timer of timers.splice(0)) {
        clearTimeout(timer);
      }
    },
  };
}
