import { describe, expect, it } from "vitest";

import type { ServerEvent } from "./gen/events";
import { initialSessionState, reduceSession, type SessionState } from "./state";

function feed(state: SessionState, ...events: ServerEvent[]): SessionState {
  let current = state;
  for (const event of events) {
    current = reduceSession(current, { type: "session-event", event });
  }
  return current;
}

function ready(recording = false): ServerEvent {
  return {
    type: "session.ready",
    v: 1,
    seq: 1,
    session_id: "s-1",
    disclosure_text: "Hi, I'm an AI assistant.",
    recording,
  };
}

function partial(turnId: number, text: string, seq = 2): ServerEvent {
  return { type: "transcript.partial", v: 1, seq, session_id: "s-1", text, turn_id: turnId };
}

function final(turnId: number, text: string, seq = 3): ServerEvent {
  return { type: "transcript.final", v: 1, seq, session_id: "s-1", text, turn_id: turnId };
}

function agentText(
  turnId: number,
  chunkIndex: number,
  text: string,
  played: boolean,
  seq = 4,
): ServerEvent {
  return {
    type: "agent.text",
    v: 1,
    seq,
    session_id: "s-1",
    chunk_index: chunkIndex,
    played,
    text,
    turn_id: turnId,
  };
}

describe("reduceSession", () => {
  it("starts idle with no turns and recording off", () => {
    const state = initialSessionState();
    expect(state.phase).toBe("idle");
    expect(state.turns).toEqual([]);
    expect(state.recording).toBe(false);
    expect(state.agentState).toBeNull();
  });

  it("moves to live on session.ready and carries the disclosure", () => {
    const state = feed(initialSessionState(), ready(true));
    expect(state.phase).toBe("live");
    expect(state.sessionId).toBe("s-1");
    expect(state.disclosureText).toBe("Hi, I'm an AI assistant.");
    expect(state.statusLine).toContain("Hi, I'm an AI assistant.");
    expect(state.statusKind).toBe("ready");
    expect(state.recording).toBe(true);
  });

  it("tolerates a replayed session.ready without resetting the session", () => {
    let state = feed(initialSessionState(), ready());
    state = feed(state, partial(0, "What are your"));
    state = feed(state, final(0, "What are your hours on Saturday?"));
    state = feed(state, agentText(0, 0, "We are open until six.", true));
    state = feed(state, {
      type: "turn.metrics",
      v: 1,
      seq: 9,
      session_id: "s-1",
      turn_id: 0,
      interrupted: false,
      stages_ms: { endpoint: 120, asr_final: 300 },
    });
    const before = state;

    // The session re-sends `session.ready` on every `client.hello` (K45),
    // now carrying a recording=true the caller never consented to.
    state = feed(state, { ...ready(true), seq: 10 });

    expect(state.phase).toBe("live");
    expect(state.turns).toEqual(before.turns);
    expect(state.turns).toHaveLength(1);
    expect(state.turns[0]?.userText).toBe("What are your hours on Saturday?");
    expect(state.turns[0]?.agentChunks).toHaveLength(1);
    expect(state.turns[0]?.metrics).not.toBeNull();
    expect(state.disclosureText).toBe("Hi, I'm an AI assistant.");
    // A replay is a no-op: no consent flip and no wiped status line.
    expect(state.recording).toBe(false);
    expect(state.statusLine).toBe(before.statusLine);
  });

  it("replaces a partial with the final for the same turn", () => {
    let state = feed(initialSessionState(), partial(0, "Hi, I'd like to"));
    expect(state.turns).toHaveLength(1);
    expect(state.turns[0]?.userText).toBe("Hi, I'd like to");
    expect(state.turns[0]?.userFinal).toBe(false);

    state = feed(state, partial(0, "Hi, I'd like to book"));
    expect(state.turns).toHaveLength(1);
    expect(state.turns[0]?.userText).toBe("Hi, I'd like to book");

    state = feed(state, final(0, "Hi, I'd like to book an assessment."));
    expect(state.turns).toHaveLength(1);
    expect(state.turns[0]?.userText).toBe("Hi, I'd like to book an assessment.");
    expect(state.turns[0]?.userFinal).toBe(true);
  });

  it("keeps turns ordered by turn id even when events arrive out of order", () => {
    const state = feed(initialSessionState(), partial(1, "second"), partial(0, "first"));
    expect(state.turns.map((turn) => turn.turnId)).toEqual([0, 1]);
  });

  it("upserts agent chunks by chunk index", () => {
    let state = feed(initialSessionState(), agentText(0, 0, "Hello", true));
    state = feed(state, agentText(0, 1, " and welcome", true, 5));
    state = feed(state, agentText(0, 1, " and welcome back", true, 6));
    expect(state.turns[0]?.agentChunks).toEqual([
      { chunkIndex: 0, played: true, text: "Hello" },
      { chunkIndex: 1, played: true, text: " and welcome back" },
    ]);
  });

  it("marks a chunk as unplayed when the turn was interrupted", () => {
    const state = feed(initialSessionState(), agentText(0, 2, "Anything else—", false));
    expect(state.turns[0]?.agentChunks[0]?.played).toBe(false);
  });

  it("pairs a tool result with the open call of the same name", () => {
    let state = feed(initialSessionState(), {
      type: "tool.call",
      v: 1,
      seq: 4,
      session_id: "s-1",
      name: "find_slots",
      args_masked: { day: "tuesday" },
      turn_id: 0,
    });
    expect(state.turns[0]?.toolCalls).toEqual([
      { name: "find_slots", ok: null, summary: null },
    ]);
    state = feed(state, {
      type: "tool.result",
      v: 1,
      seq: 5,
      session_id: "s-1",
      name: "find_slots",
      ok: true,
      summary: "3 slots",
      turn_id: 0,
    });
    expect(state.turns[0]?.toolCalls).toEqual([
      { name: "find_slots", ok: true, summary: "3 slots" },
    ]);
  });

  it("records turn.metrics and the interruption flag", () => {
    const state = feed(initialSessionState(), {
      type: "turn.metrics",
      v: 1,
      seq: 9,
      session_id: "s-1",
      turn_id: 3,
      v2v_server_ms: 980,
      interrupted: true,
      stages_ms: {
        endpoint: 170,
        asr_final: 340,
        eot_decision: 210,
        llm_ttft: 260,
        tts_first_audio: 330,
        first_frame_out: 20,
      },
    });
    expect(state.turns[0]?.interrupted).toBe(true);
    expect(state.turns[0]?.metrics?.v2v_server_ms).toBe(980);
    expect(state.statusLine).toContain("980 ms");
  });

  it("shows guardrails on the status line", () => {
    const state = feed(initialSessionState(), {
      type: "guardrail",
      v: 1,
      seq: 10,
      session_id: "s-1",
      kind: "blocked",
    });
    expect(state.statusKind).toBe("guardrail");
    expect(state.statusLine).toBe("Guardrail: blocked");
    expect(state.guardrailKinds).toEqual(["blocked"]);
  });

  it("ends the session on session.end", () => {
    const state = feed(initialSessionState(), ready(), {
      type: "session.end",
      v: 1,
      seq: 11,
      session_id: "s-1",
      reason: "agent_end_call",
    });
    expect(state.phase).toBe("ended");
    expect(state.statusLine).toBe("Session ended (agent_end_call)");
  });

  it("toggles recording consent locally", () => {
    let state = reduceSession(initialSessionState(), { type: "recording-consent", recording: true });
    expect(state.recording).toBe(true);
    state = reduceSession(state, { type: "recording-consent", recording: false });
    expect(state.recording).toBe(false);
  });

  it("handles connect-requested and disconnected", () => {
    let state = reduceSession(initialSessionState(), { type: "connect-requested" });
    expect(state.phase).toBe("connecting");
    state = reduceSession(state, { type: "disconnected", reason: "caller_hangup" });
    expect(state.phase).toBe("ended");
    expect(state.agentState).toBeNull();
    expect(state.statusLine).toBe("Call ended (caller_hangup)");
  });

  it("shows a failure message from the call layer", () => {
    const state = reduceSession(initialSessionState(), {
      type: "failed",
      message: "capacity: the demo line is full",
    });
    expect(state.phase).toBe("ended");
    expect(state.statusLine).toBe("capacity: the demo line is full");
    expect(state.statusKind).toBe("end");
  });

  it("does not mutate the previous state", () => {
    const before = initialSessionState();
    const after = feed(before, partial(0, "hello"));
    expect(before.turns).toEqual([]);
    expect(after.turns).toHaveLength(1);
  });
});
