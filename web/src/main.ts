import "./style.css";

import { resolveAgentBaseUrl, resolveEvalScript, SessionCapacityError, SessionRequestError } from "./api";
import { createMockRoom, type MockRoom } from "./dev/mockRoom";
import { connect, type RoomConnection } from "./room";
import {
  initialSessionState,
  reduceSession,
  type SessionAction,
  type SessionState,
} from "./state";
import { byId, renderSession } from "./ui";
import type { ClientEventBody } from "./validate";

declare global {
  interface Window {
    /** Set in `?mock=1` mode so browser tests can inspect sent client events. */
    __duplexMock?: MockRoom;
  }
}

export const APP_NAME = "Duplex";

const search = new URLSearchParams(window.location.search);
const MOCK_MODE = search.get("mock") === "1";
// Test-only: `?eval=<name>` asks a fake-engine agent for a scripted session.
// api.ts only forwards it when `/api/health` reports fake engines.
const EVAL_SCRIPT = MOCK_MODE ? null : resolveEvalScript(search);

let state: SessionState = initialSessionState();
let mockRoom: MockRoom | null = null;
let connection: RoomConnection | null = null;
// Incremented on every start/end so an in-flight join that resolves after
// the caller hung up disconnects itself instead of coming alive.
let sessionTicket = 0;

function apply(action: SessionAction): void {
  state = reduceSession(state, action);
  renderSession(state);
}

function sendClientEvent(body: ClientEventBody): void {
  mockRoom?.send(body);
  if (connection !== null) {
    void connection.send(body);
  }
}

/** The box stays ticked from one call to the next, but each new call has to be told. */
function sendStandingConsent(): void {
  if (state.recording) sendClientEvent({ type: "consent.update", recording: true });
}

function describeFailure(error: unknown): string {
  if (error instanceof SessionCapacityError) {
    return error.message;
  }
  if (error instanceof SessionRequestError) {
    return `Could not reach the agent: ${error.message}`;
  }
  return `Could not connect: ${error instanceof Error ? error.message : String(error)}`;
}

async function startSession(): Promise<void> {
  const ticket = ++sessionTicket;
  apply({ type: "connect-requested" });

  if (MOCK_MODE) {
    mockRoom = createMockRoom({
      onEvent: (event) => apply({ type: "session-event", event }),
    });
    window.__duplexMock = mockRoom;
    mockRoom.start();
    sendStandingConsent();
    return;
  }

  try {
    const joining = await connect({
      agentBase: resolveAgentBaseUrl(window.location, search),
      audioElement: byId<HTMLAudioElement>("agent-audio"),
      onEvent: (event) => apply({ type: "session-event", event }),
      evalScript: EVAL_SCRIPT ?? undefined,
      onDisconnected: (reason) => {
        if (connection === joining) connection = null;
        apply({ type: "disconnected", reason });
      },
    });
    if (ticket !== sessionTicket) {
      void joining.disconnect();
      return;
    }
    connection = joining;
    sendStandingConsent();
  } catch (error) {
    if (ticket !== sessionTicket) return;
    apply({ type: "failed", message: describeFailure(error) });
  }
}

function endSession(reason: string): void {
  sessionTicket += 1;
  mockRoom?.stop();
  mockRoom = null;
  window.__duplexMock = undefined;
  const active = connection;
  connection = null;
  if (active !== null) {
    void active.disconnect();
  }
  apply({ type: "disconnected", reason });
}

function toggleSession(): void {
  if (state.phase === "live" || state.phase === "connecting") {
    endSession("caller_hangup");
  } else {
    void startSession();
  }
}

function onConsentChange(recording: boolean): void {
  apply({ type: "recording-consent", recording });
  if (state.phase !== "live") return;
  sendClientEvent({ type: "consent.update", recording });
}

export function init(): void {
  document.title = APP_NAME;
  document.getElementById("connect")?.addEventListener("click", toggleSession);
  document.getElementById("consent")?.addEventListener("change", (event) => {
    onConsentChange((event.target as HTMLInputElement).checked);
  });
  renderSession(state);
}

init();
