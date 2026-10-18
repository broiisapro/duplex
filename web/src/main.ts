import "./style.css";

import { createMockRoom, type MockRoom } from "./dev/mockRoom";
import type { ClientEvent } from "./gen/events";
import {
  initialSessionState,
  reduceSession,
  type SessionAction,
  type SessionState,
} from "./state";
import { renderSession } from "./ui";

declare global {
  interface Window {
    /** Set in `?mock=1` mode so browser tests can inspect sent client events. */
    __duplexMock?: MockRoom;
  }
}

export const APP_NAME = "Duplex";

const MOCK_MODE = new URLSearchParams(window.location.search).get("mock") === "1";

let state: SessionState = initialSessionState();
let mockRoom: MockRoom | null = null;
let clientSeq = 1;

function apply(action: SessionAction): void {
  state = reduceSession(state, action);
  renderSession(state);
}

function sendClientEvent(event: ClientEvent): void {
  // The real LiveKit room takes over this dispatch in the room-client change.
  mockRoom?.send(event);
}

function startSession(): void {
  apply({ type: "connect-requested" });
  if (MOCK_MODE) {
    mockRoom = createMockRoom({
      onEvent: (event) => apply({ type: "session-event", event }),
    });
    window.__duplexMock = mockRoom;
    mockRoom.start();
    return;
  }
  apply({ type: "disconnected", reason: "no backend wired yet" });
}

function endSession(reason: string): void {
  mockRoom?.stop();
  mockRoom = null;
  window.__duplexMock = undefined;
  apply({ type: "disconnected", reason });
}

function toggleSession(): void {
  if (state.phase === "live" || state.phase === "connecting") {
    endSession("caller_hangup");
  } else {
    startSession();
  }
}

function onConsentChange(recording: boolean): void {
  apply({ type: "recording-consent", recording });
  if (state.phase !== "live") return;
  sendClientEvent({
    type: "consent.update",
    v: 1,
    seq: clientSeq,
    session_id: state.sessionId ?? "",
    recording,
  });
  clientSeq += 1;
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
