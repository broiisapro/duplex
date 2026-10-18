import "./style.css";

import { resolveAgentBaseUrl, SessionCapacityError, SessionRequestError } from "./api";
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

let state: SessionState = initialSessionState();
let mockRoom: MockRoom | null = null;
let connection: RoomConnection | null = null;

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
  apply({ type: "connect-requested" });

  if (MOCK_MODE) {
    mockRoom = createMockRoom({
      onEvent: (event) => apply({ type: "session-event", event }),
    });
    window.__duplexMock = mockRoom;
    mockRoom.start();
    return;
  }

  try {
    connection = await connect({
      agentBase: resolveAgentBaseUrl(window.location, search),
      audioElement: byId<HTMLAudioElement>("agent-audio"),
      onEvent: (event) => apply({ type: "session-event", event }),
      onDisconnected: (reason) => {
        connection = null;
        apply({ type: "disconnected", reason });
      },
    });
  } catch (error) {
    apply({ type: "failed", message: describeFailure(error) });
  }
}

function endSession(reason: string): void {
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
