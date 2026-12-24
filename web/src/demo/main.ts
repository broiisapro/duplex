/**
 * The public demo page. It asks the Worker whether the answering computer is
 * online. If it is, a visitor who passes the human check can make one call;
 * if not, the page offers the video and the trace explorer.
 *
 * The page never asks to record a call, so no sound is saved. The answering side
 * does keep the words, in its trace of the call, and the page says so.
 */

import "../style.css";

import { connect, type RoomConnection } from "../room";
import { initialSessionState, reduceSession, type SessionAction, type SessionState } from "../state";
import { AI_BANNER_TEXT, byId, renderAgentTranscript, renderCallerTranscript } from "../ui";
import { latencyLine } from "./latency";
import { loadTurnstile, type Turnstile } from "./turnstile";
import { DemoRefusedError, fetchLive, requestDemoSession } from "./worker";

const WORKER_URL = import.meta.env.VITE_DEMO_WORKER_URL as string;
const SITE_KEY = import.meta.env.VITE_TURNSTILE_SITE_KEY as string;
const VIDEO_URL = (import.meta.env.VITE_DEMO_VIDEO_URL as string | undefined) ?? "";

const STATUS_EVERY_MS = 15_000;
/** How long the answering computer has to join the call. */
const PICK_UP_MS = 20_000;
const CHECK_NOT_LOADED = "The human check could not be loaded. A blocker may be stopping it.";

let state: SessionState = initialSessionState();
let connection: RoomConnection | null = null;
let live: boolean | null = null;
let message = "";
let humanToken = "";
let turnstile: Turnstile | null = null;
let loadingCheck = false;
let widgetId = "";
let pickUpTimer: number | undefined;
// Goes up whenever a call starts or ends, so that a join that finishes after
// the visitor hung up leaves the room again.
let ticket = 0;

function inCall(): boolean {
  return state.phase === "connecting" || state.phase === "live";
}

function render(): void {
  const showCall = live === true || inCall();
  byId("live-panel").hidden = !showCall;
  byId("offline-panel").hidden = showCall || live === null;

  byId("demo-state").textContent =
    live === null && !showCall
      ? "Checking whether the demo is online…"
      : showCall
        ? "Live now"
        : VIDEO_URL === ""
          ? "Offline — explore a recorded call"
          : "Offline — watch the 90-second demo";

  const button = byId<HTMLButtonElement>("call");
  button.textContent = inCall() ? "Hang up" : "Start a call";
  button.disabled = !inCall() && humanToken === "";

  // Not the session's status line: that one is written for developers.
  byId("call-status").textContent =
    message !== ""
      ? message
      : state.phase === "connecting"
        ? "Connecting…"
        : state.phase === "live"
          ? "On the call. Speak whenever you like."
          : humanToken === ""
          ? "Checking that you are human…"
          : "Ready. Your browser will ask for the microphone.";

  renderCallerTranscript(state);
  renderAgentTranscript(state);
  const metrics = state.turns.flatMap((turn) => (turn.metrics === null ? [] : [turn.metrics]));
  const line = latencyLine(metrics);
  byId("latency").textContent = line;
  byId("latency").hidden = line === "";
}

function apply(action: SessionAction): void {
  state = reduceSession(state, action);
  if (state.phase === "live") window.clearTimeout(pickUpTimer);
  render();
}

/** A token is good for one request, so each attempt needs a new one. */
function newHumanCheck(): void {
  humanToken = "";
  if (turnstile !== null) turnstile.reset(widgetId);
}

async function showHumanCheck(): Promise<void> {
  if (turnstile !== null || loadingCheck) return;
  loadingCheck = true;
  try {
    const loaded = await loadTurnstile();
    turnstile = loaded;
    if (message === CHECK_NOT_LOADED) message = "";
    widgetId = loaded.render(byId("human-check"), {
      sitekey: SITE_KEY,
      callback: (token) => {
        humanToken = token;
        render();
      },
      "expired-callback": () => {
        newHumanCheck();
        render();
      },
      "error-callback": () => {
        humanToken = "";
        message = "The human check failed to run. Reload the page to try again.";
        render();
      },
    });
  } catch {
    message = CHECK_NOT_LOADED;
    render();
  } finally {
    loadingCheck = false;
  }
}

async function checkStatus(): Promise<void> {
  if (inCall()) return;
  live = await fetchLive(WORKER_URL);
  render();
  if (live) await showHumanCheck();
}

function endCall(words: string): void {
  ticket += 1;
  window.clearTimeout(pickUpTimer);
  const active = connection;
  connection = null;
  if (active !== null) void active.disconnect();
  message = words;
  apply({ type: "disconnected", reason: "ended" });
}

async function microphoneAllowed(): Promise<boolean> {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    for (const track of stream.getTracks()) track.stop();
    return true;
  } catch {
    return false;
  }
}

async function startCall(): Promise<void> {
  const mine = ++ticket;
  message = "";
  state = initialSessionState();
  apply({ type: "connect-requested" });

  // Asked first, so that a refused microphone does not use up one of the calls.
  const allowed = await microphoneAllowed();
  if (mine !== ticket) return;
  if (!allowed) {
    endCall("The call needs your microphone. Allow it and try again.");
    return;
  }

  const token = humanToken;
  humanToken = "";
  try {
    const joining = await connect({
      audioElement: byId<HTMLAudioElement>("agent-audio"),
      getSession: () => requestDemoSession(WORKER_URL, token),
      onEvent: (event) => {
        if (mine !== ticket) return;
        apply({ type: "session-event", event });
        if (event.type === "session.end") {
          endCall(
            event.reason === "time_limit"
              ? "The call reached its three-minute limit."
              : "The call has ended.",
          );
        }
      },
      onDisconnected: () => {
        if (mine === ticket) endCall("The call has ended.");
      },
    });
    if (mine !== ticket) {
      void joining.disconnect();
      return;
    }
    connection = joining;
    if (state.phase !== "live") {
      pickUpTimer = window.setTimeout(() => {
        endCall("The computer that answers didn't pick up. Please try again later.");
      }, PICK_UP_MS);
    }
  } catch (error) {
    if (mine !== ticket) return;
    endCall(
      error instanceof DemoRefusedError
        ? error.message
        : "Could not connect the call. Please try again.",
    );
  } finally {
    newHumanCheck();
    render();
  }
}

function onButton(): void {
  if (inCall()) endCall("You hung up.");
  else void startCall();
}

export function init(): void {
  byId("ai-banner").textContent = AI_BANNER_TEXT;
  byId("call").addEventListener("click", onButton);
  if (VIDEO_URL !== "") {
    const video = byId<HTMLVideoElement>("demo-video");
    video.src = VIDEO_URL;
    video.hidden = false;
  }
  render();
  void checkStatus();
  window.setInterval(() => void checkStatus(), STATUS_EVERY_MS);
}

init();
