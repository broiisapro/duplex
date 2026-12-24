/**
 * DOM rendering for the session screen. `renderSession` is a pure view over
 * `SessionState`, so main.ts can call it after every reducer step.
 */

import { buildHudLayout, renderHud } from "./hud";
import type { SessionState, TurnView } from "./state";

export const AI_BANNER_TEXT = "You are talking to an AI";

export function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (element === null) {
    throw new Error(`missing element #${id}`);
  }
  return element as T;
}

function chunkElement(text: string, played: boolean): HTMLLIElement {
  const item = document.createElement("li");
  item.className = played ? "chunk played" : "chunk unplayed";
  item.textContent = text;
  if (!played) {
    item.title = "cut short by the interruption";
  }
  return item;
}

function turnItem(turn: TurnView, className: string): HTMLLIElement {
  const item = document.createElement("li");
  item.className = className;
  item.dataset.turnId = String(turn.turnId);
  return item;
}

export function renderCallerTranscript(state: SessionState): void {
  const list = byId<HTMLOListElement>("caller-transcript");
  const items: HTMLLIElement[] = [];
  for (const turn of state.turns) {
    if (turn.userText === "") continue;
    const item = turnItem(turn, turn.userFinal ? "turn final" : "turn partial");
    item.textContent = turn.userText;
    items.push(item);
  }
  list.replaceChildren(...items);
}

export function renderAgentTranscript(state: SessionState): void {
  const list = byId<HTMLOListElement>("agent-transcript");
  const items: HTMLLIElement[] = [];
  for (const turn of state.turns) {
    if (turn.agentChunks.length === 0) continue;
    const item = turnItem(turn, "turn agent-turn");
    for (const chunk of turn.agentChunks) {
      item.append(chunkElement(chunk.text, chunk.played));
    }
    items.push(item);
  }
  list.replaceChildren(...items);
}

export function renderSession(state: SessionState): void {
  const connect = byId<HTMLButtonElement>("connect");
  const consent = byId<HTMLInputElement>("consent");
  const agentState = byId<HTMLSpanElement>("agent-state");
  const status = byId<HTMLParagraphElement>("session-status");
  const banner = byId<HTMLParagraphElement>("ai-banner");

  banner.textContent = AI_BANNER_TEXT;

  // Stays enabled while connecting so an in-flight join can be cancelled.
  const inCall = state.phase === "live" || state.phase === "connecting";
  connect.textContent = inCall ? "Hang up" : "Connect";

  consent.checked = state.recording;
  consent.disabled = state.phase !== "live";

  const currentState = state.agentState ?? "idle";
  agentState.textContent = currentState;
  agentState.dataset.state = currentState;

  status.textContent = state.statusLine;
  status.className = `status-line status-${state.statusKind}`;

  renderCallerTranscript(state);
  renderAgentTranscript(state);

  const metrics = state.turns.flatMap((turn) => (turn.metrics === null ? [] : [turn.metrics]));
  renderHud(byId<HTMLElement>("hud"), buildHudLayout(metrics));
}
