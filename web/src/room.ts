/**
 * The browser's LiveKit room: session request, microphone publish, agent
 * audio playback and the `duplex.events` data channel.
 *
 * `connect()` does the whole join:
 *   1. POST /api/session (see api.ts) -> session id, room, token, URL
 *   2. livekit-client Room.connect(livekit_url, token)
 *   3. send `client.hello` immediately, without waiting for the microphone:
 *      it is what tells the agent the caller is present, and a
 *      slow permission prompt must not miss the session's join timeout
 *   4. publish the microphone with AEC/NS/AGC explicitly requested
 *   5. subscribe the agent's audio (identity `agent-<session_id>`) into the
 *      page's <audio> element
 *   6. listen on the reliable `duplex.events` topic and hand every validated
 *      event to the caller (the reducer)
 *
 * The only LiveKit URL and token ever used are the ones the session response
 * carries; nothing is hard-coded or stored here.
 */

import {
  DisconnectReason,
  Room,
  RoomEvent,
  Track,
  type RemoteParticipant,
  type RemoteTrack,
  type RemoteTrackPublication,
} from "livekit-client";

import { requestSession, type EvalScript, type SessionResponse } from "./api";
import type { ServerEvent } from "./gen/events";
import { parseServerEventPayload, withClientMeta, type ClientEventBody } from "./validate";

/** Reliable data-channel topic carrying the agent's event stream. */
export const EVENTS_TOPIC = "duplex.events";

/** The slice of livekit-client's Room this module uses; faked in tests. */
export type RoomLike = Pick<Room, "connect" | "disconnect" | "on" | "off" | "localParticipant">;

export interface ConnectOptions {
  /** Base URL of the agent server, e.g. http://127.0.0.1:8080. */
  agentBase?: string;
  /** Where the session comes from instead of the agent server (the public demo). */
  getSession?: () => Promise<SessionResponse>;
  /** Element the agent's audio track is attached to. */
  audioElement: HTMLAudioElement;
  /** Every validated `duplex.events` event, in arrival order. */
  onEvent: (event: ServerEvent) => void;
  /** Fired when the transport drops (not on a caller-initiated hang-up). */
  onDisconnected?: (reason: string) => void;
  voice?: string;
  /** Test-only scripted session; api.ts forwards it only to a fake-engine server. */
  evalScript?: EvalScript;
  fetchFn?: typeof fetch;
  /** Injected by tests; defaults to `new Room()`. */
  createRoom?: () => RoomLike;
}

export interface RoomConnection {
  readonly session: SessionResponse;
  /** Send a client event on the reliable events topic. */
  send(body: ClientEventBody): Promise<void>;
  /** Detach listeners and tracks and leave the room. Idempotent. */
  disconnect(): Promise<void>;
}

function describeDisconnect(reason: unknown): string {
  if (typeof reason === "number") {
    return DisconnectReason[reason] ?? `reason_${reason}`;
  }
  return "disconnected";
}

export async function connect(options: ConnectOptions): Promise<RoomConnection> {
  const session = await (options.getSession?.() ??
    requestSession(options.agentBase ?? "", {
      voice: options.voice,
      evalScript: options.evalScript,
      fetchFn: options.fetchFn,
    }));

  const room = (options.createRoom ?? (() => new Room()))();
  const agentIdentity = `agent-${session.session_id}`;
  const attached: RemoteTrack[] = [];

  const onTrackSubscribed = (
    track: RemoteTrack,
    _publication: RemoteTrackPublication,
    participant: RemoteParticipant,
  ): void => {
    if (track.kind === Track.Kind.Audio && participant.identity === agentIdentity) {
      track.attach(options.audioElement);
      attached.push(track);
    }
  };

  const onDataReceived = (
    payload: Uint8Array,
    _participant?: RemoteParticipant,
    _kind?: unknown,
    topic?: string,
  ): void => {
    if (topic !== EVENTS_TOPIC) return;
    const event = parseServerEventPayload(payload);
    if (event !== null) options.onEvent(event);
  };

  const onDisconnected = (reason?: unknown): void => {
    options.onDisconnected?.(describeDisconnect(reason));
  };

  room.on(RoomEvent.TrackSubscribed, onTrackSubscribed);
  room.on(RoomEvent.DataReceived, onDataReceived);
  room.on(RoomEvent.Disconnected, onDisconnected);

  let seq = 1;
  const send = async (body: ClientEventBody): Promise<void> => {
    const payload = new TextEncoder().encode(
      JSON.stringify(withClientMeta(body, seq, session.session_id)),
    );
    seq += 1;
    await room.localParticipant.publishData(payload, {
      reliable: true,
      topic: EVENTS_TOPIC,
    });
  };

  await room.connect(session.livekit_url, session.token);

  // A join that fails from here on must leave the room, or the agent would
  // stay in a call that nobody is in.
  const giveUp = async (error: unknown): Promise<never> => {
    await room.disconnect().catch(() => {});
    throw error;
  };

  // Start capture first, but do not wait for it: the permission prompt can
  // take longer than the session's 5 s `caller_never_joined` timeout, and
  // `client.hello` is what tells the agent the caller is in the room.
  const microphone = room.localParticipant.setMicrophoneEnabled(true, {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  });
  // Awaited below; this keeps an early refusal from counting as unhandled.
  microphone.catch(() => {});

  await send({
    type: "client.hello",
    ua: typeof navigator === "undefined" ? "unknown" : navigator.userAgent,
    // The capture setting the app requests; the track's own settings are not
    // known until the microphone promise resolves, which the join does not
    // block on.
    aec: true,
    headphones: null,
  }).catch(giveUp);

  await microphone.catch(giveUp);

  let closed = false;
  const disconnect = async (): Promise<void> => {
    if (closed) return;
    closed = true;
    room.off(RoomEvent.TrackSubscribed, onTrackSubscribed);
    room.off(RoomEvent.DataReceived, onDataReceived);
    room.off(RoomEvent.Disconnected, onDisconnected);
    for (const track of attached.splice(0)) {
      track.detach(options.audioElement);
    }
    await room.disconnect();
  };

  return { session, send, disconnect };
}
