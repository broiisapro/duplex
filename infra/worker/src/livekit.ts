/** LiveKit access tokens and the two server calls the Worker needs. */

import type { Env } from "./env.ts";

type LiveKitEnv = Pick<Env, "LIVEKIT_URL" | "LIVEKIT_API_KEY" | "LIVEKIT_API_SECRET">;

function base64url(bytes: Uint8Array): string {
  return btoa(String.fromCharCode(...bytes))
    .replaceAll("+", "-")
    .replaceAll("/", "_")
    .replaceAll("=", "");
}

async function sign(env: LiveKitEnv, claims: object, nowMs: number, ttlS: number): Promise<string> {
  const text = new TextEncoder();
  const now = Math.floor(nowMs / 1000);
  const payload = { iss: env.LIVEKIT_API_KEY, nbf: now, exp: now + ttlS, ...claims };
  const body = [{ alg: "HS256", typ: "JWT" }, payload]
    .map((part) => base64url(text.encode(JSON.stringify(part))))
    .join(".");
  const key = await crypto.subtle.importKey(
    "raw",
    text.encode(env.LIVEKIT_API_SECRET),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signature = await crypto.subtle.sign("HMAC", key, text.encode(body));
  return `${body}.${base64url(new Uint8Array(signature))}`;
}

/** A token that lets one caller speak, listen and send data in one room. */
export function callerToken(
  env: LiveKitEnv,
  room: string,
  identity: string,
  nowMs: number,
  ttlS: number,
): Promise<string> {
  const claims = {
    sub: identity,
    name: identity,
    video: {
      room,
      roomJoin: true,
      canPublish: true,
      canPublishSources: ["microphone"],
      canSubscribe: true,
      canPublishData: true,
    },
    // The caller and the agent, nobody else.
    roomConfig: { maxParticipants: 2 },
  };
  return sign(env, claims, nowMs, ttlS);
}

async function roomService(
  env: LiveKitEnv,
  method: "ListRooms" | "DeleteRoom",
  grant: object,
  body: object,
): Promise<Response> {
  const token = await sign(env, { video: grant }, Date.now(), 60);
  const base = env.LIVEKIT_URL.replace(/^ws/, "http").replace(/\/$/, "");
  return fetch(`${base}/twirp/livekit.RoomService/${method}`, {
    method: "POST",
    headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(5_000),
  });
}

/** Which of `names` exist right now, with the time each was made (ms). */
export async function openRooms(env: LiveKitEnv, names: string[]): Promise<Map<string, number>> {
  const response = await roomService(env, "ListRooms", { roomList: true }, { names });
  if (!response.ok) throw new Error(`ListRooms answered ${response.status}`);
  const { rooms = [] } = await response.json<{
    rooms?: { name: string; creation_time: string }[];
  }>();
  return new Map(rooms.map((room) => [room.name, Number(room.creation_time) * 1000]));
}

/** End the call in `room` for everyone in it. A room that is already gone is fine. */
export async function deleteRoom(env: LiveKitEnv, room: string): Promise<void> {
  const response = await roomService(env, "DeleteRoom", { roomCreate: true }, { room });
  if (!response.ok && response.status !== 404) {
    throw new Error(`DeleteRoom answered ${response.status}`);
  }
}
