/**
 * The door to the public demo: it checks that a visitor is human, applies the
 * limits and hands out a LiveKit token for one short call. It also passes on
 * whether the computer that answers the calls is online.
 */

import { type Calls, roomName, TOKEN_TTL_S } from "./calls.ts";
import type { Env } from "./env.ts";
import { callerToken } from "./livekit.ts";

export { Calls } from "./calls.ts";

const LIVE_S = 90;
/** Turnstile's own limit for the length of a token. */
const MAX_TURNSTILE_TOKEN = 2048;

const calls = (env: Env): DurableObjectStub<Calls> =>
  env.CALLS.get(env.CALLS.idFromName("all"));

async function isHuman(env: Env, token: unknown, address: string): Promise<boolean> {
  if (typeof token !== "string" || token === "" || token.length > MAX_TURNSTILE_TOKEN) return false;
  try {
    const response = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ secret: env.TURNSTILE_SECRET, response: token, remoteip: address }),
      signal: AbortSignal.timeout(5_000),
    });
    return (await response.json<{ success?: boolean }>()).success === true;
  } catch (error) {
    // No check, no call.
    console.error("the human check could not be reached:", error);
    return false;
  }
}

/** Compare without telling from the time taken how much was right. */
async function sameSecret(given: string | null, secret: string | undefined): Promise<boolean> {
  if (!given || !secret) return false;
  const [a, b] = await Promise.all(
    [given, secret].map((text) => crypto.subtle.digest("SHA-256", new TextEncoder().encode(text))),
  );
  return crypto.subtle.timingSafeEqual(a!, b!);
}

async function startCall(request: Request, env: Env): Promise<Response> {
  const address = request.headers.get("cf-connecting-ip") ?? "unknown";
  // Test callers can't solve the human check, and a whole suite needs more than a
  // day's calls. Nothing skips the limits on calls at once and per month.
  const given = request.headers.get("x-duplex-test-bypass");
  const isTest = await sameSecret(given, env.TEST_BYPASS_SECRET);
  const isSuite = isTest && request.headers.get("x-duplex-test-run") === "suite";
  const body = await request.json<{ turnstile_token?: unknown } | null>().catch(() => null);
  if (!isTest && !(await isHuman(env, body?.turnstile_token, address))) {
    return Response.json({ error: "turnstile" }, { status: 403 });
  }
  const place = await calls(env).reserve(isSuite ? null : address);
  if ("refused" in place) return Response.json({ error: place.refused }, { status: 429 });
  const room = roomName(place.id);
  return Response.json({
    session_id: place.id,
    room,
    token: await callerToken(env, room, `caller-${place.id}`, place.now, TOKEN_TTL_S),
    livekit_url: env.LIVEKIT_URL,
    expires_at: new Date(place.now + TOKEN_TTL_S * 1000).toISOString(),
  });
}

async function answer(request: Request, env: Env): Promise<Response> {
  switch (`${request.method} ${new URL(request.url).pathname}`) {
    case "POST /session":
      return startCall(request, env);
    case "GET /status": {
      const last = await calls(env).lastHeartbeat();
      return Response.json({ live: last !== null && last < LIVE_S, last_heartbeat_s: last });
    }
    case "POST /heartbeat": {
      const given = request.headers.get("authorization")?.replace(/^Bearer /, "") ?? null;
      if (!(await sameSecret(given, env.HEARTBEAT_SECRET))) {
        return Response.json({ error: "unauthorized" }, { status: 401 });
      }
      const body = await request
        .json<{ ended?: unknown; live?: unknown } | null>()
        .catch(() => null);
      if (typeof body?.ended === "string") await calls(env).hungUp(body.ended);
      else if (body?.live === false) await calls(env).goodbye();
      else await calls(env).beat();
      return new Response(null, { status: 204 });
    }
    default:
      return Response.json({ error: "not_found" }, { status: 404 });
  }
}

export default {
  async fetch(request, env): Promise<Response> {
    const response =
      request.method === "OPTIONS" ? new Response(null, { status: 204 }) : await answer(request, env);
    response.headers.set("access-control-allow-origin", env.ALLOWED_ORIGIN);
    response.headers.set("access-control-allow-headers", "content-type");
    response.headers.set("cache-control", "no-store");
    return response;
  },
} satisfies ExportedHandler<Env>;
