import { reset, runDurableObjectAlarm, runInDurableObject } from "cloudflare:test";
import { env as testEnv, exports } from "cloudflare:workers";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { addressKey, type Calls, MINUTES_PER_MONTH } from "../src/calls.ts";
import type { Env } from "../src/env.ts";
import handler from "../src/index.ts";

const env = testEnv as unknown as Env;
const worker = (exports as unknown as { default: Fetcher }).default;
const START = Date.UTC(2027, 0, 15, 12, 0, 0);

/** The rooms that exist in the stand-in LiveKit, with the time each was made. */
const rooms = new Map<string, number>();
let liveKitUp = true;
let turnstileUp = true;

async function outside(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = new URL(String(input));
  const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
  if (url.host === "challenges.cloudflare.com") {
    if (!turnstileUp) throw new Error("unreachable");
    expect(body.secret).toBe(env.TURNSTILE_SECRET);
    return Response.json({ success: body.response === "human" });
  }
  expect(url.origin).toBe("https://livekit.test");
  if (!liveKitUp) return new Response("down", { status: 503 });
  if (url.pathname.endsWith("/ListRooms")) {
    const names = body.names as string[];
    const found = [...rooms].filter(([name]) => names.includes(name));
    return Response.json({
      rooms: found.map(([name, at]) => ({ name, creation_time: String(at / 1000) })),
    });
  }
  expect(url.pathname).toBe("/twirp/livekit.RoomService/DeleteRoom");
  return rooms.delete(String(body.room))
    ? Response.json({})
    : Response.json({ code: "not_found" }, { status: 404 });
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: START });
  vi.stubGlobal("fetch", outside);
  rooms.clear();
  liveKitUp = true;
  turnstileUp = true;
});

afterEach(async () => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
  await reset();
});

const counter = (): DurableObjectStub<Calls> => env.CALLS.get(env.CALLS.idFromName("all"));

let lastAddress = 0;
const newAddress = (): string => `198.51.100.${++lastAddress % 250}`;

function ask(
  address = newAddress(),
  body: unknown = { turnstile_token: "human" },
  headers: Record<string, string> = {},
) {
  return worker.fetch("https://calls.test/session", {
    method: "POST",
    headers: { "cf-connecting-ip": address, "content-type": "application/json", ...headers },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
}

type Session = { session_id: string; room: string; token: string; expires_at: string };

async function start(address?: string): Promise<Session> {
  const response = await ask(address);
  expect(response.status).toBe(200);
  return response.json<Session>();
}

async function refusal(response: Response): Promise<[number, string]> {
  return [response.status, (await response.json<{ error: string }>()).error];
}

/** Let `seconds` pass, then let the alarm look at the calls. */
async function after(seconds: number): Promise<boolean> {
  vi.setSystemTime(Date.now() + seconds * 1000);
  return runDurableObjectAlarm(counter());
}

const minutesUsed = (month = "2027-01"): Promise<number> =>
  runInDurableObject(
    counter(),
    (_calls, state) =>
      state.storage.sql
        .exec<{ minutes: number }>("SELECT minutes FROM months WHERE month = ?", month)
        .toArray()[0]?.minutes ?? 0,
  );

const setMinutes = (month: string, minutes: number): Promise<void> =>
  runInDurableObject(counter(), (_calls, state) => {
    state.storage.sql.exec("INSERT OR REPLACE INTO months VALUES (?, ?)", month, minutes);
  });

const decode = (part: string | undefined): Record<string, unknown> =>
  JSON.parse(atob(part!.replaceAll("-", "+").replaceAll("_", "/"))) as Record<string, unknown>;

// -- POST /session --------------------------------------------------------------

test("a visitor gets a room and a token for five minutes", async () => {
  const response = await ask();
  expect(response.status).toBe(200);
  const body = await response.json<Session & { livekit_url: string }>();
  expect(Object.keys(body).sort()).toEqual([
    "expires_at",
    "livekit_url",
    "room",
    "session_id",
    "token",
  ]);
  expect(body.room).toBe(`pub-${body.session_id}`);
  expect(body.livekit_url).toBe("wss://livekit.test");
  expect(body.expires_at).toBe("2027-01-15T12:05:00.000Z");

  const [head, claims, signature] = body.token.split(".");
  expect(decode(claims)).toMatchObject({
    iss: "test-key",
    sub: `caller-${body.session_id}`,
    nbf: START / 1000,
    exp: START / 1000 + 300,
    video: { room: body.room, roomJoin: true, canPublishSources: ["microphone"] },
  });
  const text = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    text.encode(env.LIVEKIT_API_SECRET),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["verify"],
  );
  const bytes = Uint8Array.from(
    atob(signature!.replaceAll("-", "+").replaceAll("_", "/")),
    (char) => char.charCodeAt(0),
  );
  expect(await crypto.subtle.verify("HMAC", key, bytes, text.encode(`${head}.${claims}`))).toBe(
    true,
  );
});

test.each([
  ["a wrong token", { turnstile_token: "robot" }],
  ["no token", {}],
  ["a token that isn't text", { turnstile_token: { a: 1 } }],
  ["an endless token", { turnstile_token: "x".repeat(3000) }],
  ["null", null],
  ["something that isn't JSON", "{"],
])("%s is refused, and doesn't use up a call", async (_name, body) => {
  for (let i = 0; i < 4; i++) {
    expect(await refusal(await ask("192.0.2.1", body))).toEqual([403, "turnstile"]);
  }
  await start("192.0.2.1");
});

test("nobody gets in while the human check can't be reached", async () => {
  turnstileUp = false;
  expect(await refusal(await ask())).toEqual([403, "turnstile"]);
});

test("an address gets three calls a day, and new ones the next day", async () => {
  for (let i = 0; i < 3; i++) {
    const { room } = await start("192.0.2.1");
    rooms.set(room, Date.now());
    await after(10);
    rooms.clear();
    await after(10);
  }
  expect(await refusal(await ask("192.0.2.1"))).toEqual([429, "ip_daily"]);
  await start("192.0.2.2");
  vi.setSystemTime(Date.UTC(2027, 0, 16, 0, 0, 1));
  await start("192.0.2.1");
});

test("addresses of one IPv6 network count as one", () => {
  expect(addressKey("2001:db8:0:1::5")).toBe(addressKey("2001:0db8:0000:0001:ffff:1:2:3"));
  expect(addressKey("2001:db8::1")).toBe("2001:db8:0:0");
  expect(addressKey("2001:db8:0:2::5")).not.toBe(addressKey("2001:db8:0:1::5"));
  expect(addressKey("192.0.2.1")).toBe("192.0.2.1");
});

test("the address itself is not stored", async () => {
  await start("192.0.2.77");
  const stored = await runInDurableObject(counter(), (_calls, state) =>
    JSON.stringify(state.storage.sql.exec("SELECT * FROM calls").toArray()),
  );
  expect(stored).toContain("2027-01-15");
  expect(stored).not.toContain("192.0.2.77");
});

test("a third call at once is refused", async () => {
  await start();
  await start();
  expect(await refusal(await ask())).toEqual([429, "capacity"]);
});

test("of two requests at the same moment only one gets the last place", async () => {
  await start();
  const answers = await Promise.all([ask(), ask()]);
  expect(answers.map((answer) => answer.status).sort()).toEqual([200, 429]);
});

test("two requests at the same moment can't both be an address's third call", async () => {
  await start("192.0.2.1");
  await after(300); // never joined: the place is free again, the call still counts
  await start("192.0.2.1");
  await after(300);
  const answers = await Promise.all([ask("192.0.2.1"), ask("192.0.2.1")]);
  expect(answers.map((answer) => answer.status).sort()).toEqual([200, 429]);
});

test("no new call once the month is used up, until the next month", async () => {
  await setMinutes("2027-01", MINUTES_PER_MONTH - 6);
  await start(); // exactly fits
  expect(await minutesUsed()).toBe(MINUTES_PER_MONTH);
  expect(await refusal(await ask())).toEqual([429, "monthly"]);
  vi.setSystemTime(Date.UTC(2027, 1, 1, 0, 0, 1));
  await start();
  expect(await minutesUsed("2027-02")).toBe(6);
});

// -- test callers ---------------------------------------------------------------

const BYPASS = { "x-duplex-test-bypass": "test-bypass" };
const SUITE = { ...BYPASS, "x-duplex-test-run": "suite" };

test("a test caller needs no human check, but keeps the daily limit", async () => {
  for (let i = 0; i < 3; i++) {
    expect((await ask("192.0.2.1", {}, BYPASS)).status).toBe(200);
    await after(300);
  }
  expect(await refusal(await ask("192.0.2.1", {}, BYPASS))).toEqual([429, "ip_daily"]);
});

test("a test suite also passes the daily limit, and doesn't use it up", async () => {
  for (let i = 0; i < 4; i++) {
    expect((await ask("192.0.2.1", {}, SUITE)).status).toBe(200);
    await after(300);
  }
  expect((await ask("192.0.2.1", {}, BYPASS)).status).toBe(200);
});

test("nothing passes the limits on calls at once and per month", async () => {
  await start();
  await start();
  expect(await refusal(await ask(undefined, {}, SUITE))).toEqual([429, "capacity"]);
  await after(300);
  await setMinutes("2027-01", MINUTES_PER_MONTH - 5);
  expect(await refusal(await ask(undefined, {}, SUITE))).toEqual([429, "monthly"]);
});

test.each([
  ["a wrong secret", { ...SUITE, "x-duplex-test-bypass": "wrong" }],
  ["an empty secret", { ...SUITE, "x-duplex-test-bypass": "" }],
  ["only the second header", { "x-duplex-test-run": "suite" }],
])("%s changes nothing", async (_name, headers) => {
  expect(await refusal(await ask("192.0.2.1", {}, headers))).toEqual([403, "turnstile"]);
  for (let i = 0; i < 3; i++) {
    await start("192.0.2.1");
    await after(300);
  }
  const human = { turnstile_token: "human" };
  expect(await refusal(await ask("192.0.2.1", human, headers))).toEqual([429, "ip_daily"]);
});

test("there is no bypass while its secret isn't set", async () => {
  const answer = (given: string): Promise<Response> =>
    Promise.resolve(
      handler.fetch(
        new Request("https://calls.test/session", {
          method: "POST",
          headers: { "x-duplex-test-bypass": given },
          body: "{}",
        }) as Parameters<typeof handler.fetch>[0],
        { ...env, TEST_BYPASS_SECRET: undefined },
      ),
    );
  for (const given of ["", "undefined", "test-bypass"]) {
    expect((await answer(given)).status).toBe(403);
  }
});

// -- the life of a call ---------------------------------------------------------

test("a call is cut after three minutes, and its place is free", async () => {
  const { room } = await start();
  await start();
  vi.setSystemTime(START + 60_000);
  rooms.set(room, Date.now()); // joined a minute after asking
  await after(5);
  await after(170);
  expect(rooms.has(room)).toBe(true); // 2:55 into the call
  const next = await runInDurableObject(counter(), (_calls, state) => state.storage.getAlarm());
  expect(next).toBe(START + 60_000 + 180_000); // not up to ten seconds later
  await after(5);
  expect(rooms.has(room)).toBe(false);
  await start();
});

test("a short call gives back its place and the minutes it didn't use", async () => {
  const { room } = await start();
  expect(await minutesUsed()).toBe(6);
  rooms.set(room, Date.now());
  await after(10);
  rooms.clear();
  await after(40);
  expect(await minutesUsed()).toBe(2); // two people, one started minute
});

test("a visitor who never joins blocks the place only as long as the token is good", async () => {
  await start();
  await start();
  await after(290);
  expect(await refusal(await ask())).toEqual([429, "capacity"]);
  await after(10);
  await start();
  expect(await minutesUsed()).toBe(6);
});

test("nobody comes back with the old token after the call", async () => {
  const { room } = await start();
  rooms.set(room, Date.now());
  await after(10);
  rooms.clear();
  await after(10);
  rooms.set(room, Date.now());
  await after(10);
  expect(rooms.has(room)).toBe(false);
  expect(await minutesUsed()).toBe(4); // the second visit counts too
});

test("places stay taken while LiveKit doesn't answer", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  const { room } = await start();
  await start();
  rooms.set(room, Date.now());
  liveKitUp = false;
  await after(400);
  expect(await refusal(await ask())).toEqual([429, "capacity"]);
  liveKitUp = true;
  expect(await after(10)).toBe(true); // it kept trying
  expect(rooms.has(room)).toBe(false);
  await start();
});

const kept = (): Promise<{ calls: number; salts: number; alarm: number | null }> =>
  runInDurableObject(counter(), async (_calls, state) => ({
    calls: state.storage.sql.exec("SELECT id FROM calls").toArray().length,
    salts: state.storage.sql.exec("SELECT day FROM salts").toArray().length,
    alarm: await state.storage.getAlarm(),
  }));

const MIDNIGHT = Date.UTC(2027, 0, 16, 0, 0, 1);

test("after midnight nothing of the day is left, even if nobody comes", async () => {
  await start();
  await after(301);
  await after(10);
  expect(await kept()).toEqual({ calls: 1, salts: 1, alarm: MIDNIGHT });
  vi.setSystemTime(MIDNIGHT);
  expect(await runDurableObjectAlarm(counter())).toBe(true);
  expect(await kept()).toEqual({ calls: 0, salts: 0, alarm: null });
});

test("a call that runs over midnight is deleted once it is over", async () => {
  vi.setSystemTime(MIDNIGHT - 60_000);
  const { room } = await start();
  rooms.set(room, Date.now());
  await after(90);
  expect(await kept()).toMatchObject({ calls: 1, salts: 0 });
  rooms.clear();
  await after(10);
  await after(300);
  expect(await kept()).toEqual({ calls: 0, salts: 0, alarm: null });
});

test("a new call doesn't wait for the alarm at midnight", async () => {
  await start();
  await after(301);
  await after(10);
  await start();
  expect((await kept()).alarm).toBe(Date.now() + 10_000);
});

// -- GET /status and POST /heartbeat --------------------------------------------

const status = async (): Promise<unknown> =>
  (await worker.fetch("https://calls.test/status")).json();

const beat = (secret?: string, body?: object): Promise<Response> =>
  worker.fetch("https://calls.test/heartbeat", {
    method: "POST",
    headers: secret === undefined ? {} : { authorization: `Bearer ${secret}` },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });

test("a call too short for the alarm frees its place as soon as it is over", async () => {
  const { session_id } = await start();
  await start();
  await after(4); // the caller came and left, and no look at the rooms saw it
  expect(await refusal(await ask())).toEqual([429, "capacity"]);
  expect((await beat(env.HEARTBEAT_SECRET, { ended: session_id })).status).toBe(204);
  await start();
  expect(await refusal(await ask())).toEqual([429, "capacity"]);
  // One started minute for each of the two people, and two full calls.
  expect(await minutesUsed()).toBe(2 + 2 * 6);
});

test("the end of a call counts once, and only with the secret", async () => {
  const { session_id } = await start();
  expect((await beat("wrong", { ended: session_id })).status).toBe(401);
  expect(await minutesUsed()).toBe(6);
  for (let i = 0; i < 2; i++) await beat(env.HEARTBEAT_SECRET, { ended: session_id });
  await beat(env.HEARTBEAT_SECRET, { ended: "no such call" });
  expect(await minutesUsed()).toBe(2);
  expect(await status()).toEqual({ live: false, last_heartbeat_s: null }); // not a heartbeat
});

test("the page is offline as soon as the computer says goodbye", async () => {
  await beat(env.HEARTBEAT_SECRET);
  expect(await status()).toEqual({ live: true, last_heartbeat_s: 0 });
  await beat(env.HEARTBEAT_SECRET, { live: false });
  expect(await status()).toEqual({ live: false, last_heartbeat_s: null });
});

test("live means a heartbeat less than 90 seconds ago", async () => {
  expect(await status()).toEqual({ live: false, last_heartbeat_s: null });
  expect((await beat("test-heartbeat")).status).toBe(204);
  expect(await status()).toEqual({ live: true, last_heartbeat_s: 0 });
  vi.setSystemTime(START + 89_000);
  expect(await status()).toEqual({ live: true, last_heartbeat_s: 89 });
  vi.setSystemTime(START + 90_000);
  expect(await status()).toEqual({ live: false, last_heartbeat_s: 90 });
});

test("a heartbeat without the right secret is refused", async () => {
  expect((await beat()).status).toBe(401);
  expect((await beat("wrong")).status).toBe(401);
  expect(await status()).toEqual({ live: false, last_heartbeat_s: null });
});

// -- the browser ----------------------------------------------------------------

test("only the demo page may read the answers", async () => {
  const preflight = await worker.fetch("https://calls.test/session", { method: "OPTIONS" });
  expect(preflight.status).toBe(204);
  expect(preflight.headers.get("access-control-allow-headers")).toBe("content-type");
  for (const response of [preflight, await ask(), await ask("192.0.2.1", {})]) {
    expect(response.headers.get("access-control-allow-origin")).toBe(env.ALLOWED_ORIGIN);
  }
});

test("anything else is not found", async () => {
  expect((await worker.fetch("https://calls.test/session")).status).toBe(404);
});
