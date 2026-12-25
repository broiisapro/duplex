# The door to the public demo

A Cloudflare Worker that checks that a visitor is human, applies the limits and hands out a LiveKit token for one short call. It isn't deployed yet.

| Request | Answer |
|---|---|
| `POST /session` with `{"turnstile_token": "…"}` | 200 `{session_id, room, token, livekit_url, expires_at}` |
| no token, or a bad one | 403 `{"error": "turnstile"}` |
| over a limit | 429 `{"error": "ip_daily"}`, `"capacity"` or `"monthly"` |
| `GET /status` | 200 `{"live": bool, "last_heartbeat_s": int or null}`; live means under 90 seconds |
| `POST /heartbeat` with `Authorization: Bearer <HEARTBEAT_SECRET>` | 204, or 401 |
| the same with `{"ended": "<session_id>"}` | the same; that call is over and its place is free. Not a heartbeat |
| the same with `{"live": false}` | the same; the answering computer is offline from now on |

## Limits

They are at the top of `src/calls.ts`.

- **3 calls per address per day** (UTC). An IPv6 network (/64) counts as one address. Addresses are never stored, only a hash. Its key and the day's calls are deleted just after midnight (UTC). Cloudflare can put the storage back to any point of the last 30 days, so only then are they gone for good.
- **2 calls at once.** A place is free again as soon as the answering computer says that the call is over. If it can't, that takes up to 10 seconds after LiveKit closes the room, which it does about 20 seconds after the last person has left. Without a visit, it is free when the token expires.
- **5 minutes** to join with a token, **3 minutes** per call. A token's expiry doesn't end a running call, so the Worker deletes the room.
- **4,000 participant-minutes per month.** A call reserves 6 (two people, three minutes) and gives back what it didn't use. LiveKit's free plan stops at 5,000.

Cloudflare's own request log is off in `wrangler.jsonc`, because it would keep every visitor's address for up to 7 days. To see errors while they happen, run `pnpm exec wrangler tail`.

If LiveKit or the human check can't be reached, there are no new calls rather than too many.

## Test callers

Tests against the deployed Worker can't solve the human check. They send `TEST_BYPASS_SECRET` in a header:

| Header | Skips |
|---|---|
| `x-duplex-test-bypass: <secret>` | the human check |
| the same, with `x-duplex-test-run: suite` | the human check and the daily limit; the call doesn't count towards the address's day |

Nothing skips the limits on calls at once and per month. The secret is for tests only: it never goes into the web page or its build, because everyone can read those. While it isn't set, there is no bypass. To take it away, run `pnpm exec wrangler secret delete TEST_BYPASS_SECRET`.

## Try it

```sh
pnpm install --frozen-lockfile
pnpm test
pnpm typecheck
```

The tests need no account and no network.

## Settings

`ALLOWED_ORIGIN` in `wrangler.jsonc` is the address of the page that may use the Worker. The rest are secrets, typed in with `pnpm exec wrangler secret put <name>`: `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `TURNSTILE_SECRET` and `HEARTBEAT_SECRET`.
