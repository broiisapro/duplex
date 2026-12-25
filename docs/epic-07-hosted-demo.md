# Epic 07 — Hosted demo

Status: built and merged, **not deployed**. No public call has been made yet, and
nothing here has run against a real Cloudflare or LiveKit Cloud account.

## Goal

Let a visitor to a web page talk to the agent for a few minutes, without paying
for a server with a GPU and without opening a port on anybody's computer. The
models stay on one Mac; the public side only checks visitors, applies limits and
connects the two.

## How it works

```
 public page ──── status, human check, token ────► Cloudflare Worker (infra/worker)
      │                                                  ▲
      │ audio and events                                 │ heartbeat every 30 s
      ▼                                                  │
   LiveKit ◄──────────── joins new rooms ────────── duplex host --public
```

1. **The page** (`web/src/demo/`, [#312](https://github.com/broiisapro/duplex/pull/312))
   asks the Worker whether the answering computer is online. If it is, it loads
   Cloudflare's human check (Turnstile) and offers **Start a call**. If it isn't,
   it offers the trace explorer, which so far holds a sample session made
   from test data. It shows both transcripts
   and, once an answer has been timed, how soon the last one started
   ([#341](https://github.com/broiisapro/duplex/pull/341)).
2. **The Worker** ([#300](https://github.com/broiisapro/duplex/pull/300)) checks
   the visitor, takes one of the places for a call and hands out a token for one
   room, `pub-<id>`. All counting happens in one Durable Object, so two requests
   can't take the same place. While a call may be running, it asks LiveKit every
   ten seconds which rooms exist, deletes a room after three minutes and frees
   the place when the room is gone.
3. **The host** (`duplex host --public`,
   [#310](https://github.com/broiisapro/duplex/pull/310)) makes outgoing
   connections only. Every second it asks LiveKit for new `pub-*` rooms and joins
   them; from there a call runs like a local one. It takes two calls at once, ends
   each after three minutes, and uses the local models only: it refuses to start
   with a remote model configured.

### Limits

| Limit | Value | Where |
|---|---|---|
| Calls per address per day (UTC); an IPv6 /64 counts as one | 3 | Worker |
| Calls at once | 2 | Worker and host |
| Length of a call | 3 minutes | Worker and host |
| Time to join with a token | 5 minutes | Worker |
| Participant-minutes per month; a call reserves 6 and returns what it didn't use | 4,000 | Worker |

If the human check or LiveKit can't be reached, there are no new calls rather
than too many. The host sends no heartbeat while it can't reach LiveKit, and the
Worker calls the demo offline once the last one is 90 seconds old.

## Interfaces

The Worker's requests and answers are in
[its README](../infra/worker/README.md): `POST /session`, `GET /status` and
`POST /heartbeat`.

The host takes `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`,
`DUPLEX_WORKER_URL` and `HEARTBEAT_SECRET` from the environment. None has a
default, so a local development server is never announced to the public page by
mistake. The page's build (`public` mode) needs `VITE_DEMO_WORKER_URL` and
`VITE_TURNSTILE_SITE_KEY`; both are public values.

## Privacy

- No sound is saved: the page never asks to record, and the host keeps no
  recordings.
- The host writes the usual trace of each call to `runs/` on the answering
  computer, **with the words of both sides**
  ([#385](https://github.com/broiisapro/duplex/pull/385)). Phone numbers and email
  addresses are masked there; names said in passing are not. Whether public calls
  should keep the words at all is still to be decided, before any deployment.
- The Worker stores no address, only a hash of it whose key is deleted when the
  next day's first visitor comes.

## How it is tested

- The Worker has its own tests, which run on every pull request.
- A browser test drives the public page against a stand-in Worker: offline, live,
  and every refusal ([#351](https://github.com/broiisapro/duplex/pull/351) added
  it to CI).
- The host and the Worker were run together against a local LiveKit.
- **Test callers** ([#334](https://github.com/broiisapro/duplex/pull/334)) get
  their room from the Worker as a visitor does, with a secret in place of the
  human check: `duplex-eval run --suite smoke --target cloud` for a suite, and
  `duplex-eval ratelimit-probe` for the daily limit. Both were tested against a
  stand-in Worker with the real one's limits.
- **The pass limits** for calls through the demo are in
  [`phase2.toml`](../evals/thresholds/phase2.toml)
  ([#313](https://github.com/broiisapro/duplex/pull/313)): all four smoke
  scenarios, and 95 % of answers starting within 2.5 s.

## Changes from the plan

- The offline page was to show a 90-second video. There is no video yet, and no
  real call in the trace explorer, so it offers the sample session only.
- A call was to count two participant-minutes a minute. The Worker reserves the
  six of a full call up front and gives back the rest, so calls that are running
  can't push the month over its limit.
- Test callers got their own way past the human check
  ([#304](https://github.com/broiisapro/duplex/pull/304)), and a whole suite past
  the daily limit too. Nothing skips the limits on calls at once and per month.
- LiveKit's Python client waited for ever on a server that never answered, so the
  page would have said **Live now** for good. The host now gives every request
  five seconds ([#310](https://github.com/broiisapro/duplex/pull/310)).

## Not checked live

- Nothing is deployed: no accounts, no published page, no Worker.
- The human check, LiveKit Cloud and Cloudflare's counters have only been stood
  in for. Whether the free plans' limits are still what is assumed here has not
  been checked against an account.
- No latency has been measured over the internet, and no suite has run with
  `--target cloud`. The limits in `phase2.toml` have no measured result.
- How the agent behaves with a visitor's own microphone, speakers and network is
  unknown.
