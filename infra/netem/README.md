# Test callers on a bad network

```sh
make eval-netem            # the smoke suite
make eval-netem SUITE=ci
```

Every call of the suite is made four times, each time on another network:

| Profile | On the way to LiveKit, and again on the way back |
|---|---|
| `none` | nothing; the calls to compare with |
| `loss_2` | 2 % of the packets are lost |
| `loss_5` | 5 % of the packets are lost |
| `delay_80` | every packet takes 80 ms ± 20 ms longer |

It needs Docker and nothing else: it starts LiveKit if it isn't running, the clinic, and the agent server with the fake engines, and stops what it started. The command fails when a network isn't what it claims to be, when a call breaks or when a call doesn't reach its goal.

## What is bad, and what isn't

Only the caller is in the container with the bad network. LiveKit, the agent server and the clinic run outside it, as always.

- **Both directions of the call are affected**: the sound, the events and the connection to LiveKit. `tc netem` only works on what leaves an interface, so what arrives is first sent through a second interface (`ifb`) inside the container.
- **A round trip is hit twice.** With `loss_2` a ping gets lost 3.96 % of the time, and with `delay_80` it takes 160 ms.
- **Asking for a call and reading the results are not affected.** Those requests go to the agent server and the clinic over a unix socket. They are the test's own bookkeeping.
- **Packets can overtake each other** with `delay_80`, because each one gets its own delay.
- **The agent's own connection to LiveKit is fine.** Nothing here tests an agent on a bad network.
- **Nothing else on the machine is touched.** The container has its own network interfaces, and only the caller uses them.

No port is opened for this. The container joins LiveKit's Docker network and rewrites 127.0.0.1, the address LiveKit gives to callers, to LiveKit's address there. LiveKit's TCP port for sound isn't passed on, because TCP sends lost packets again and would hide the loss.

## Proof

Before the calls, the container sends LiveKit 10,000 pings. No call is made unless

- the loss in each direction, counted by `tc`, is within 1 percentage point of the profile (0.1 when it should be zero),
- the lost pings agree with that,
- and the time of a ping is within 10 ms of 160 ms with `delay_80` and under 5 ms on the others, with a spread within 3 ms of 16.3 ms and of zero.

After the calls, the UDP packets the container sent and received show that the sound went this way.

## Results

In `evals/results/netem` (or `OUT`):

| File | What it holds |
|---|---|
| `summary.json` | all calls of all profiles; each row's `network` is its profile |
| `networks.json` | the nominal and measured loss and delay of each profile, and any problem |
| `report.md` | both as tables |
| `calls/` | one record per call |
| `<profile>/` | the profile's own run, as `duplex-eval run` wrote it, and `network.json` |
| `agent.log`, `clinic.log` | what the two servers printed |

```sh
uv run duplex-eval check evals/results/netem/summary.json --thresholds evals/thresholds/phase3-netem.toml
```

When a network wasn't as claimed or a run broke off, all calls of that profile count as failed.

The fake language model has no answers, so most calls end without a booking on every network, `none` included. Compare a profile with `none` before blaming the network. The fake speech recognition also knows the caller's words beforehand: a lost word doesn't show here.

On GitHub: `gh workflow run on-demand.yml -f branch=<branch> -f kind=netem -f what=smoke`.
