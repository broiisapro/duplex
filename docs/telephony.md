# Call the agent from a phone

A phone on the same Wi-Fi calls the agent with the free app Linphone. There is no phone number, no provider and no cost.

Use a network you trust. While this runs, anyone on the same Wi-Fi can call the agent.

## 1. Start the agent on the Mac

Finish the README's setup first. Then, in the project's folder:

```sh
export SIP_ADDRESS=$(ipconfig getifaddr en0)   # the Mac's address on the Wi-Fi
echo "$SIP_ADDRESS"                            # for example 192.168.1.23
make infra-up
uv run duplex dev --phone
```

Write the address down. If macOS asks whether to accept incoming connections, allow it. Wait for the line `phone: connected to LiveKit` and the list of addresses that ends with `Ctrl-C stops all three processes`.

## 2. Log in with the app

1. Install **Linphone** from the App Store or Google Play and open it.
2. Allow the microphone, and the local network if the phone asks.
3. On the login screen choose **Use a third party SIP account**, then **I understand**.
4. Fill in:

   | Field | Value |
   |---|---|
   | Username | `phone` |
   | Password | anything, for example `x` (it isn't checked) |
   | Domain | the Mac's address and `:5070`, for example `192.168.1.23:5070` |
   | Transport | **UDP** (the app starts with TLS) |

5. Tap **Login**.

The login gives no rights and nothing is stored. The app just doesn't show its call screen without one.

## 3. Call

Start a new call, type `sip:clinic@` and the Mac's address, for example `sip:clinic@192.168.1.23` (here without `:5070`), and tap the result. The agent answers and says that it's an AI. The terminal shows `phone: call … started`.

## 4. Stop

Press Ctrl-C in the terminal, then:

```sh
make infra-down
unset SIP_ADDRESS
```

## If something doesn't work

| What you see | What to do |
|---|---|
| The login fails | Check that Transport is UDP and the domain ends with `:5070`. The phone must be on the same Wi-Fi, not on mobile data or a guest network, and without a VPN. On an iPhone, also check Settings → Privacy & Security → Local Network. |
| The login works, the call doesn't connect | Leave out `:5070` in the call's address. Run `make infra-up` again in the terminal where `SIP_ADDRESS` is set. |
| It connects, but you hear nothing | The Mac's address may have changed since `make infra-up`: compare `ipconfig getifaddr en0` with `echo "$SIP_ADDRESS"`. If they differ, do step 4 and start again. Turn off media encryption in Linphone's settings. |
| You hear the agent, but it doesn't react | Check that Linphone may use the microphone and that the call isn't muted. |
| `LiveKit has no phone service` | `make infra-up` ran without `SIP_ADDRESS`. Set it and run `make infra-up` again. |
| `can't use … for phones` | `SIP_ADDRESS` isn't this Mac's address, or another program uses port 5070. |

## How it works

```
phone ── login, UDP 5070 ──► duplex serve --phone
phone ── call, UDP 5060 ───► LiveKit's phone service ──► LiveKit room ◄── agent
      ◄─ sound, UDP 10000-10019 ─►
```

`infra/compose.sip.yml` adds LiveKit's phone service and Redis to the local containers. Every call gets a room of its own, named `sip-_clinic_<random>`, and `duplex serve --phone` joins it like a browser call. Sound over the phone is G.711 at 8 kHz, so speech recognition gets less to work with than in the browser.

The caller's number or username is not in the room's name, the agent's logs or the traces. The phone service writes it into its own log, so Docker is told not to keep that log.

Without `SIP_ADDRESS`, the ports are open on `127.0.0.1` only and no phone can reach them.

## What has been checked

A test makes a real call with SIP and G.711 sound against the fake engines, on Linux. The steps with Linphone on a real phone, Docker Desktop on the Mac and the real models have not been tried yet. The names of the buttons come from Linphone's source code.
