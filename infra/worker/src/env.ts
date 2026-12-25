import type { Calls } from "./calls.ts";

export interface Env {
  CALLS: DurableObjectNamespace<Calls>;
  ALLOWED_ORIGIN: string;
  DAY_SHIFT_MS?: string;
  /** The wss:// address of the LiveKit project. */
  LIVEKIT_URL: string;
  LIVEKIT_API_KEY: string;
  LIVEKIT_API_SECRET: string;
  TURNSTILE_SECRET: string;
  HEARTBEAT_SECRET: string;
  /** Lets the project's own test callers in. Without it there is no bypass. */
  TEST_BYPASS_SECRET?: string | undefined;
}
