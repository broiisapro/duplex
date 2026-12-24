/** The one number the public page shows about speed, in a sentence. */

import type { TurnMetricsEvent } from "../gen/events";
import { measured } from "../hud";

/**
 * How soon the last answer started, or "" until an answer has a number. The
 * figure is the server's `v2v_server_ms`, so the network is not in it.
 */
export function latencyLine(metrics: readonly TurnMetricsEvent[]): string {
  for (let i = metrics.length - 1; i >= 0; i -= 1) {
    const ms = measured(metrics[i]?.v2v_server_ms);
    if (ms !== null) {
      return (
        `The last answer started ${(ms / 1000).toFixed(1)} seconds after you stopped speaking, ` +
        "timed on the answering computer. Network delay is not included."
      );
    }
  }
  return "";
}
