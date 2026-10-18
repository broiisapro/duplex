/**
 * The web server port comes from the same scheme as everything else:
 * `DUPLEX_PORT_BASE` unset/empty -> 5173, base B -> B + 173.
 *
 * Kept in sync with `infra/ports.sh` and `src/duplex/config_ports.py`.
 */

export const DEFAULT_WEB_PORT = 5173;
export const WEB_PORT_OFFSET = 173;
export const DEFAULT_AGENT_PORT = 8080;
export const AGENT_PORT_OFFSET = 80;
// The highest derived port is base + 882 (LiveKit ICE/UDP), so the largest
// valid base is 64653.
export const MAX_PORT_BASE = 64653;

export function resolveDerivedPort(
  portBase: string | undefined,
  offset: number,
  defaultPort: number,
): number {
  const raw = portBase?.trim();
  if (raw === undefined || raw === "") {
    return defaultPort;
  }
  if (!/^\d+$/.test(raw)) {
    throw new Error(`DUPLEX_PORT_BASE must be a non-negative integer (got '${raw}')`);
  }
  const base = Number(raw);
  if (base > MAX_PORT_BASE) {
    throw new Error(
      `DUPLEX_PORT_BASE must be at most ${MAX_PORT_BASE} so every derived port stays below 65536 (got ${base})`,
    );
  }
  return base + offset;
}

export function resolveWebPort(portBase: string | undefined): number {
  return resolveDerivedPort(portBase, WEB_PORT_OFFSET, DEFAULT_WEB_PORT);
}

export function resolveAgentPort(portBase: string | undefined): number {
  return resolveDerivedPort(portBase, AGENT_PORT_OFFSET, DEFAULT_AGENT_PORT);
}
