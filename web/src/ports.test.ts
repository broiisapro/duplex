import { describe, expect, it } from "vitest";

import {
  DEFAULT_AGENT_PORT,
  DEFAULT_WEB_PORT,
  MAX_PORT_BASE,
  resolveAgentPort,
  resolveWebPort,
} from "./ports";

describe("resolveWebPort", () => {
  it("uses the documented default when the base is unset or empty", () => {
    expect(resolveWebPort(undefined)).toBe(DEFAULT_WEB_PORT);
    expect(resolveWebPort("")).toBe(DEFAULT_WEB_PORT);
    expect(resolveWebPort("  ")).toBe(DEFAULT_WEB_PORT);
  });

  it("derives the web port as base + 173", () => {
    expect(resolveWebPort("0")).toBe(173);
    expect(resolveWebPort("10000")).toBe(10173);
    expect(resolveWebPort("11000")).toBe(11173);
    expect(resolveWebPort(" 10000 ")).toBe(10173);
  });

  it("rejects malformed or out-of-range bases", () => {
    for (const bad of ["abc", "-1", "12.5", "100000"]) {
      expect(() => resolveWebPort(bad)).toThrow(/DUPLEX_PORT_BASE/);
    }
  });

  it("accepts the maximum base (highest derived port is base + 882 = 65535)", () => {
    expect(MAX_PORT_BASE).toBe(64653);
    expect(resolveWebPort(String(MAX_PORT_BASE))).toBe(MAX_PORT_BASE + 173);
  });

  it("rejects one above the maximum base", () => {
    expect(() => resolveWebPort(String(MAX_PORT_BASE + 1))).toThrow(
      new RegExp(String(MAX_PORT_BASE)),
    );
  });
});

describe("resolveAgentPort", () => {
  it("uses 8080 when the base is unset and base + 80 otherwise", () => {
    expect(resolveAgentPort(undefined)).toBe(DEFAULT_AGENT_PORT);
    expect(resolveAgentPort("")).toBe(DEFAULT_AGENT_PORT);
    expect(resolveAgentPort("18000")).toBe(18080);
    expect(resolveAgentPort("10000")).toBe(10080);
  });

  it("validates the base like the web port does", () => {
    expect(() => resolveAgentPort("abc")).toThrow(/DUPLEX_PORT_BASE/);
    expect(() => resolveAgentPort(String(MAX_PORT_BASE + 1))).toThrow(/at most/);
  });
});
