import { expect, test, type Page } from "@playwright/test";

declare global {
  interface Window {
    __duplexStates?: string[];
  }
}

/**
 * Drives the built app in mock mode (`?mock=1`): the deterministic scripted
 * stream covers the disclosure, a caller turn, agent chunks, a tool call, an
 * interruption and two turn.metrics events. No backend is involved.
 */

async function recordAgentStates(page: Page): Promise<void> {
  await page.evaluate(() => {
    const element = document.getElementById("agent-state");
    if (element === null) return;
    window.__duplexStates = [element.textContent ?? ""];
    new MutationObserver(() => {
      window.__duplexStates?.push(element.textContent ?? "");
    }).observe(element, { attributes: true, childList: true, subtree: true });
  });
}

test("the mock session walks through the scripted states and events", async ({ page }) => {
  await page.goto("/?mock=1");

  const banner = page.locator("#ai-banner");
  await expect(banner).toBeVisible();
  await expect(banner).toHaveText("You are talking to an AI");
  await expect(page.getByText("Harbourview Physio (fictional demo clinic)")).toBeVisible();

  await recordAgentStates(page);
  await page.getByRole("button", { name: "Connect" }).click();

  // The full disclosure is spoken as agent text.
  await expect(page.locator("#agent-transcript")).toContainText(
    "Harbourview Physio demo line",
    { timeout: 15_000 },
  );

  // One row per turn.metrics event.
  await expect(page.locator("#hud .hud-row")).toHaveCount(2, { timeout: 15_000 });
  await expect(page.locator("#hud .hud-row.interrupted")).toHaveCount(1);
  await expect(page.locator("#hud .hud-svg")).toContainText("Server-measured");
  await expect(page.locator("#hud .hud-svg")).toContainText("p50 1050 ms");

  // The interrupted turn is a partial waterfall: the eot stage it never
  // reached is a dashed gap, and its measured server pause is shown.
  await expect(page.locator("#hud .hud-gap.stage-eot_decision")).toHaveCount(1);
  await expect(
    page.locator("#hud .hud-gap.stage-eot_decision title"),
  ).toHaveText("eot: not reported");
  await expect(page.locator("#hud .hud-row.interrupted .hud-total")).toContainText(
    "pause 48 ms",
  );

  // Partials are replaced by finals per turn: exactly two caller lines.
  const callerLines = await page.locator("#caller-transcript li").allTextContents();
  expect(callerLines).toEqual([
    "Hi, I'd like to book an initial assessment next Tuesday afternoon.",
    "Wait — can you check Thursday afternoon instead?",
  ]);
  await expect(page.locator("#caller-transcript li.partial")).toHaveCount(0);

  // Agent chunks: the interrupted one is marked unplayed.
  await expect(page.locator("#agent-transcript .chunk.unplayed")).toHaveCount(1);
  await expect(page.locator("#agent-transcript .chunk").first()).toHaveText(
    "Hi, you've reached the Harbourview Physio demo line.",
  );

  // The state indicator walked through the scripted states.
  const states = await page.evaluate(() => window.__duplexStates ?? []);
  expect(states[0]).toBe("idle");
  for (const expected of ["listening", "thinking", "speaking", "interrupted"]) {
    expect(states).toContain(expected);
  }
  expect(states.indexOf("thinking")).toBeLessThan(states.indexOf("speaking"));
  expect(states.indexOf("speaking")).toBeLessThan(states.indexOf("interrupted"));

  // The status line carries the latest turn.metrics.
  await expect(page.locator("#session-status")).toContainText("Turn 1: 1120 ms");

  // The mock re-sends session.ready at the end (the session does that on
  // every client.hello); once live it must be a no-op: same transcripts,
  // same HUD, same status, and the caller's consent toggle is not reset.
  await expect
    .poll(
      async () =>
        page.evaluate(
          () =>
            window.__duplexMock?.delivered.filter((event) => event.type === "session.ready")
              .length ?? 0,
        ),
      { timeout: 15_000 },
    )
    .toBe(2);
  const callerAfterReplay = await page.locator("#caller-transcript li").allTextContents();
  expect(callerAfterReplay).toEqual(callerLines);
  await expect(page.locator("#hud .hud-row")).toHaveCount(2);
  await expect(page.locator("#session-status")).toContainText("Turn 1: 1120 ms");

  // The consent toggle sends consent.update, captured by the mock room.
  await page.locator("#consent").check();
  await expect
    .poll(async () => page.evaluate(() => window.__duplexMock?.sent.length ?? 0))
    .toBe(1);
  const sent = await page.evaluate(() => window.__duplexMock?.sent ?? []);
  expect(sent[0]).toMatchObject({
    type: "consent.update",
    v: 1,
    seq: 1,
    session_id: "mock-session-0001",
    recording: true,
  });
  await expect(page.locator("#consent")).toBeChecked();

  // Hang up and confirm the buttons and status go back to idle.
  await page.getByRole("button", { name: "Hang up" }).click();
  await expect(page.locator("#session-status")).toContainText("Call ended (caller_hangup)");
  await expect(page.getByRole("button", { name: "Connect" })).toBeVisible();

  // The AI banner stayed visible the whole time.
  await expect(banner).toBeVisible();
});

test("a consent box left ticked is sent to the next call too", async ({ page }) => {
  await page.goto("/?mock=1");
  const connect = page.locator("#connect");
  const sent = () => page.evaluate(() => window.__duplexMock?.sent ?? []);

  await connect.click();
  await page.locator("#consent").check();
  await connect.click();

  await connect.click();
  await expect.poll(sent).toMatchObject([{ type: "consent.update", recording: true }]);
});
