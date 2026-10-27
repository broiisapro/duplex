import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

/**
 * The standalone trace explorer, served by the Vite preview server. The
 * trace JSON itself is the repo-root fixture, served to the page by the
 * test (the file is never copied into web/), exactly as `trace.html?src=`
 * would load it from any URL.
 *
 * The readable-error cases are steps of the same test so `pnpm e2e` stays the
 * two fake-agent specs the PRD names ("2 passed").
 */

const FIXTURE_PATH = fileURLToPath(
  new URL("../../fixtures/traces/sample.trace.json", import.meta.url),
);

test("the trace explorer renders the sample trace and reports unreadable URLs", async ({
  page,
}) => {
  await test.step("renders the sample trace", async () => {
    await page.route(
      (url) => url.pathname === "/sample.trace.json",
      async (route) => {
        await route.fulfill({
          body: readFileSync(FIXTURE_PATH, "utf8"),
          contentType: "application/json",
        });
      },
    );

    await page.goto("/trace.html?src=/sample.trace.json");

    await expect(page.locator(".timeline-row")).toHaveCount(6);
    await expect(page.locator(".timeline-row.interrupted")).toHaveCount(1);
    await expect(page.locator("#trace-status")).toContainText(
      "Session sample-booking-0001: 6 turns",
    );

    // Hover values: every mark carries its ms value as an SVG title.
    await expect(
      page.locator(".timeline-row[data-turn-id='0'] .timeline-mark.mark-eot title"),
    ).toHaveText("eot: 260 ms");
    await expect(
      page.locator(".timeline-row[data-turn-id='1'] .timeline-tool title").first(),
    ).toHaveText("find_slots: 12230 ms +38 ms");

    // The interrupted turn keeps its played text.
    await expect(
      page.locator(".timeline-row.interrupted .timeline-played"),
    ).toContainText("played:");

    // The barge-in's server pause (VAD start -> playback cleared) is shown.
    await expect(page.locator(".timeline-row.interrupted .timeline-pause")).toContainText(
      "server pause: 48 ms",
    );
    // Every sample turn measured all six stages, so there are no gaps.
    await expect(page.locator(".timeline-gap")).toHaveCount(0);

    // The time axis is scrubbable and zoomable.
    await expect(page.getByRole("button", { name: "Zoom in" })).toBeVisible();
    await expect(page.getByLabel("Scrub through the session")).toBeVisible();
  });

  await test.step("a trace URL without ?src shows a readable error", async () => {
    await page.goto("/trace.html");
    await expect(page.locator("#trace-status")).toContainText("Missing ?src= parameter");
    await expect(page.locator(".timeline-svg")).toHaveCount(0);
  });

  await test.step("a broken trace URL shows the HTTP failure", async () => {
    await page.route(
      (url) => url.pathname === "/broken.json",
      (route) => route.fulfill({ status: 404, body: "missing" }),
    );
    await page.goto("/trace.html?src=/broken.json");
    await expect(page.locator("#trace-status")).toContainText("HTTP 404");
  });
});
