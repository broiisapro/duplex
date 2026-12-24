import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

import { serveSite, type StaticSite } from "./staticSite";

/**
 * The static trace explorer (`pnpm build:pages`): `web/dist-pages/` served by
 * a plain file server, no agent and no API. The page reads only the bundled
 * `traces/index.json` and the trace JSON next to it.
 *
 * The server lives in this file so the spec owns its whole world: `pnpm
 * e2e:pages` builds the site and opens it, and nothing else has to run.
 */

const PAGES_ROOT = fileURLToPath(new URL("../dist-pages", import.meta.url));

let site: StaticSite;
let baseURL = "";

test.beforeAll(async () => {
  site = await serveSite(PAGES_ROOT);
  baseURL = site.baseURL;
});

test.afterAll(async () => {
  await site.close();
});

test("the static trace explorer renders the bundled sample session", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (request) => requests.push(request.url()));

  await page.goto(`${baseURL}/trace.html`);

  // The picker lists the bundled sessions and opens the first one.
  await expect(page.locator("#trace-picker-select")).toHaveValue("sample.trace.json");
  await expect(page.locator("#trace-picker-select option")).toHaveCount(1);
  await expect(page.locator("#trace-picker-select option").first()).toHaveText(
    "sample-booking-0001 — 6 turns",
  );

  // The sample session is rendered.
  await expect(page.locator("#trace-status")).toContainText(
    "Session sample-booking-0001: 6 turns",
  );
  await expect(page.locator(".timeline-row")).toHaveCount(6);
  await expect(page.locator(".timeline-row.interrupted")).toHaveCount(1);
  await expect(
    page.locator(".timeline-row[data-turn-id='0'] .timeline-mark.mark-eot title"),
  ).toHaveText("eot: 260 ms");

  // Everything the page loaded came from this static server (and only it).
  expect(requests.length).toBeGreaterThan(0);
  expect(requests.every((url) => url.startsWith(baseURL))).toBe(true);
  expect(
    requests.some((url) => url.endsWith("/traces/index.json")),
  ).toBe(true);
  expect(
    requests.some((url) => url.endsWith("/traces/sample.trace.json")),
  ).toBe(true);
});

test("the start page says what the project is and leads to the explorer", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (request) => requests.push(request.url()));

  await page.goto(`${baseURL}/`);

  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Duplex");
  await expect(page.locator("main")).toContainText("fictional demo clinic");
  await page.getByRole("link", { name: "Open the trace explorer" }).click();

  await expect(page).toHaveURL(`${baseURL}/trace.html`);
  await expect(page.locator(".timeline-row")).toHaveCount(6);
  // Following the link loaded nothing from anywhere else.
  expect(requests.every((url) => url.startsWith(baseURL))).toBe(true);
});
