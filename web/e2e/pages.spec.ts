import { createServer, type Server } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

/**
 * The static trace explorer (`pnpm build:pages`): `web/dist-pages/` served by
 * a plain file server, no agent and no API. The page reads only the bundled
 * `traces/index.json` and the trace JSON next to it.
 *
 * The server lives in this file so the spec owns its whole world: `pnpm
 * e2e:pages` builds the site and opens it, and nothing else has to run.
 */

const PAGES_ROOT = fileURLToPath(new URL("../dist-pages", import.meta.url));

const CONTENT_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".map": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
};

function safePath(urlPath: string): string | null {
  const decoded = decodeURIComponent(urlPath.split("?")[0] ?? "/");
  const relative = normalize(decoded).replace(/^([/\\])+/, "");
  const path = join(PAGES_ROOT, relative === "" ? "index.html" : relative);
  if (path !== PAGES_ROOT && !path.startsWith(`${PAGES_ROOT}${sep}`)) return null;
  return path;
}

let server: Server;
let baseURL = "";

test.beforeAll(async () => {
  server = createServer((request, response) => {
    const path = safePath(request.url ?? "/");
    if (path === null) {
      response.writeHead(403).end("forbidden");
      return;
    }
    readFile(path)
      .then((body) => {
        response.writeHead(200, {
          "content-type": CONTENT_TYPES[extname(path)] ?? "application/octet-stream",
        });
        response.end(body);
      })
      .catch(() => response.writeHead(404).end("missing"));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (address === null || typeof address === "string") {
    throw new Error("the static server did not bind a port");
  }
  baseURL = `http://127.0.0.1:${address.port}`;
});

test.afterAll(async () => {
  await new Promise<void>((resolve, reject) =>
    server.close((error) => (error === undefined ? resolve() : reject(error))),
  );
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
