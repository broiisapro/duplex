import { fileURLToPath } from "node:url";

import { expect, test, type Page } from "@playwright/test";

import { serveSite, type StaticSite } from "./staticSite";

/**
 * The public demo build (`pnpm e2e:public`): `web/dist-public/` from a plain
 * file server, with the Worker and the human check faked in the browser. It
 * needs no agent, no account and no network.
 */

const SITE_ROOT = fileURLToPath(new URL("../dist-public", import.meta.url));
/** The address the build was given; nothing listens there. */
const WORKER = "https://worker.invalid";

/** Stands in for Cloudflare's script: passes at once, with a new token each time. */
const FAKE_HUMAN_CHECK = `
  let issued = 0;
  let pass = () => {};
  const next = () => setTimeout(() => pass("human-" + ++issued), 0);
  window.turnstile = {
    render(element, options) {
      element.textContent = "human check for " + options.sitekey;
      pass = options.callback;
      next();
      return "widget";
    },
    reset() { next(); },
  };
`;

let site: StaticSite;

test.beforeAll(async () => {
  site = await serveSite(SITE_ROOT);
});

test.afterAll(async () => {
  await site.close();
});

const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "content-type",
};

/** Fake the two services the page talks to and return what it asked them. */
async function fakeServices(
  page: Page,
  worker: { live: boolean; refusals?: Array<[number, string]> },
): Promise<{ tokens: string[]; elsewhere: string[] }> {
  const asked = { tokens: [] as string[], elsewhere: [] as string[] };
  const refusals = [...(worker.refusals ?? [])];
  page.on("request", (request) => {
    const url = request.url();
    const known = [site.baseURL, WORKER, "https://challenges.cloudflare.com/"];
    if (!known.some((start) => url.startsWith(start))) asked.elsewhere.push(url);
  });
  await page.route("https://challenges.cloudflare.com/**", (route) =>
    route.fulfill({ contentType: "text/javascript", body: FAKE_HUMAN_CHECK }),
  );
  await page.route(`${WORKER}/**`, async (route) => {
    const request = route.request();
    if (request.method() === "OPTIONS") {
      await route.fulfill({ status: 204, headers: CORS });
      return;
    }
    if (new URL(request.url()).pathname === "/status") {
      await route.fulfill({ headers: CORS, json: { live: worker.live, last_heartbeat_s: 5 } });
      return;
    }
    const body = request.postDataJSON() as { turnstile_token: string };
    asked.tokens.push(body.turnstile_token);
    const [status, error] = refusals.shift() ?? [500, ""];
    await route.fulfill({ status, headers: CORS, json: { error } });
  });
  return asked;
}

test("offline, the page offers the recorded calls and no call button", async ({ page }) => {
  const asked = await fakeServices(page, { live: false });

  await page.goto(`${site.baseURL}/`);

  await expect(page.locator("#demo-state")).toHaveText("Offline — explore a recorded call");
  await expect(page.locator("#ai-banner")).toBeHidden();
  await expect(page.getByRole("button", { name: "Start a call" })).toBeHidden();
  await expect(page.locator("#demo-video")).toBeHidden();
  await page.getByRole("link", { name: "Explore recorded calls, turn by turn" }).click();
  await expect(page.locator(".timeline-row")).toHaveCount(6);
  // Offline, not even the human check is loaded.
  expect(asked.elsewhere).toEqual([]);
  expect(asked.tokens).toEqual([]);
});

test("live, the page starts a call and explains every refusal", async ({ page }) => {
  const refusals: Array<[number, string, string]> = [
    [403, "turnstile", "The human check didn't pass. Please try again."],
    [429, "ip_daily", "You have used today's 3 calls from this network."],
    [429, "capacity", "Both lines are busy."],
    [429, "monthly", "The demo has used up this month's call time."],
  ];
  const asked = await fakeServices(page, {
    live: true,
    refusals: refusals.map(([status, error]) => [status, error]),
  });

  await page.goto(`${site.baseURL}/`);
  await expect(page.locator("#demo-state")).toHaveText("Live now");
  await expect(page.locator("#ai-banner")).toHaveText("You are talking to an AI");
  // Said before the call button: the words of a call are kept, the sound is not.
  await expect(page.locator("#live-panel")).toContainText("The sound is not recorded");
  await expect(page.locator("#live-panel")).toContainText(
    "a text record of what is said stays on the computer that answers the call",
  );
  await expect(page.locator("#human-check")).toHaveText("human check for test-site-key");
  const button = page.getByRole("button", { name: "Start a call" });

  for (const [, , words] of refusals) {
    await expect(button).toBeEnabled();
    await button.click();
    await expect(page.locator("#call-status")).toContainText(words);
  }

  // Each try passed the human check anew: a token works only once.
  expect(asked.tokens).toEqual(["human-1", "human-2", "human-3", "human-4"]);
  expect(asked.elsewhere).toEqual([]);
});
