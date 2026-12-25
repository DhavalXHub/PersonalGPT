import { expect, test } from "@playwright/test";

import { ORIGIN } from "./helpers";

// Section 13: a page from another site, including one whose name resolves to 127.0.0.1 (DNS
// rebinding), can neither read from the API nor act through it. The browser maps rebind.test to
// this machine, as a hostile DNS server would.
test.use({
  launchOptions: {
    args: [
      "--use-fake-ui-for-media-stream",
      "--use-fake-device-for-media-stream",
      "--host-resolver-rules=MAP rebind.test 127.0.0.1",
    ],
  },
});

async function conversationCount(page: import("@playwright/test").Page): Promise<number> {
  await page.goto(ORIGIN + "/");
  return page.evaluate(async () => {
    const r = await fetch("/api/conversations?limit=1000");
    const body = (await r.json()) as unknown[];
    return body.length;
  });
}

test("a page on another site cannot read from or write through the API", async ({ page }) => {
  const before = await conversationCount(page); // the app's own page load set the session cookie
  await page.route("http://attacker.test/**", (route) =>
    route.fulfill({ contentType: "text/html", body: "<!doctype html><title>Other site</title><form></form>" }),
  );
  await page.goto("http://attacker.test/");
  const outcome = await page.evaluate(async (api) => {
    const tried: Record<string, string> = {};
    try {
      const r = await fetch(api + "/api/conversations", { credentials: "include" });
      tried.read = `status ${String(r.status)}: ${(await r.text()).slice(0, 40)}`;
    } catch (error) {
      tried.read = `blocked: ${String(error)}`;
    }
    for (const [name, init] of Object.entries({
      plain: { method: "POST", body: "{}", credentials: "include", mode: "no-cors" },
      json: { method: "POST", body: "{}", credentials: "include", headers: { "content-type": "application/json" } },
    } satisfies Record<string, RequestInit>)) {
      try {
        const r = await fetch(api + "/api/conversations", init);
        tried[name] = `status ${String(r.status)} (${r.type})`;
      } catch (error) {
        tried[name] = `blocked: ${String(error)}`;
      }
    }
    return tried;
  }, ORIGIN);
  expect(outcome.read).toMatch(/^blocked/); // no CORS header: the response cannot be read
  expect(outcome.json).toMatch(/^blocked/); // a JSON post needs a preflight, which gets no CORS answer
  // A form-style post goes out, and the server refuses it (Origin and Sec-Fetch-Site checks).
  const form = page.waitForResponse((r) => r.url() === ORIGIN + "/api/conversations");
  await page.evaluate((api) => {
    const f = document.querySelector("form");
    if (!f) throw new Error("no form");
    f.method = "post";
    f.action = api + "/api/conversations";
    f.submit();
  }, ORIGIN);
  expect((await form).status()).toBe(403);
  await page.waitForURL(ORIGIN + "/api/conversations"); // the form's own navigation, to the refusal
  expect(await conversationCount(page)).toBe(before);
});

test("a name that resolves to 127.0.0.1 gets no page and no API (DNS rebinding)", async ({ page }) => {
  const before = await conversationCount(page);
  const rebound = "http://rebind.test:8799";
  const response = await page.goto(rebound + "/");
  expect(response?.status()).toBe(421); // wrong Host: no app, no session cookie
  const outcome = await page.evaluate(async () => {
    const read = await fetch("/api/conversations"); // same origin as far as the browser knows
    const write = await fetch("/api/conversations", {
      method: "POST",
      body: "{}",
      headers: { "content-type": "application/json" },
    });
    return { read: read.status, write: write.status };
  });
  expect(outcome).toEqual({ read: 421, write: 421 });
  expect(await conversationCount(page)).toBe(before);
});
