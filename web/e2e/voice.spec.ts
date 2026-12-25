import { expect, test, type Page, type Request } from "@playwright/test";
import { expectAccessible, switchTheme, watchErrors, watchNetwork } from "./helpers";

// The e2e server's mock transcriber always hears "Why do runner beans need support?" and its mock
// speaker returns a quiet tone as long as the text would take to say. The microphone is Chromium's
// fake device, so these tests check the whole path without a real voice or model.
test.describe.configure({ mode: "serial" });

function spoken(page: Page): { text: string; speed: number }[] {
  const said: { text: string; speed: number }[] = [];
  page.on("request", (request: Request) => {
    if (request.url().endsWith("/api/speech/say") && request.method() === "POST") {
      said.push(request.postDataJSON() as { text: string; speed: number });
    }
  });
  return said;
}

async function hold(page: Page, ms: number): Promise<void> {
  await page.getByRole("button", { name: /^Talk/ }).hover();
  await page.mouse.down();
  await expect(page.getByRole("button", { name: "Listening: release to send" })).toBeVisible();
  await page.waitForTimeout(ms);
  await page.mouse.up();
}

test("a spoken question gets a spoken answer, with speed and stop", async ({ page }) => {
  const outside = watchNetwork(page);
  const errors = watchErrors(page);
  const said = spoken(page);
  await page.goto("/");
  await hold(page, 1500);

  await expect(page.locator(".conversation").getByText("Why do runner beans need support?")).toBeVisible();
  const bar = page.getByRole("group", { name: "Reading aloud" });
  await expect(bar).toBeVisible();
  await expect.poll(() => said.length).toBeGreaterThan(1);
  // Markdown marks are not read out. The first piece is sent while the answer streams; a long first
  // sentence starts with its first clause, so the voice starts sooner, and the rest follows next.
  expect(said[0]?.text).toBe("Runner beans climb because their stems twine:");
  expect(said[1]?.text.startsWith("the growing tip circles until it touches something, then wraps around it.")).toBe(true);
  expect(said.every((s) => !s.text.includes("**"))).toBe(true);

  // Once written, the answer's own button stops the reading too.
  await expect(page.getByRole("button", { name: "Stop reading aloud" })).toBeVisible();
  await bar.getByLabel("Speed").selectOption("1.5");
  await expect.poll(async () => (await (await page.request.get("/api/settings")).json() as { speech_rate: number }).speech_rate).toBe(1.5);
  await bar.getByRole("button", { name: "Stop" }).click();
  await expect(bar).toBeHidden();

  // Any answer can be read again; Escape stops it.
  const before = said.length;
  await page.getByRole("button", { name: "Read aloud" }).last().click();
  await expect(bar).toBeVisible();
  await expect.poll(() => said.length).toBeGreaterThan(before);
  expect(said[said.length - 1]?.speed).toBe(1.5);
  await page.keyboard.press("Escape");
  await expect(bar).toBeHidden();

  expect(outside).toEqual([]);
  expect(errors).toEqual([]);
});

test("a tap listens hands-free until the next tap", async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto("/");
  const talk = page.getByRole("button", { name: /^Talk/ });
  await talk.click();
  const listening = page.getByRole("button", { name: "Listening: tap to send" });
  await expect(listening).toBeVisible();
  await page.waitForTimeout(1200);
  await listening.click();
  await expect(page.locator(".conversation").getByText("Why do runner beans need support?")).toBeVisible();
  await page.getByRole("group", { name: "Reading aloud" }).getByRole("button", { name: "Stop" }).click();
  expect(errors).toEqual([]);
});

test("the keyboard can hold the talk button too", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /^Talk/ }).focus();
  await page.keyboard.down("Space");
  await expect(page.getByRole("button", { name: "Listening: release to send" })).toBeVisible();
  await page.waitForTimeout(1200);
  await page.keyboard.up("Space");
  await expect(page.locator(".conversation").getByText("Why do runner beans need support?")).toBeVisible();
  await page.getByRole("group", { name: "Reading aloud" }).getByRole("button", { name: "Stop" }).click();
});

test("voice settings save, and the page passes axe in both themes", async ({ page }) => {
  await page.goto("/#/settings");
  const voice = page.getByLabel("Speaking voice");
  await expect(voice).toHaveValue("af_heart");
  await voice.selectOption("bf_emma");
  await page.getByLabel("Read the answer aloud when I ask by voice").uncheck();
  await expect.poll(async () => (await (await page.request.get("/api/settings")).json() as { voice: string; speak_replies: boolean })).toMatchObject({ voice: "bf_emma", speak_replies: false });
  await expect(page.getByText("Spoken questions and spoken answers are in English.")).toBeVisible();
  // No style-tuning run has finished in the test server, so Settings says how to make one.
  await expect(page.getByRole("heading", { name: "Writing style" })).toBeVisible();
  await expect(page.getByText("No style adapter yet.", { exact: false })).toBeVisible();
  for (const theme of ["light", "dark"] as const) {
    await switchTheme(page, theme);
    await expectAccessible(page);
  }
  // Put the defaults back for the tests that follow.
  await page.request.put("/api/settings", { data: { values: { voice: "af_heart", speak_replies: true, speech_rate: 1 } } });
});

test("the Ask page with the speaking bar passes axe in both themes", async ({ page }) => {
  await page.goto("/");
  await hold(page, 1200);
  await expect(page.getByRole("group", { name: "Reading aloud" })).toBeVisible();
  for (const theme of ["light", "dark"] as const) {
    await switchTheme(page, theme);
    await expectAccessible(page);
  }
  await page.getByRole("group", { name: "Reading aloud" }).getByRole("button", { name: "Stop" }).click();
});
