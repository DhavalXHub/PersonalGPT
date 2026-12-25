import AxeBuilder from "@axe-core/playwright";
import { expect, type Page } from "@playwright/test";

export const ORIGIN = "http://127.0.0.1:8799";

/** Collects every request that leaves our own server, so a test can prove there are none. */
export function watchNetwork(page: Page): string[] {
  const outside: string[] = [];
  page.on("request", (request) => {
    const url = request.url();
    if (!url.startsWith(ORIGIN) && !url.startsWith("data:") && !url.startsWith("blob:")) outside.push(url);
  });
  return outside;
}

/** Collects console errors and uncaught page errors. */
export function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("pageerror", (error) => {
    errors.push(error.message);
  });
  return errors;
}

/** WCAG 2.2 A and AA rules from axe; any violation fails the test with the rule and the elements. */
export async function expectAccessible(page: Page): Promise<void> {
  // Check the settled screen: a dialog fading in has, for a moment, colours it never keeps.
  await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== "running"));
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
    .analyze();
  const found = results.violations.map(
    (v) => `${v.id} (${v.impact ?? "?"}): ${v.nodes.map((n) => n.target.join(" ")).join(" | ")} — ${v.nodes[0]?.failureSummary?.replaceAll("\n", " ") ?? ""}`,
  );
  expect(found).toEqual([]);
}

export async function useTheme(page: Page, theme: "light" | "dark"): Promise<void> {
  await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
}

/** Switch the theme on a page that is already open, then wait until the app has applied it and the
 * colours have settled, so an accessibility check does not see a frame of the old theme. */
export async function switchTheme(page: Page, theme: "light" | "dark"): Promise<void> {
  await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
  await page.waitForFunction((t) => document.documentElement.dataset.theme === t, theme);
  await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
}

export async function ask(page: Page, text: string): Promise<void> {
  const composer = page.getByLabel("Message", { exact: true });
  await composer.fill(text);
  await composer.press("Enter");
}
