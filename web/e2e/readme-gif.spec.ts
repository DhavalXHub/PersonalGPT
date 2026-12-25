import { expect, test, type Page } from "@playwright/test";

import { ask, useTheme } from "./helpers";

// Frames for the README's demo GIF: the mock model and invented data, never a real folder. Run with
// GIF=1, then `python scripts/readme_gif.py .cache/gif docs/images/demo.gif`. A name ending in
// -<ms>ms sets how long the frame shows.
test.skip(!process.env.GIF, "set GIF=1 to take the README demo frames");
test.use({ viewport: { width: 1200, height: 720 } });

let frame = 0;
async function shot(page: Page, ms: number): Promise<void> {
  await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== "running"));
  frame += 1;
  await page.screenshot({ path: `../.cache/gif/${String(frame).padStart(2, "0")}-${String(ms)}ms.png` });
}

test("demo frames", async ({ page }) => {
  test.setTimeout(120_000);
  await useTheme(page, "light");
  await page.goto("/");
  await expect(page.getByLabel("Message", { exact: true })).toBeVisible();
  await shot(page, 1800);
  await page.goto("/#/files");
  const demo = page.getByRole("listitem").filter({ hasText: "Invented demo files" });
  await expect(demo).toContainText(/214 files, [\d,]+ passages/, { timeout: 20_000 });
  await shot(page, 1800);
  await page.goto("/#/ask");
  await expect(page.getByLabel("Message", { exact: true })).toBeVisible();

  await page.getByRole("button", { name: "My files off" }).click();
  await page.getByLabel("Message", { exact: true }).fill("What is the yearly plot fee?");
  await shot(page, 1200);
  await page.getByLabel("Message", { exact: true }).press("Enter");
  await expect(page.getByRole("status").filter({ hasText: "Answer finished." })).toBeAttached();
  await shot(page, 1800);
  await page.locator("span.cited").first().hover();
  await shot(page, 2200);
  await page.getByRole("button", { name: "Source 1: handbook.pdf" }).click();
  await expect(page.getByRole("dialog", { name: "Source 1" }).locator("mark")).toBeVisible();
  await shot(page, 2600);
  await page.keyboard.press("Escape");

  await ask(page, "Which submarine did Captain Nemo command?");
  await expect(page.getByText("Not in your files.", { exact: false })).toBeVisible();
  await shot(page, 2200);

  await page.getByRole("button", { name: "My files on" }).click();
  await ask(page, "Add a to-do: buy twine for the bean canes.");
  const card = page.getByRole("region", { name: "Action waiting for your approval" });
  await expect(card).toBeVisible();
  await shot(page, 2600);
  await card.getByRole("button", { name: "Approve" }).click();
  await expect(card).toBeHidden();
  await shot(page, 1800);

  await page.goto("/#/forge");
  await expect(page.getByRole("heading", { name: "Forge studio", level: 1 })).toBeVisible();
  await expect(page.getByRole("img", { name: "Training loss", exact: true })).toBeVisible();
  await expect
    .poll(() => page.locator("figure.viz svg").evaluateAll((svgs) => svgs.every((svg) => Number(svg.getAttribute("width")) <= (svg.parentElement?.clientWidth ?? 0) + 1)))
    .toBe(true);
  await shot(page, 2600);
});
