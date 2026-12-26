import { expect, test, type Page } from "@playwright/test";

import { ask, useTheme } from "./helpers";

// Design screenshots for the critique rounds in docs/DESIGN.md. Run with SCREENS=<round name>;
// files go to .cache/screens/<round>/ (invented data only, never committed by default).
const ROUND = process.env.SCREENS;
const WIDTHS = [768, 1280, 1440, 1920] as const;
const HEIGHT = 900;

test.skip(!ROUND, "set SCREENS=<round> to take design screenshots");
let memoryChat = ""; // the title of the seeded conversation about memory
test.describe.configure({ mode: "serial" });

/** Narrow windows keep the list closed, so open it first when needed. */
async function openConversation(page: Page, title: string): Promise<void> {
  const list = page.getByRole("navigation", { name: "Conversations" });
  const narrow = !(await list.isVisible());
  if (narrow) await page.getByRole("button", { name: "Show conversations" }).click();
  await list.getByText(title).last().click(); // the seeded one is the oldest; spoken shots add newer ones
  // On a narrow window the list is a dialog that slides away: shoot once it has gone.
  if (narrow) await expect(page.getByRole("dialog", { name: "Conversations" })).toHaveCount(0);
}

async function shoot(page: Page, name: string, theme: string, width: number): Promise<void> {
  await page.screenshot({ path: `../.cache/screens/${ROUND ?? "latest"}/${name}-${theme}-${String(width)}.png` });
}

test("seed one answered question and one approval", async ({ page }) => {
  await page.goto("/");
  await ask(page, "Why do runner beans need a support to climb?");
  await expect(page.getByRole("status").filter({ hasText: "Answer finished." })).toBeAttached();
  await page.goto("/");
  await ask(page, "Add a to-do: buy twine for the bean canes.");
  await expect(page.getByRole("region", { name: "Action waiting for your approval" })).toBeVisible();
  for (const text of ["my plot is number 7 at Elmbrook garden", "Pepper the cat is allergic to chicken", "I take the 7.40 train on weekdays"]) {
    await page.evaluate(async (t) => {
      await fetch("/api/memories", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text: t }) });
    }, text);
  }
  // Memory instructions in the chat: a saved fact that may replace an older one, and "Forget …".
  await page.goto("/");
  await ask(page, "Remember that the shed key is in the blue pot");
  await expect(page.getByText("Saved to memory", { exact: false }).first()).toBeVisible();
  await ask(page, "The shed key is in the red pot now, remember that.");
  await expect(page.getByText("It may replace an older memory:", { exact: false })).toBeVisible();
  await ask(page, "Forget the blue pot");
  await expect(page.getByRole("list", { name: "Memories that match" })).toBeVisible();
  // The mock model gives every conversation the same title: give this one its own, to find it later.
  const findMemoryChat = async () =>
    page.evaluate(async () => {
      const r = await fetch(`/api/conversations?q=${encodeURIComponent("Forget the blue pot")}`);
      return ((await r.json()) as { id: string; title: string }[])[0] ?? null;
    });
  await expect.poll(async () => (await findMemoryChat())?.title ?? "New conversation").not.toBe("New conversation");
  memoryChat = "Where the shed key is";
  const found = await findMemoryChat();
  await page.evaluate(
    async ([id, title]) => {
      await fetch(`/api/conversations/${id}`, { method: "PATCH", headers: { "content-type": "application/json" }, body: JSON.stringify({ title }) });
    },
    [found?.id ?? "", memoryChat] as const,
  );
});

for (const theme of ["light", "dark"] as const) {
  for (const width of WIDTHS) {
    test(`screens ${theme} ${String(width)}`, async ({ page }) => {
      await useTheme(page, theme);
      await page.setViewportSize({ width, height: HEIGHT });
      await page.goto("/");
      await expect(page.getByRole("heading", { name: "What would you like to know?" })).toBeVisible();
      await shoot(page, "1-empty", theme, width);

      await openConversation(page, "Why do runner beans");
      await expect(page.getByText("their stems", { exact: false })).toBeVisible();
      await shoot(page, "2-answer", theme, width);

      await openConversation(page, "Add a to");
      await expect(page.getByRole("region", { name: "Action waiting for your approval" })).toBeVisible();
      await shoot(page, "3-approval", theme, width);

      await openConversation(page, memoryChat);
      await expect(page.getByRole("list", { name: "Memories that match" })).toBeVisible();
      await shoot(page, "3b-memory-chat", theme, width);

      await page.keyboard.press("Control+k");
      await expect(page.getByLabel("Type a command")).toBeFocused();
      await shoot(page, "4-palette", theme, width);
      await page.keyboard.press("Escape");

      await page.goto("/#/settings");
      await expect(page.getByRole("heading", { name: "Settings", level: 1 })).toBeVisible();
      await shoot(page, "5-settings", theme, width);

      await page.goto("/#/files");
      await expect(page.getByText(/214 files/)).toBeVisible({ timeout: 20_000 });
      await shoot(page, "6-files", theme, width);

      await page.goto("/#/memory");
      await expect(page.getByRole("heading", { name: /saved memor/ })).toBeVisible();
      await shoot(page, "7-memory", theme, width);

      await page.goto("/#/forge");
      await expect(page.getByRole("heading", { name: "Forge studio", level: 1 })).toBeVisible();
      await expect(page.getByRole("img", { name: "Training loss", exact: true })).toBeVisible();
      await expect
        .poll(() => page.locator("figure.viz svg").evaluateAll((svgs) => svgs.every((svg) => Number(svg.getAttribute("width")) <= (svg.parentElement?.clientWidth ?? 0) + 1)))
        .toBe(true); // charts settle on their cards' width a frame after the layout does
      await shoot(page, "9-forge", theme, width);

      await page.goto("/#/evaluation");
      await expect(page.getByRole("table").first()).toBeVisible();
      await shoot(page, "10-evaluation", theme, width);

      await page.goto("/#/privacy");
      await expect(page.getByRole("heading", { name: "Where it lives" })).toBeVisible();
      await expect(page.getByText("GPU memory")).toBeVisible(); // the resources have been read
      await shoot(page, "11-privacy", theme, width);

      // A spoken question being answered aloud (the mock speaker's audio is long enough to catch).
      await page.goto("/");
      await page.getByRole("button", { name: /^Talk/ }).hover();
      await page.mouse.down();
      await page.waitForTimeout(1200);
      await page.mouse.up();
      await expect(page.getByRole("group", { name: "Reading aloud" })).toBeVisible();
      await shoot(page, "8-speaking", theme, width);
      await page.getByRole("group", { name: "Reading aloud" }).getByRole("button", { name: "Stop" }).click();
    });
  }
}
