import { expect, test } from "@playwright/test";

import { ask, expectAccessible, useTheme, watchErrors, watchNetwork } from "./helpers";

test.describe.configure({ mode: "serial" });

test("asks a question, streams the answer and keeps it after a reload", async ({ page }) => {
  const outside = watchNetwork(page);
  const errors = watchErrors(page);
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "What would you like to know?" })).toBeVisible();
  await ask(page, "Why do runner beans need a support to climb?");
  await expect(page.getByRole("status").filter({ hasText: "Answer finished." })).toBeAttached();
  await expect(page.getByText("their stems", { exact: false })).toBeVisible();
  await expect(page.getByText("Mock (tests)")).toBeVisible();
  await expect(page).toHaveURL(/#\/ask\/[0-9a-f]+/);
  await expect(page.getByRole("navigation", { name: "Conversations" }).getByText("Why do runner beans")).toBeVisible();
  await page.reload();
  await expect(page.getByText("their stems", { exact: false })).toBeVisible();
  expect(outside).toEqual([]);
  expect(errors).toEqual([]);
});

test("a calculation goes through the calculator tool", async ({ page }) => {
  await page.goto("/");
  await ask(page, "How much is 18% of 2450?");
  await expect(page.getByText("441", { exact: false }).first()).toBeVisible();
  await expect(page.getByText("calculator", { exact: false }).first()).toBeVisible();
});

test("a to-do waits for approval and is saved only after Approve", async ({ page, request }) => {
  await page.goto("/");
  await ask(page, "Add a to-do: water the tomato seedlings.");
  const card = page.getByRole("region", { name: "Action waiting for your approval" });
  await expect(card).toBeVisible();
  const todos = async () =>
    page.evaluate(async () => {
      const r = await fetch("/api/notes");
      return ((await r.json()) as { todos: { text: string }[] }).todos.map((t) => t.text);
    });
  expect(await todos()).toEqual([]);
  await card.getByRole("button", { name: "Approve" }).click();
  await expect(card).toBeHidden();
  await expect.poll(todos).toEqual(["water the tomato seedlings"]);
  // Without the session cookie the API refuses, even from this machine.
  expect((await request.get("/api/notes")).status()).toBe(401);
});

test("keyboard: palette, shortcuts and composer focus", async ({ page }) => {
  await page.goto("/");
  await page.keyboard.press("Control+k");
  const palette = page.getByRole("dialog");
  await expect(palette.getByLabel("Type a command")).toBeFocused();
  await palette.getByLabel("Type a command").fill("settings");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "Settings", level: 1 })).toBeVisible();
  await page.keyboard.press("?");
  const shortcuts = page.getByRole("dialog", { name: "Keyboard shortcuts" });
  await expect(shortcuts.getByRole("heading", { name: "Keyboard shortcuts" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(shortcuts).toHaveCount(0);
  await page.keyboard.press("Control+Shift+O");
  await expect(page.getByRole("heading", { name: "What would you like to know?" })).toBeVisible();
  await page.keyboard.press("/");
  await expect(page.getByLabel("Message", { exact: true })).toBeFocused();
});

test("the theme can be chosen and is remembered", async ({ page }) => {
  await page.goto("/#/settings");
  await page.getByRole("radio", { name: "Dark" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.getByRole("radio", { name: "Match Windows" }).click();
});

for (const theme of ["light", "dark"] as const) {
  test(`no accessibility violations in the ${theme} theme`, async ({ page }) => {
    await useTheme(page, theme);
    await page.goto("/");
    await expectAccessible(page);
    await page.getByRole("navigation", { name: "Conversations" }).getByText("Why do runner beans").click();
    await expect(page.getByText("their stems", { exact: false })).toBeVisible();
    await expectAccessible(page);
    await page.goto("/#/settings");
    await expect(page.getByRole("heading", { name: "Settings", level: 1 })).toBeVisible();
    await expectAccessible(page);
    await page.keyboard.press("Control+k");
    await expect(page.getByLabel("Type a command")).toBeFocused();
    await expectAccessible(page);
  });
}
